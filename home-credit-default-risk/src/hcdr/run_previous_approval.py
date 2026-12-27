"""Test competing explanations for the latest approved historical loan fields."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import version
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from hcdr.adversarial_validation import fold_encode
from hcdr.data_audit import sha256_file
from hcdr.finish_p1 import peak_rss_bytes
from hcdr.relational_audit import scan
from hcdr.relational_features import KEY, finite, historical, selected
from hcdr.run_active_payment import ACTIVE, ACTIVE_REPORT, ACTIVE_SHA
from hcdr.run_artifacts import publish_once
from hcdr.run_bottlenecks import ACTIVE_FIELDS
from hcdr.run_installment_recency import (
    AUDIT,
    DATA,
    FREEZE,
    MANIFEST,
    RUNS,
    checkpoint_path,
    publish_parquet,
    read_checkpoint,
    read_metadata,
)
from hcdr.run_p2 import metrics
from hcdr.run_p3a import verify_reference
from hcdr.run_p4 import E015Design, fit_predict, reference
from hcdr.run_p4_1 import delong_auc_difference, holm_adjust

AGE, PRODUCT, USABLE, DIRECTION, MAGNITUDE = (
    "PREV_LAST_APPROVED_AGE",
    "PREV_LAST_APPROVED_PRODUCT",
    "PREV_LAST_APPROVED_AMOUNTS_USABLE",
    "PREV_LAST_APPROVED_AMOUNT_DIRECTION",
    "PREV_LAST_APPROVED_ABS_LOG_AMOUNT_RATIO",
)
FIELDS = (AGE, PRODUCT, USABLE, DIRECTION, MAGNITUDE)
ARMS = (
    ACTIVE,
    "E028_approval_age",
    "E029_approval_product",
    "E030_approval_availability",
    "E031_approval_direction",
    "E032_approval_magnitude",
)
CONTRASTS = tuple(zip(ARMS[:-1], ARMS[1:], strict=True)) + ((ARMS[3], ARMS[5]),)
PRODUCTS = ("Consumer loans", "Cash loans", "Revolving loans")
PROTOCOL = Path("docs/PREVIOUS_APPROVAL_EXPERIMENT.md")


def latest_approval(root: Path, spine: pl.DataFrame) -> pl.DataFrame:
    day = "DAYS_DECISION"
    requested, final = finite("AMT_APPLICATION"), finite("AMT_CREDIT")
    valid = ((requested > 0) & (final > 0)).fill_null(False)
    by_applicant = (
        selected(scan(root, "previous_application.csv"), spine)
        .filter(historical(day) & (pl.col("NAME_CONTRACT_STATUS") == "Approved"))
        .filter(pl.col(day) == pl.col(day).max().over(KEY))
        .filter(pl.len().over(KEY) == 1)
        .select(
            KEY,
            (-finite(day)).cast(pl.Float32).alias(AGE),
            pl.col("NAME_CONTRACT_TYPE").alias(PRODUCT),
            valid.cast(pl.Float32).alias(USABLE),
            pl.when(valid).then((final - requested).sign()).cast(pl.Float32).alias(DIRECTION),
            pl.when(valid)
            .then((final.log() - requested.log()).abs())
            .cast(pl.Float32)
            .alias(MAGNITUDE),
        )
        .collect(engine="streaming")
    )
    return spine.join(by_applicant, on=KEY, how="left", maintain_order="left")


def fit_fold(k: int, *, run_dir: Path, manifest: dict, digest: str, y: np.ndarray) -> None:
    pending = [
        (i, arm)
        for i, arm in enumerate(ARMS[1:], 1)
        if not checkpoint_path(run_dir, arm, k).exists()
    ]
    if not pending:
        return
    base = manifest["base"]
    fields = base["fields"]
    numeric, categorical_end = base["numeric_end"], base["categorical_end"]
    frame = pl.read_parquet(manifest["base_path"], columns=[KEY, "fold", *fields])
    active = pl.read_parquet(manifest["active_path"])
    approval = pl.read_parquet(run_dir / "latest_approval.parquet")
    if not frame[KEY].equals(active[KEY]) or not frame[KEY].equals(approval[KEY]):
        raise ValueError("Feature snapshot IDs differ")
    mask = frame["fold"].to_numpy() == k
    tr, va = np.flatnonzero(~mask), np.flatnonzero(mask)
    ids = frame[KEY].gather(va)
    design = E015Design(
        base=frame.select(fields[:numeric]).to_numpy(),
        raw_categories=[frame[name].to_list() for name in fields[numeric:categorical_end]],
        text_categories=[],
        additional=frame.select(fields[categorical_end:]).to_numpy(),
        fields=fields,
        profiles=[],
        eligible_history={},
        build_seconds=0.0,
    )
    xt, xv = design.encode(tr, va)
    categories = design.category_indices
    act = active.select(ACTIVE_FIELDS).to_numpy()
    xt, xv = np.column_stack((xt, act[tr])), np.column_stack((xv, act[va]))
    product_train, product_valid = fold_encode(approval[PRODUCT].to_list(), tr, va)
    product_train[product_train < 0], product_valid[product_valid < 0] = np.nan, np.nan
    values = approval.select(AGE, USABLE, DIRECTION, MAGNITUDE).to_numpy()
    a, b = values[tr], values[va]
    extra_train = np.column_stack((a[:, 0], product_train, a[:, 1:]))
    extra_valid = np.column_stack((b[:, 0], product_valid, b[:, 1:]))
    del frame, approval, active, design

    for width, arm in pending:
        tick = time.perf_counter()
        cat = categories if width == 1 else [*categories, xt.shape[1] + 1]
        print(f"Fold {k + 1}/5 fitting {arm}", flush=True)
        pred, info = fit_predict(
            "lightgbm",
            manifest["model_config"],
            np.column_stack((xt, extra_train[:, :width])),
            np.column_stack((xv, extra_valid[:, :width])),
            y[tr],
            cat,
            [],
            [],
        )
        auc = float(roc_auc_score(y[va], pred))
        publish_parquet(
            checkpoint_path(run_dir, arm, k),
            pl.DataFrame({KEY: ids, "prediction": pred}),
            {
                "experiment": arm,
                "fold": k,
                "auc": auc,
                **info,
                "features_sha256": digest,
                "seconds": time.perf_counter() - tick,
                "peak_rss_bytes": peak_rss_bytes(),
            },
        )
        print(f"Fold {k + 1}/5 saved {arm}, AUC {auc:.6f}", flush=True)


def evaluate(y: np.ndarray, folds: np.ndarray, oof: dict, approval: pl.DataFrame) -> dict:
    usable = approval[USABLE].to_numpy() == 1
    products = approval[PRODUCT].to_numpy()
    groups = {
        "all": np.ones(y.size, dtype=bool),
        "usable": usable,
        **{name: usable & (products == name) for name in PRODUCTS},
    }
    result = {}
    for cohort, member in groups.items():
        labels = y[member]
        pred = {arm: values[member] for arm, values in oof.items()}
        comparisons = {
            f"{candidate}_minus_{baseline}": delong_auc_difference(
                labels,
                pred[baseline],
                pred[candidate],
            )
            for baseline, candidate in CONTRASTS
        }
        if cohort == "all":
            adjusted = holm_adjust(
                {name: row["p_value_two_sided"] for name, row in comparisons.items()}
            )
            for name, row in comparisons.items():
                row["holm_p"] = adjusted[name]
        fold_results = []
        for k in np.unique(folds):
            sub = member & (folds == k)
            fold_results.append(
                {
                    "fold": int(k),
                    "rows": int(sub.sum()),
                    "positive": int(y[sub].sum()),
                    "auc": {arm: float(roc_auc_score(y[sub], p[sub])) for arm, p in oof.items()},
                }
            )
        result[cohort] = {
            "rows": int(labels.size),
            "positive": int(labels.sum()),
            "metrics": {arm: metrics(labels, p) for arm, p in pred.items()},
            "paired": comparisons,
            "folds": fold_results,
        }
    return result


def run(run_dir: Path, workers: int) -> dict:
    tick = time.perf_counter()
    p2 = verify_reference(DATA, MANIFEST, AUDIT / "p2_baseline_summary.json", FREEZE)
    previous = reference(ACTIVE_REPORT, ACTIVE_SHA)
    inputs = previous["inputs"]
    spec = inputs["arms"][ACTIVE]
    versions = {
        name: version("scikit-learn" if name == "sklearn" else name) for name in inputs["versions"]
    }
    dll = sha256_file(Path(lgb.basic._LIB._name))
    if (
        p2["freeze"] != inputs["freeze"]
        or versions != inputs["versions"]
        or dll != inputs["lightgbm_library_sha256"]
        or spec["add"] != list(ACTIVE_FIELDS)
        or spec["drop"]
        or spec["config"]["num_leaves"] != 31
    ):
        raise ValueError("E021 configuration, frozen data or environment changed")
    snapshot = Path(inputs["e015_snapshot"])
    active_path = Path(previous["oof_path"]).with_name("active_features.parquet")
    if (
        sha256_file(snapshot) != inputs["e015_snapshot_sha256"]
        or sha256_file(active_path) != inputs["active_features_sha256"]
    ):
        raise ValueError("E021 feature inputs changed")
    base = read_metadata(snapshot)
    assignments = pl.read_parquet(FREEZE / "fold_assignments.parquet").sort(KEY)
    spine = assignments.select(KEY)
    labels = (
        scan(DATA, "application_train.csv")
        .select(KEY, "TARGET")
        .join(assignments.lazy(), on=KEY, how="inner")
        .sort(KEY)
        .collect(engine="streaming")
    )
    control = pl.read_parquet(previous["oof_path"], columns=[KEY, "fold", ACTIVE])
    if any(not table.select(KEY, "fold").equals(assignments) for table in (labels, control)):
        raise ValueError("E021 application or fold alignment changed")
    y, fold = labels["TARGET"].to_numpy(), labels["fold"].to_numpy()
    frozen_auc = previous["study_results"]["active_and_capacity"]["all"]["metrics"][ACTIVE][
        "roc_auc"
    ]
    if abs(roc_auc_score(y, control[ACTIVE]) - frozen_auc) > 1e-12:
        raise ValueError("Frozen E021 AUC failed replay")
    approval_path = run_dir / "latest_approval.parquet"
    if not approval_path.exists():
        publish_parquet(approval_path, latest_approval(DATA, spine))
    approval = pl.read_parquet(approval_path)
    if not approval[KEY].equals(spine[KEY]) or approval.columns != [KEY, *FIELDS]:
        raise ValueError("Latest approval features differ in alignment or schema")
    manifest = {
        "freeze": p2["freeze"],
        "control_report_sha256": ACTIVE_SHA,
        "versions": versions,
        "python_version": platform.python_version(),
        "processor": platform.processor(),
        "base_path": str(snapshot),
        "base_sha256": inputs["e015_snapshot_sha256"],
        "active_path": str(active_path),
        "active_sha256": inputs["active_features_sha256"],
        "approval_sha256": sha256_file(approval_path),
        "lightgbm_library_sha256": dll,
        "base": {
            "fields": base["base_fields"],
            "numeric_end": base["numeric_end"],
            "categorical_end": base["categorical_end"],
        },
        "arms": {arm: list(FIELDS[:i]) for i, arm in enumerate(ARMS)},
        "model_config": spec["config"],
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "implementation_sha256": {
            path.name: sha256_file(path)
            for path in (
                Path(__file__),
                PROTOCOL,
                *(
                    Path("src/hcdr") / f"{module}.py"
                    for module in (
                        "relational_features",
                        "run_p4",
                        "run_p4_1",
                        "adversarial_validation",
                    )
                ),
            )
        },
    }
    manifest_path = run_dir / "inputs.json"
    publish_once(manifest_path, json.dumps(manifest, indent=2, allow_nan=False))
    if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Run inputs changed; resume requires the same sources")
    digest = sha256_file(manifest_path)
    folds = [int(k) for k in np.unique(fold)]
    for k in folds:
        for arm in ARMS[1:]:
            checkpoint = checkpoint_path(run_dir, arm, k)
            if checkpoint.exists():
                read_checkpoint(checkpoint, assignments[KEY].filter(fold == k), arm, k, digest)
    fit = partial(fit_fold, run_dir=run_dir, manifest=manifest, digest=digest, y=y)
    if workers == 1:
        for k in folds:
            fit(k)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(fit, folds))

    oof = {ACTIVE: control[ACTIVE].to_numpy()}
    fits = []
    for arm in ARMS[1:]:
        pred = np.empty(y.size)
        for k in folds:
            mask = fold == k
            checkpoint = checkpoint_path(run_dir, arm, k)
            pred[mask], info = read_checkpoint(
                checkpoint, assignments[KEY].filter(mask), arm, k, digest
            )
            fits.append({**info, "checkpoint_sha256": sha256_file(checkpoint)})
        oof[arm] = pred
    path = run_dir / "oof.parquet"
    scores = assignments.with_columns(*(pl.Series(arm, values) for arm, values in oof.items()))
    if not publish_parquet(path, scores) and not pl.read_parquet(path).equals(scores):
        raise ValueError("Saved OOF differs from fold checkpoints")
    return {
        "status": "DEVELOPMENT_COMPARISON_COMPLETE",
        "inputs": manifest,
        "inputs_sha256": digest,
        "oof_path": str(path),
        "oof_sha256": sha256_file(path),
        "fits": fits,
        "results": evaluate(y, fold, oof, approval),
        "holdout_evaluated": False,
        "kaggle_submitted": False,
        "seconds": time.perf_counter() - tick,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, metavar="RUN_DIR")
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    prefix = "previous-approval-"
    if args.resume is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        directory = RUNS / f"{prefix}{stamp}"
        directory.mkdir(parents=True, exist_ok=False)
    else:
        directory = args.resume
        if not directory.is_dir() or not directory.name.startswith(prefix):
            parser.error("--resume needs a previous-approval run directory")
        stamp = directory.name.removeprefix(prefix)
    print(f"Latest approval run: {directory}", flush=True)
    report = AUDIT / f"previous_approval_{stamp}.json"
    if report.exists():
        expected = json.loads(report.read_text(encoding="utf-8"))["oof_sha256"]
        if sha256_file(directory / "oof.parquet") != expected:
            raise ValueError("Completed OOF changed")
    else:
        publish_once(report, json.dumps(run(directory, args.workers), indent=2, allow_nan=False))
    print(report, flush=True)


if __name__ == "__main__":
    main()
