"""Measure payment recency and order on top of E021 using the frozen development folds."""

from __future__ import annotations

import argparse
import json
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

from hcdr.data_audit import sha256_file
from hcdr.finish_p1 import peak_rss_bytes
from hcdr.relational_audit import scan
from hcdr.relational_features import KEY
from hcdr.run_artifacts import publish_once
from hcdr.run_bottlenecks import ACTIVE_ARMS, ACTIVE_FIELDS, RECENCY_ID, RECENCY_SHA
from hcdr.run_installment_recency import (
    AUDIT,
    DATA,
    FREEZE,
    LATEST,
    MANIFEST,
    ORDER_FIELDS,
    ORDERED,
    RUNS,
    checkpoint_path,
    publish_parquet,
    read_checkpoint,
    read_metadata,
)
from hcdr.run_p2 import metrics
from hcdr.run_p3a import verify_reference
from hcdr.run_p4 import CONTROL, E015Design, fit_predict, reference
from hcdr.run_p4_1 import delong_auc_difference, holm_adjust

ACTIVE = ACTIVE_ARMS[1]
LATEST_ACTIVE = "E026_active_k5"
ORDER_ACTIVE = "E027_active_k5_order"
NEW_ARMS = (LATEST_ACTIVE, ORDER_ACTIVE)
CONTRASTS = ((ACTIVE, LATEST_ACTIVE), (LATEST_ACTIVE, ORDER_ACTIVE), (ACTIVE, ORDER_ACTIVE))
ACTIVE_REPORT = AUDIT / "bottlenecks_20261128T113618435038Z.json"
ACTIVE_SHA = "74acf63353e0625a1ca20fa002b2633e114cca71219012a0be9c4a0865f31d21"
PROTOCOL = Path("docs/ACTIVE_PAYMENT_EXPERIMENT.md")


def fit_fold(
    k: int,
    *,
    directory: Path,
    design_path: Path,
    manifest: dict,
    manifest_sha: str,
    labels: np.ndarray,
) -> None:
    pending = [arm for arm in NEW_ARMS if not checkpoint_path(directory, arm, k).exists()]
    if not pending:
        return
    fields = manifest["base_fields"]
    numeric, categorical_end = manifest["numeric_end"], manifest["categorical_end"]
    payment_fields = manifest["payment_fields"][ORDER_ACTIVE]
    frame = pl.read_parquet(design_path, columns=[KEY, "fold", *fields, *payment_fields])
    active = pl.read_parquet(manifest["active_features"])
    if not active[KEY].equals(frame[KEY]):
        raise ValueError("Payment and active feature rows differ")
    validation = frame["fold"].to_numpy() == k
    tr, va = np.flatnonzero(~validation), np.flatnonzero(validation)
    ids = frame[KEY].gather(va)
    design = E015Design(
        base=frame.select(fields[:numeric]).to_numpy(),
        raw_categories=[frame[col].to_list() for col in fields[numeric:categorical_end]],
        text_categories=[],
        additional=frame.select(fields[categorical_end:]).to_numpy(),
        fields=fields,
        profiles=[],
        eligible_history={},
        build_seconds=0.0,
    )
    xt, xv = design.encode(tr, va)
    categories = design.category_indices
    extras = np.column_stack(
        (active.select(ACTIVE_FIELDS).to_numpy(), frame.select(payment_fields).to_numpy())
    )
    del frame, active, design
    for arm in pending:
        tick = time.perf_counter()
        count = len(ACTIVE_FIELDS) + len(manifest["payment_fields"][arm])
        train = np.column_stack((xt, extras[tr, :count]))
        valid = np.column_stack((xv, extras[va, :count]))
        print(f"Fold {k + 1}/5 fitting {arm}", flush=True)
        pred, fit = fit_predict(
            "lightgbm", manifest["model_config"], train, valid, labels[tr], categories, [], []
        )
        auc = float(roc_auc_score(labels[va], pred))
        publish_parquet(
            checkpoint_path(directory, arm, k),
            pl.DataFrame({KEY: ids, "prediction": pred}),
            {
                "experiment": arm,
                "fold": k,
                "auc": auc,
                **fit,
                "features_sha256": manifest_sha,
                "seconds": time.perf_counter() - tick,
                "peak_rss_bytes": peak_rss_bytes(),
            },
        )
        print(f"Fold {k + 1}/5 saved {arm}, AUC {auc:.6f}", flush=True)
        del train, valid


def evaluate(y: np.ndarray, folds: np.ndarray, predictions: dict, cohorts: dict) -> dict:
    results = {}
    for name, mask in cohorts.items():
        labels = y[mask]
        scores = {arm: metrics(labels, values[mask]) for arm, values in predictions.items()}
        paired = {
            f"{candidate}_minus_{control}": delong_auc_difference(
                labels,
                predictions[control][mask],
                predictions[candidate][mask],
            )
            for control, candidate in CONTRASTS
        }
        if name == "all":
            adjusted = holm_adjust({key: row["p_value_two_sided"] for key, row in paired.items()})
            for key, value in adjusted.items():
                paired[key]["holm_p"] = value
        fold_results = []
        for k in np.unique(folds):
            local = mask & (folds == k)
            aucs = {
                arm: float(roc_auc_score(y[local], values[local]))
                for arm, values in predictions.items()
            }
            fold_results.append(
                {
                    "fold": int(k),
                    "rows": int(local.sum()),
                    "positive": int(y[local].sum()),
                    "auc": aucs,
                }
            )
        auc = {arm: value["roc_auc"] for arm, value in scores.items()}
        results[name] = {
            "rows": int(labels.size),
            "positive": int(labels.sum()),
            "metrics": scores,
            "paired": paired,
            "folds": fold_results,
            "interaction_auc": {
                "latest_five": (auc[LATEST_ACTIVE] - auc[ACTIVE]) - (auc[LATEST] - auc[CONTROL]),
                "order": (auc[ORDER_ACTIVE] - auc[LATEST_ACTIVE]) - (auc[ORDERED] - auc[LATEST]),
            },
        }
    return results


def run(directory: Path, workers: int) -> dict:
    start = time.perf_counter()
    p2 = verify_reference(DATA, MANIFEST, AUDIT / "p2_baseline_summary.json", FREEZE)
    recency = reference(AUDIT / f"installment_recency_{RECENCY_ID}.json", RECENCY_SHA)
    previous = reference(ACTIVE_REPORT, ACTIVE_SHA)
    inputs = previous["inputs"]
    config = recency["model_config"]
    dll = sha256_file(Path(lgb.basic._LIB._name))
    versions = {
        key: version("scikit-learn" if key == "sklearn" else key) for key in recency["versions"]
    }
    if (
        not p2["freeze"] == recency["freeze"] == inputs["freeze"]
        or not versions == recency["versions"] == inputs["versions"]
        or not dll == recency["lightgbm_library_sha256"] == inputs["lightgbm_library_sha256"]
        or inputs["arms"][ACTIVE] != {"add": list(ACTIVE_FIELDS), "drop": [], "config": config}
    ):
        raise ValueError("Frozen model, development folds or versions differ")

    snapshot = Path(inputs["e015_snapshot"])
    active_path = Path(previous["oof_path"]).with_name("active_features.parquet")
    if (
        sha256_file(snapshot) != recency["features_sha256"]
        or recency["features_sha256"] != inputs["e015_snapshot_sha256"]
        or sha256_file(active_path) != inputs["active_features_sha256"]
    ):
        raise ValueError("Frozen feature artifact changed")
    base = read_metadata(snapshot)
    latest, ordered = (base["arm_fields"][name] for name in (LATEST, ORDERED))
    if (
        len(base["base_fields"]) != 289
        or len(latest) != 7
        or ordered != latest + list(ORDER_FIELDS)
    ):
        raise ValueError("Unexpected payment or E015 schema")
    manifest = {
        "source_reports_sha256": {"recency": RECENCY_SHA, "active": ACTIVE_SHA},
        "features_sha256": recency["features_sha256"],
        "active_features": str(active_path),
        "active_features_sha256": inputs["active_features_sha256"],
        "freeze": p2["freeze"],
        "base_fields": base["base_fields"],
        "numeric_end": base["numeric_end"],
        "categorical_end": base["categorical_end"],
        "active_fields": list(ACTIVE_FIELDS),
        "payment_fields": {LATEST_ACTIVE: latest, ORDER_ACTIVE: ordered},
        "model_config": config,
        "versions": versions,
        "lightgbm_library_sha256": dll,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "implementation_sha256": {
            path.name: sha256_file(path)
            for path in (
                Path(__file__),
                PROTOCOL,
                *(
                    Path("src/hcdr") / f"{module}.py"
                    for module in (
                        "run_p4",
                        "adversarial_validation",
                        "run_p4_1",
                        "run_installment_recency",
                        "run_p2",
                    )
                ),
            )
        },
    }
    manifest_path = directory / "inputs.json"
    publish_once(manifest_path, json.dumps(manifest, indent=2, allow_nan=False))
    if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Frozen run inputs changed")
    manifest_sha = sha256_file(manifest_path)

    assignments = pl.read_parquet(FREEZE / "fold_assignments.parquet").sort(KEY)
    labels = (
        scan(DATA, "application_train.csv")
        .select(KEY, "TARGET")
        .join(assignments.lazy(), on=KEY, how="inner")
        .sort(KEY)
        .collect(engine="streaming")
    )
    older = pl.read_parquet(recency["oof_path"], columns=[KEY, "fold", CONTROL, LATEST, ORDERED])
    newer = pl.read_parquet(previous["oof_path"], columns=[KEY, "fold", CONTROL, ACTIVE])
    indicators = pl.read_parquet(snapshot, columns=[KEY, "fold", *ORDER_FIELDS])
    active = pl.read_parquet(active_path)
    if (
        any(
            not df.select(KEY, "fold").equals(assignments)
            for df in (labels, older, newer, indicators)
        )
        or not active[KEY].equals(assignments[KEY])
        or not older[CONTROL].equals(newer[CONTROL])
    ):
        raise ValueError("Frozen IDs, folds or shared E015 scores differ")
    y, folds = labels["TARGET"].to_numpy(), assignments["fold"].to_numpy()
    if (y.size, int(y.sum())) != (
        p2["freeze"]["development_rows"],
        p2["freeze"]["development_positive"],
    ):
        raise ValueError("Frozen development population changed")
    predictions = {key: older[key].to_numpy() for key in (CONTROL, LATEST, ORDERED)}
    predictions[ACTIVE] = newer[ACTIVE].to_numpy()
    checks = next(row for row in recency["cohort_results"] if row["cohort"] == "all_development")
    expected = {
        **checks["metrics"],
        **previous["study_results"]["active_and_capacity"]["all"]["metrics"],
    }
    for key, pred in predictions.items():
        if abs(roc_auc_score(y, pred) - expected[key]["roc_auc"]) > 1e-12:
            raise ValueError(f"Frozen metrics failed replay for {key}")
    all_folds = [int(k) for k in np.unique(folds)]
    for k in all_folds:
        for arm in NEW_ARMS:
            path = checkpoint_path(directory, arm, k)
            if path.exists():
                read_checkpoint(path, assignments[KEY].filter(folds == k), arm, k, manifest_sha)
    fit = partial(
        fit_fold,
        directory=directory,
        design_path=snapshot,
        manifest=manifest,
        manifest_sha=manifest_sha,
        labels=y,
    )
    if workers == 1:
        for k in all_folds:
            fit(k)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(fit, all_folds))

    fits = []
    for arm in NEW_ARMS:
        pred = np.empty(y.size)
        for k in all_folds:
            mask = folds == k
            path = checkpoint_path(directory, arm, k)
            pred[mask], meta = read_checkpoint(
                path, assignments[KEY].filter(mask), arm, k, manifest_sha
            )
            fits.append({**meta, "checkpoint_sha256": sha256_file(path)})
        predictions[arm] = pred
    has_active = active[ACTIVE_FIELDS[0]].is_not_null().to_numpy()
    has_order = np.isfinite(indicators.select(ORDER_FIELDS).to_numpy()).all(axis=1)
    cohorts = {
        "all": np.ones(y.size, dtype=bool),
        "active": has_active,
        "order": has_order,
        "active_and_order": has_active & has_order,
        "order_missing": ~has_order,
    }
    scores = assignments.with_columns(
        pl.Series("has_active", has_active),
        pl.Series("has_order", has_order),
        *(pl.Series(arm, pred) for arm, pred in predictions.items()),
    )
    path = directory / "oof.parquet"
    if not publish_parquet(path, scores) and not pl.read_parquet(path).equals(scores):
        raise ValueError("Existing OOF differs from the validated predictions")
    return {
        "status": "DEVELOPMENT_COMPARISON_COMPLETE",
        "inputs": manifest,
        "inputs_sha256": manifest_sha,
        "oof_path": str(path),
        "oof_sha256": sha256_file(path),
        "fits": fits,
        "results": evaluate(y, folds, predictions, cohorts),
        "holdout_evaluated": False,
        "kaggle_submitted": False,
        "seconds": time.perf_counter() - start,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, metavar="RUN_DIR")
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    prefix = "active-payment-"
    if args.resume is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        directory = RUNS / f"{prefix}{stamp}"
        directory.mkdir(parents=True, exist_ok=False)
    else:
        directory = args.resume
        if not directory.is_dir() or not directory.name.startswith(prefix):
            parser.error("--resume needs an active-payment run directory")
        stamp = directory.name.removeprefix(prefix)
    print(f"Active + payment run: {directory}", flush=True)
    report = AUDIT / f"active_payment_{stamp}.json"
    if report.exists():
        expected = json.loads(report.read_text(encoding="utf-8"))["oof_sha256"]
        if sha256_file(directory / "oof.parquet") != expected:
            raise ValueError("Saved OOF changed")
    else:
        publish_once(report, json.dumps(run(directory, args.workers), indent=2, allow_nan=False))
    print(report, flush=True)


if __name__ == "__main__":
    main()
