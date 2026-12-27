"""Test active POS snapshot timing, remaining installments and overdue status on E030."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from hcdr.adversarial_validation import fold_encode
from hcdr.data_audit import sha256_file
from hcdr.relational_audit import scan
from hcdr.relational_features import finite, historical, selected
from hcdr.run_artifacts import publish_once
from hcdr.run_bottlenecks import ACTIVE_FIELDS, BB_FLAG
from hcdr.run_domain_sensitivity import EXT, FULL, FULL_MANIFEST_SHA, PRODUCT, assign_cells
from hcdr.run_domain_sensitivity import evaluate as stress_evaluate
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
from hcdr.run_p3a import verify_reference
from hcdr.run_p4 import E015Design, fit_predict, reference
from hcdr.run_p4_1 import delong_auc_difference, holm_adjust
from hcdr.run_p6 import ID, TARGET, read_json
from hcdr.run_p6_approval import ARM as CONTROL
from hcdr.run_p6_approval import DEVELOPMENT, DEVELOPMENT_SHA, NEW_FIELDS
from hcdr.run_previous_approval import PRODUCT as PREVIOUS_PRODUCT

FIELDS = (
    "POS_LAST_ACTIVE_COUNT",
    "POS_LAST_ACTIVE_AGE",
    "POS_LAST_ACTIVE_REMAINING_SUM",
    "POS_LAST_ACTIVE_REMAINING_MAX",
    "POS_LAST_ACTIVE_DPD_ANY",
)
ARMS = ("E038_pos_last_active", "E039_pos_remaining", "E040_pos_remaining_dpd")
SPEC = dict(zip(ARMS, (2, 4, 5), strict=True))
CONTRASTS = (
    (CONTROL, ARMS[0]),
    (ARMS[0], ARMS[1]),
    (ARMS[1], ARMS[2]),
    (CONTROL, ARMS[1]),
    (CONTROL, ARMS[2]),
)
PROTOCOL = Path("docs/POS_OBLIGATIONS_EXPERIMENT.md")


def pos_features(root: Path, spine: pl.DataFrame) -> pl.DataFrame:
    month = "MONTHS_BALANCE"
    keys = [ID, "SK_ID_PREV"]
    remaining = finite("CNT_INSTALMENT_FUTURE")
    dpd = finite("SK_DPD")
    loans = (
        selected(scan(root, "POS_CASH_balance.csv"), spine)
        .filter(historical(month) & pl.col("SK_ID_PREV").is_not_null())
        .filter(pl.col(month) == pl.col(month).max().over(keys))
        .filter(pl.len().over(keys) == 1)
        .filter(
            (pl.col(month) >= -3)
            & (pl.col("NAME_CONTRACT_STATUS") == "Active")
            & (remaining > 0)
            & (dpd >= 0)
        )
    )
    by_app = (
        loans.group_by(ID)
        .agg(
            pl.len().cast(pl.Float32).alias(FIELDS[0]),
            (-finite(month).max()).cast(pl.Float32).alias(FIELDS[1]),
            remaining.sum().cast(pl.Float32).alias(FIELDS[2]),
            remaining.max().cast(pl.Float32).alias(FIELDS[3]),
            (dpd > 0).any().cast(pl.Float32).alias(FIELDS[4]),
        )
        .collect(engine="streaming")
    )
    return spine.join(by_app, on=ID, how="left", maintain_order="left").with_columns(
        pl.col(FIELDS[0]).fill_null(0)
    )


def fit_fold(k: int, *, directory: Path, manifest: dict, digest: str, y: np.ndarray) -> None:
    pending = [
        (arm, width)
        for arm, width in SPEC.items()
        if not checkpoint_path(directory, arm, k).exists()
    ]
    if not pending:
        return
    fields = manifest["base_fields"]
    paths = manifest["paths"]
    end, cat_end = manifest["numeric_end"], manifest["categorical_end"]
    frame = pl.read_parquet(paths["base"], columns=[ID, "fold", *fields])
    active = pl.read_parquet(paths["active"])
    approval = pl.read_parquet(paths["approval"], columns=[ID, *NEW_FIELDS])
    pos = pl.read_parquet(directory / "pos_features.parquet")
    if any(not f[ID].equals(frame[ID]) for f in (active, approval, pos)):
        raise ValueError("POS inputs do not align to E030")
    mask = frame["fold"].to_numpy() == k
    tr, va = np.flatnonzero(~mask), np.flatnonzero(mask)
    ids = frame[ID].gather(va)
    design = E015Design(
        base=frame.select(fields[:end]).to_numpy(),
        raw_categories=[frame[c].to_list() for c in fields[end:cat_end]],
        text_categories=[],
        additional=frame.select(fields[cat_end:]).to_numpy(),
        fields=fields,
        profiles=[],
        eligible_history={},
        build_seconds=0.0,
    )
    xt, xv = design.encode(tr, va)
    categorical = [*design.category_indices, len(fields) + len(ACTIVE_FIELDS) + 1]
    ct, cv = fold_encode(approval[PREVIOUS_PRODUCT].to_list(), tr, va)
    ct[ct < 0], cv[cv < 0] = np.nan, np.nan
    extra = (
        active.select(ACTIVE_FIELDS)
        .hstack(approval.select(NEW_FIELDS[0], NEW_FIELDS[2]))
        .to_numpy()
    )
    xt = np.column_stack((xt, extra[tr, :3], ct, extra[tr, 3]))
    xv = np.column_stack((xv, extra[va, :3], cv, extra[va, 3]))
    p = pos.select(FIELDS).to_numpy()
    del frame, active, approval, pos, design
    for arm, width in pending:
        start = time.perf_counter()
        print(f"Fold {k + 1}/5 fitting {arm}", flush=True)
        prediction, detail = fit_predict(
            "lightgbm",
            manifest["model_config"],
            np.column_stack((xt, p[tr, :width])),
            np.column_stack((xv, p[va, :width])),
            y[tr],
            categorical,
            [],
            [],
        )
        auc = float(roc_auc_score(y[va], prediction))
        publish_parquet(
            checkpoint_path(directory, arm, k),
            pl.DataFrame({ID: ids, "prediction": prediction}),
            {
                "experiment": arm,
                "fold": k,
                "features_sha256": digest,
                "auc": auc,
                "seconds": time.perf_counter() - start,
                **detail,
            },
        )
        print(f"Fold {k + 1}/5 saved {arm}, AUC {auc:.6f}", flush=True)


def coverage(frame: pl.DataFrame) -> dict:
    n = frame[FIELDS[0]].to_numpy()
    return {
        "rows": frame.height,
        "active_snapshot": int((n > 0).sum()),
        "multiple_active_loans": int((n > 1).sum()),
        "active_dpd": int((frame[FIELDS[-1]].to_numpy() == 1).sum()),
    }


def run(directory: Path, workers: int) -> dict:
    start = time.perf_counter()
    p2 = verify_reference(DATA, MANIFEST, AUDIT / "p2_baseline_summary.json", FREEZE)
    previous = reference(DEVELOPMENT, DEVELOPMENT_SHA)
    old = previous["inputs"]
    paths = {
        "base": old["base_path"],
        "active": old["active_path"],
        "approval": str(Path(previous["oof_path"]).with_name("latest_approval.parquet")),
    }
    if (
        old["freeze"] != p2["freeze"]
        or old["arms"][CONTROL] != NEW_FIELDS
        or sha256_file(Path(lgb.basic._LIB._name)) != old["lightgbm_library_sha256"]
        or any(sha256_file(Path(v)) != old[f"{k}_sha256"] for k, v in paths.items())
    ):
        raise ValueError("E030 research inputs differ")
    base = read_metadata(Path(paths["base"]))
    assignments = pl.read_parquet(FREEZE / "fold_assignments.parquet").sort(ID)
    frame = pl.read_parquet(paths["base"], columns=[ID, "fold", BB_FLAG, EXT])
    labels = scan(DATA, "application_train.csv").select(ID, TARGET, PRODUCT).collect()
    frame = frame.join(labels, on=ID, how="left", maintain_order="left")
    control = pl.read_parquet(previous["oof_path"], columns=[ID, "fold", CONTROL])
    if any(not x.select(ID, "fold").equals(assignments) for x in (frame, control)):
        raise ValueError("Control and features do not match frozen folds")
    y, folds = frame[TARGET].to_numpy(), frame["fold"].to_numpy()
    reference_auc = previous["results"]["all"]["metrics"][CONTROL]["roc_auc"]
    if abs(roc_auc_score(y, control[CONTROL]) - reference_auc) > 1e-12:
        raise ValueError("Control AUC failed replay")
    pos_path = directory / "pos_features.parquet"
    if not pos_path.exists():
        publish_parquet(pos_path, pos_features(DATA, assignments.select(ID)))
    pos = pl.read_parquet(pos_path)
    if not pos[ID].equals(assignments[ID]) or pos.columns != [ID, *FIELDS]:
        raise ValueError("POS features or applicant order differs")
    profile = coverage(pos)
    print(f"Development POS support: {profile['active_snapshot']:,} applications", flush=True)
    manifest = {
        "freeze": old["freeze"],
        "paths": paths,
        "base_fields": base["base_fields"],
        "numeric_end": base["numeric_end"],
        "categorical_end": base["categorical_end"],
        "e030_report_sha256": DEVELOPMENT_SHA,
        "model_config": old["model_config"],
        "pos_features_sha256": sha256_file(pos_path),
        "protocol_sha256": sha256_file(PROTOCOL),
        "implementation_sha256": sha256_file(Path(__file__)),
        "arm_fields": {arm: list(FIELDS[:width]) for arm, width in SPEC.items()},
    }
    m = directory / "inputs.json"
    publish_once(m, json.dumps(manifest, indent=2, allow_nan=False))
    if read_json(m) != manifest:
        raise ValueError("POS run inputs differ from the original")
    digest = sha256_file(m)
    all_folds = [int(i) for i in np.unique(folds)]
    work = partial(fit_fold, directory=directory, manifest=manifest, digest=digest, y=y)
    if workers == 1:
        for k in all_folds:
            work(k)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(work, all_folds))

    scores = {CONTROL: control[CONTROL].to_numpy(), **{arm: np.empty(len(y)) for arm in ARMS}}
    fits = []
    for k in all_folds:
        mask = folds == k
        for arm in ARMS:
            path = checkpoint_path(directory, arm, k)
            scores[arm][mask], info = read_checkpoint(
                path, assignments[ID].filter(mask), arm, k, digest
            )
            fits.append({**info, "checkpoint_sha256": sha256_file(path)})
    oof = directory / "oof.parquet"
    predicted = assignments.with_columns(*(pl.Series(name, p) for name, p in scores.items()))
    if not publish_parquet(oof, predicted) and not pl.read_parquet(oof).equals(predicted):
        raise ValueError("Saved OOF differs from fold checkpoints")
    n = pos[FIELDS[0]].to_numpy()
    groups = {
        "all": np.ones(len(y), dtype=bool),
        "eligible_pos": n > 0,
        "pos_dpd": pos[FIELDS[-1]].to_numpy() == 1,
        "multiple_active_pos": n > 1,
    }
    paired = {}
    for group, use in groups.items():
        comparisons = {
            f"{b}_minus_{a}": delong_auc_difference(y[use], scores[a][use], scores[b][use])
            for a, b in CONTRASTS
        }
        if group == "all":
            for name, p in holm_adjust(
                {k: v["p_value_two_sided"] for k, v in comparisons.items()}
            ).items():
                comparisons[name]["holm_p"] = p
        paired[group] = {
            "rows": int(use.sum()),
            "positives": int(y[use].sum()),
            "paired": comparisons,
        }

    if sha256_file(FULL / "prepared.json") != FULL_MANIFEST_SHA:
        raise ValueError("E030 test manifest changed")
    metadata = read_json(FULL / "prepared.json")
    for name, hash_value in metadata["inference_artifact_sha256"].items():
        if sha256_file(FULL / name) != hash_value:
            raise ValueError("Test coverage inputs changed")
    test = scan(DATA, "application_test.csv").select(ID, PRODUCT).sort(ID).collect()
    if not test[ID].equals(pl.read_parquet(FULL / "ids.parquet")["test_id"]):
        raise ValueError("Test inputs are differently ordered")
    t = np.load(FULL / "test_inputs.npy", mmap_mode="r")
    dcell = assign_cells(
        frame[BB_FLAG].to_numpy(), frame[EXT].to_numpy(), frame[PRODUCT].to_numpy()
    )
    tcell = assign_cells(
        t[:, metadata["fields"].index(BB_FLAG)],
        t[:, metadata["fields"].index(EXT)],
        test[PRODUCT].to_numpy(),
    )
    s = stress_evaluate(y, folds, scores, dcell, tcell)
    summary = {
        key: {
            arm: {k: v for k, v in values.items() if k != "pair_breakdown"}
            for arm, values in item["models"].items()
        }
        for key, item in s.items()
    }
    return {
        "status": "DEVELOPMENT_COMPARISON_COMPLETE",
        "inputs": manifest,
        "inputs_sha256": digest,
        "oof_path": str(oof),
        "oof_sha256": sha256_file(oof),
        "fits": fits,
        "coverage": {"development": profile, "test": coverage(pos_features(DATA, test.select(ID)))},
        "results": paired,
        "stress": summary,
        "seconds": time.perf_counter() - start,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--resume", type=Path, metavar="RUN_DIR")
    args = parser.parse_args()
    prefix = "pos-obligations-"
    if args.resume is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        directory = RUNS / f"{prefix}{stamp}"
        directory.mkdir(parents=True, exist_ok=False)
    else:
        directory = args.resume
        if not directory.is_dir() or not directory.name.startswith(prefix):
            parser.error("--resume requires a POS obligations directory")
        stamp = directory.name.removeprefix(prefix)
    print(f"POS obligations run: {directory}", flush=True)
    report = AUDIT / f"pos_obligations_{stamp}.json"
    if report.exists():
        if sha256_file(directory / "oof.parquet") != read_json(report)["oof_sha256"]:
            raise ValueError("Saved POS OOF changed")
    else:
        publish_once(report, json.dumps(run(directory, args.workers), indent=2, allow_nan=False))
    print(report, flush=True)


if __name__ == "__main__":
    main()
