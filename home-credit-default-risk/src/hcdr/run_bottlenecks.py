"""Test active-loan representation, leaf capacity and bureau balance on frozen E015 folds."""

from __future__ import annotations

import argparse
import json
import os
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

from hcdr.data_audit import sha256_file
from hcdr.finish_p1 import peak_rss_bytes
from hcdr.relational_audit import scan
from hcdr.relational_features import KEY, bureau_eligible, finite, selected
from hcdr.run_artifacts import publish_once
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
from hcdr.run_p4 import CONTROL, P3C_HASH, E015Design, fit_predict, reference
from hcdr.run_p4_1 import delong_auc_difference, holm_adjust

ACTIVE_FIELDS = ("BUR_ACTIVE_DEBT_CREDIT_RATIO", "BUR_ACTIVE_MAX_LOAN_DEBT_CREDIT_RATIO")
BB_FLAG = "BB_AVAILABLE"
ACTIVE_ARMS = (CONTROL, "E021_active", "E022_leaves63", "E023_active_leaves63")
BB_ARMS = (CONTROL, "E024_without_bb", "E025_bb_flag_only")
RECENCY_ID = "20261128T092011144559Z"
RECENCY_SHA = "27f9acfa4d8bdec279539fe4bbb1d7a3b13d587c62ff99e57453e30be5d94498"
PROTOCOL = Path("docs/BOTTLENECK_EXPERIMENT.md")


def active_loan_features(root: Path, spine: pl.DataFrame) -> pl.DataFrame:
    debt, credit = finite("AMT_CREDIT_SUM_DEBT"), finite("AMT_CREDIT_SUM")
    eligible = bureau_eligible(selected(scan(root, "bureau.csv"), spine)).filter(
        (pl.col("CREDIT_ACTIVE") == "Active") & (debt >= 0) & (credit > 0),
    )
    per_applicant = (
        eligible.group_by(KEY)
        .agg(
            (debt.sum() / credit.sum()).cast(pl.Float32).alias(ACTIVE_FIELDS[0]),
            (debt / credit).max().cast(pl.Float32).alias(ACTIVE_FIELDS[1]),
        )
        .collect(engine="streaming")
    )
    result = spine.join(per_applicant, on=KEY, how="left", maintain_order="left")
    if (
        not result[KEY].equals(spine[KEY])
        or np.isinf(result.select(ACTIVE_FIELDS).to_numpy()).any()
    ):
        raise ValueError("Invalid active-bureau feature matrix")
    return result


def arm_configs(fields: list[str], control_config: dict) -> dict:
    if len(fields) != 289 or BB_FLAG not in fields or control_config["num_leaves"] != 31:
        raise ValueError("E015 schema or leaf count changed")
    bb = [name for name in fields if name.startswith(("BB_", "W_BB_"))]
    if len(bb) != 24:
        raise ValueError("Expected the 10 full-history and 14 window bureau-balance fields")
    a, b, c, d = ACTIVE_ARMS
    _, e, f = BB_ARMS
    return {
        a: {"add": [], "drop": [], "config": control_config},
        b: {"add": list(ACTIVE_FIELDS), "drop": [], "config": control_config},
        c: {"add": [], "drop": [], "config": {**control_config, "num_leaves": 63}},
        d: {"add": list(ACTIVE_FIELDS), "drop": [], "config": {**control_config, "num_leaves": 63}},
        e: {"add": [], "drop": bb, "config": control_config},
        f: {"add": [], "drop": [name for name in bb if name != BB_FLAG], "config": control_config},
    }


def fit_fold(
    fold_id: int,
    *,
    run_dir: Path,
    snapshot: Path,
    manifest_hash: str,
    base: dict,
    specs: dict,
    y: np.ndarray,
) -> None:
    pending = [
        arm
        for arm in specs
        if arm != CONTROL and not checkpoint_path(run_dir, arm, fold_id).exists()
    ]
    if not pending:
        return
    fields = base["base_fields"]
    numeric, categorical = base["numeric_end"], base["categorical_end"]
    frame = pl.read_parquet(snapshot, columns=[KEY, "fold", *fields])
    active = pl.read_parquet(run_dir / "active_features.parquet")
    if not active[KEY].equals(frame[KEY]):
        raise ValueError("Active feature rows differ from E015")
    extras = active.select(ACTIVE_FIELDS).to_numpy()
    valid = frame["fold"].to_numpy() == fold_id
    tr, va = np.flatnonzero(~valid), np.flatnonzero(valid)
    ids = frame[KEY].gather(va)
    design = E015Design(
        base=frame.select(fields[:numeric]).to_numpy(),
        raw_categories=[frame[col].to_list() for col in fields[numeric:categorical]],
        text_categories=[],
        additional=frame.select(fields[categorical:]).to_numpy(),
        fields=fields,
        profiles=[],
        eligible_history={},
        build_seconds=0.0,
    )
    xt, xv = design.encode(tr, va)
    cat_indices = design.category_indices
    del design, frame
    for arm in pending:
        tick = time.perf_counter()
        spec = specs[arm]
        train, validation = xt, xv
        if spec["add"]:
            train = np.column_stack((xt, extras[tr]))
            validation = np.column_stack((xv, extras[va]))
        if spec["drop"]:
            keep = [index for index, col in enumerate(fields) if col not in spec["drop"]]
            if keep[:categorical] != list(range(categorical)):
                raise ValueError("Dropping bureau features would change category indices")
            train, validation = xt[:, keep], xv[:, keep]
        print(f"Fold {fold_id + 1}/5 fitting {arm}", flush=True)
        pred, info = fit_predict(
            "lightgbm",
            spec["config"],
            train,
            validation,
            y[tr],
            cat_indices,
            [],
            [],
        )
        auc = float(roc_auc_score(y[va], pred))
        publish_parquet(
            checkpoint_path(run_dir, arm, fold_id),
            pl.DataFrame({KEY: ids, "prediction": pred}),
            {
                "experiment": arm,
                "fold": fold_id,
                "auc": auc,
                **info,
                "features_sha256": manifest_hash,
                "seconds": time.perf_counter() - tick,
                "peak_rss_bytes": peak_rss_bytes(),
            },
        )
        print(f"Fold {fold_id + 1}/5 saved {arm}, AUC {auc:.6f}", flush=True)
        del train, validation


def evaluate(
    y: np.ndarray, fold: np.ndarray, oof: dict, active: np.ndarray, bb: np.ndarray
) -> dict:
    a, b, c, d = ACTIVE_ARMS
    _, e, f = BB_ARMS
    studies = {
        "active_and_capacity": (
            ACTIVE_ARMS,
            [(a, b), (a, c), (c, d), (b, d), (a, d)],
            {"has_usable_active_loan": active},
        ),
        "bb_coverage": (
            BB_ARMS,
            [(a, e), (e, f), (f, a)],
            {"bb_available": bb, "bb_unavailable": ~bb},
        ),
    }
    results = {}
    for study, (arms, contrasts, subgroups) in studies.items():
        results[study] = {}
        for cohort, mask in {"all": np.ones(y.size, dtype=bool), **subgroups}.items():
            labels = y[mask]
            scores = {arm: metrics(labels, oof[arm][mask]) for arm in arms}
            paired = {
                f"{candidate}_minus_{control}": delong_auc_difference(
                    labels,
                    oof[control][mask],
                    oof[candidate][mask],
                )
                for control, candidate in contrasts
            }
            group = {
                "rows": int(mask.sum()),
                "positive": int(labels.sum()),
                "metrics": scores,
                "paired": paired,
                "folds": [],
            }
            if cohort == "all":
                adjusted = holm_adjust({k: v["p_value_two_sided"] for k, v in paired.items()})
                for key, value in adjusted.items():
                    paired[key]["holm_p"] = value
            for k in np.unique(fold):
                local = mask & (fold == k)
                fold_aucs = {arm: float(roc_auc_score(y[local], oof[arm][local])) for arm in arms}
                group["folds"].append(
                    {
                        "fold": int(k),
                        "rows": int(local.sum()),
                        "positive": int(y[local].sum()),
                        "auc": fold_aucs,
                    }
                )
            if study == "active_and_capacity":
                base_aucs = {arm: data["roc_auc"] for arm, data in scores.items()}
                group["interaction_auc"] = (base_aucs[d] - base_aucs[c]) - (
                    base_aucs[b] - base_aucs[a]
                )
                for row in group["folds"]:
                    v = row["auc"]
                    row["interaction_auc"] = (v[d] - v[c]) - (v[b] - v[a])
            results[study][cohort] = group
    return results


def run(run_dir: Path, workers: int) -> dict:
    tick = time.perf_counter()
    p2 = verify_reference(DATA, MANIFEST, AUDIT / "p2_baseline_summary.json", FREEZE)
    p3c = reference(AUDIT / "p3c_temporal_summary.json", P3C_HASH)
    recency = reference(AUDIT / f"installment_recency_{RECENCY_ID}.json", RECENCY_SHA)
    snapshot = RUNS / f"installment-recency-{RECENCY_ID}" / "features.parquet"
    snapshot_hash = sha256_file(snapshot)
    if snapshot_hash != recency["features_sha256"]:
        raise ValueError("E015 feature snapshot changed")
    base = read_metadata(snapshot)
    freeze = p3c["freeze"]
    versions = {
        name: version("scikit-learn" if name == "sklearn" else name) for name in p3c["versions"]
    }
    dll_hash = sha256_file(Path(lgb.basic._LIB._name))
    if (
        p2["freeze"] != freeze
        or base["signature"]["freeze"] != freeze
        or base["signature"]["model_config"] != p3c["model_config"]
        or versions != p3c["versions"]
        or dll_hash != recency["lightgbm_library_sha256"]
    ):
        raise ValueError("Environment or frozen E015 design changed")

    assignments = pl.read_parquet(FREEZE / "fold_assignments.parquet").sort(KEY)
    frame = (
        scan(DATA, "application_train.csv")
        .select(KEY, "TARGET")
        .join(assignments.lazy(), on=KEY, how="inner")
        .sort(KEY)
        .collect(engine="streaming")
    )
    baseline = pl.read_parquet(Path(p3c["oof_path"]), columns=[KEY, "fold", CONTROL]).sort(KEY)
    replay = pl.read_parquet(Path(recency["oof_path"]), columns=[KEY, "fold", CONTROL]).sort(KEY)
    flags = pl.read_parquet(snapshot, columns=[KEY, "fold", BB_FLAG])
    if any(not table.select(KEY, "fold").equals(assignments) for table in (frame, replay, flags)):
        raise ValueError("Inputs do not match frozen application IDs and folds")
    if not baseline.equals(replay):
        raise ValueError("Historical and refitted E015 predictions differ")
    y, fold = (frame[col].to_numpy() for col in ("TARGET", "fold"))
    if y.size != freeze["development_rows"] or int(y.sum()) != freeze["development_positive"]:
        raise ValueError("Development labels do not match the frozen population")
    historical = next(row for row in p3c["summary"] if row["experiment"] == CONTROL)
    if abs(roc_auc_score(y, baseline[CONTROL].to_numpy()) - historical["roc_auc"]) > 1e-12:
        raise ValueError("Historical E015 AUC changed")
    active_path = run_dir / "active_features.parquet"
    if not active_path.exists():
        publish_parquet(active_path, active_loan_features(DATA, assignments.select(KEY)))
    extra = pl.read_parquet(active_path)
    if not extra[KEY].equals(assignments[KEY]):
        raise ValueError("Active-loan features do not match the frozen rows")
    specs = arm_configs(base["base_fields"], p3c["model_config"])
    manifest_path = run_dir / "inputs.json"
    manifest = {
        "freeze": freeze,
        "versions": versions,
        "python": platform.python_version(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "host": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
        },
        "lightgbm_library_sha256": dll_hash,
        "p3c_report_sha256": P3C_HASH,
        "recency_report_sha256": RECENCY_SHA,
        "e015_snapshot": str(snapshot),
        "e015_snapshot_sha256": snapshot_hash,
        "active_features_sha256": sha256_file(active_path),
        "e015_oof_sha256": p3c["oof_sha256"],
        "arms": specs,
        "implementation_sha256": {
            path.name: sha256_file(path)
            for path in (
                Path(__file__),
                PROTOCOL,
                *(
                    Path("src/hcdr") / f"{module}.py"
                    for module in (
                        "run_p4",
                        "run_p4_1",
                        "run_p2",
                        "run_p3a",
                        "run_installment_recency",
                        "adversarial_validation",
                        "relational_features",
                        "relational_audit",
                    )
                ),
            )
        },
    }
    publish_once(manifest_path, json.dumps(manifest, indent=2, allow_nan=False))
    if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Frozen run inputs changed")
    manifest_hash = sha256_file(manifest_path)
    folds = [int(k) for k in np.unique(fold)]
    for k in folds:
        ids = assignments[KEY].filter(fold == k)
        for arm in specs.keys() - {CONTROL}:
            path = checkpoint_path(run_dir, arm, k)
            if path.exists():
                read_checkpoint(path, ids, arm, k, manifest_hash)
    fit = partial(
        fit_fold,
        run_dir=run_dir,
        snapshot=snapshot,
        manifest_hash=manifest_hash,
        base=base,
        specs=specs,
        y=y,
    )
    if workers == 1:
        for k in folds:
            fit(k)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(folds))) as pool:
            list(pool.map(fit, folds))

    oof = {arm: np.empty(y.size) for arm in specs}
    oof[CONTROL] = baseline[CONTROL].to_numpy()
    fits = []
    for k in folds:
        mask = fold == k
        for arm in specs:
            if arm == CONTROL:
                continue
            path = checkpoint_path(run_dir, arm, k)
            oof[arm][mask], info = read_checkpoint(
                path, assignments[KEY].filter(mask), arm, k, manifest_hash
            )
            fits.append({**info, "checkpoint_sha256": sha256_file(path)})
    active = extra[ACTIVE_FIELDS[0]].is_not_null().to_numpy()
    bb = flags[BB_FLAG].to_numpy() == 1
    rows = assignments.with_columns(
        pl.Series("has_usable_active_loan", active),
        pl.Series("bb_available", bb),
        *(pl.Series(arm, pred) for arm, pred in oof.items()),
    )
    oof_path = run_dir / "oof.parquet"
    if not publish_parquet(oof_path, rows) and not pl.read_parquet(oof_path).equals(rows):
        raise ValueError("Completed OOF differs from the fold checkpoints")
    return {
        "status": "DEVELOPMENT_COMPARISONS_COMPLETE",
        "inputs": manifest,
        "inputs_sha256": manifest_hash,
        "fits": fits,
        "study_results": evaluate(y, fold, oof, active, bb),
        "oof_path": str(oof_path),
        "oof_sha256": sha256_file(oof_path),
        "holdout_evaluated": False,
        "kaggle_submitted": False,
        "elapsed_seconds": time.perf_counter() - tick,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, metavar="RUN_DIR")
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    prefix = "bottlenecks-"
    if args.resume is None:
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        directory = RUNS / f"{prefix}{run_id}"
        directory.mkdir(parents=True, exist_ok=False)
    else:
        directory = args.resume
        if not directory.is_dir() or not directory.name.startswith(prefix):
            parser.error("--resume requires an existing bottlenecks run directory")
        run_id = directory.name.removeprefix(prefix)
    print(f"Bottleneck run: {directory}", flush=True)
    report_path = AUDIT / f"bottlenecks_{run_id}.json"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if sha256_file(directory / "oof.parquet") != report["oof_sha256"]:
            raise ValueError("Completed run OOF differs from its aggregate report")
    else:
        publish_once(
            report_path, json.dumps(run(directory, args.workers), indent=2, allow_nan=False)
        )
    print(report_path, flush=True)


if __name__ == "__main__":
    main()
