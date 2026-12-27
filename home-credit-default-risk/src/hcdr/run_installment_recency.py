"""Compare payment selection and ordering on the frozen E015 development folds."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from hcdr.data_audit import sha256_file
from hcdr.relational_audit import scan
from hcdr.relational_features import KEY
from hcdr.run_artifacts import publish_once
from hcdr.run_p2 import metrics
from hcdr.run_p3a import verify_reference
from hcdr.run_p4 import CONTROL, P3C_HASH, E015Design, build_e015, fit_predict, reference
from hcdr.run_p4_1 import delong_auc_difference, holm_adjust
from hcdr.temporal_features import behavior_inputs, recent, summarize_signal

DATA = Path("data/raw/original")
FREEZE = Path("artifacts/validation")
AUDIT = Path("reports/audits")
MANIFEST = Path("data/manifest.local.yaml")
RUNS = Path("artifacts/experiments")
DATE = "DAYS_ENTRY_PAYMENT"
DUE = "DAYS_INSTALMENT"
LOAN = "SK_ID_PREV"
WINDOW_DAYS = 30
RECORD_LIMIT = 5
WINDOW = "W_INST_30"
LATEST = "K_INST_5"
ORDERED = "K_INST_5_ORDER"
ORDER_FIELDS = ("INST_LAST2_LAG_DELTA", "INST_LAST2_LATE_RATE_DELTA")
ARMS = (CONTROL, WINDOW, LATEST, ORDERED)
CONTRASTS = (
    (CONTROL, WINDOW), (CONTROL, LATEST), (WINDOW, LATEST),
    (LATEST, ORDERED), (CONTROL, ORDERED),
)
METADATA_KEY = "hcdr_installment_recency"


def latest_records(frame: pl.LazyFrame, count: int) -> pl.LazyFrame:
    return (
        frame.select(KEY, DATE, DUE, LOAN, "SIGNAL")
        .sort([DATE, DUE, LOAN], descending=[True, True, False], nulls_last=True)
        .group_by(KEY)
        .head(count)
    )


def installment_blocks(stream: pl.LazyFrame, spine: pl.DataFrame) -> dict:
    return {
        WINDOW: recent(stream, spine, WINDOW, LOAN, DATE, WINDOW_DAYS),
        LATEST: summarize_signal(latest_records(stream, RECORD_LIMIT), spine, LATEST, LOAN),
    }


def ordered_features(latest: pl.LazyFrame, spine: pl.DataFrame) -> pl.DataFrame:
    """Compare the last two records to the rest of the selected five."""
    lag = pl.col("SIGNAL").cast(pl.Float64)
    late = (lag > 0).cast(pl.Float64)
    date = pl.col(DATE)
    distinct_periods = date.slice(1, 1).first() > date.slice(2, 1).first()
    ordered = latest.sort([DATE, DUE, LOAN], descending=[True, True, False], nulls_last=True)
    by_customer = ordered.group_by(KEY).agg(
        *(
            pl.when(distinct_periods).then(signal.head(2).mean() - signal.slice(2).mean())
            .otherwise(None).alias(name)
            for signal, name in zip((lag, late), ORDER_FIELDS, strict=True)
        ),
    ).collect(engine="streaming")
    return spine.join(by_customer, on=KEY, how="left", maintain_order="left")


def comparisons(y: np.ndarray, fold: np.ndarray, oof: dict, cohorts: dict) -> list[dict]:
    results = []
    for name, member in cohorts.items():
        labels = y[member]
        class_counts = np.bincount(labels, minlength=2)
        if min(class_counts) < 2:
            continue
        predictions = {arm: oof[arm][member] for arm in ARMS}
        scores = {arm: metrics(labels, p) for arm, p in predictions.items()}
        pairs = []
        for baseline, candidate in CONTRASTS:
            pair = delong_auc_difference(labels, predictions[baseline], predictions[candidate])
            pair["baseline"] = baseline
            pair["candidate"] = candidate
            pairs.append(pair)
        if name == "all_development":
            keys = [f"{row['candidate']}_vs_{row['baseline']}" for row in pairs]
            adjusted = holm_adjust({
                key: row["p_value_two_sided"] for key, row in zip(keys, pairs, strict=True)
            })
            for key, row in zip(keys, pairs, strict=True):
                row["holm_p"] = adjusted[key]
        cohort_folds = fold[member]
        fold_aucs = []
        for k in sorted(set(cohort_folds.tolist())):
            mask = cohort_folds == k
            if np.unique(labels[mask]).size == 2:
                fold_aucs.append({
                    "fold": k,
                    "rows": int(mask.sum()),
                    "positive": int(labels[mask].sum()),
                    **{arm: float(roc_auc_score(labels[mask], p[mask]))
                       for arm, p in predictions.items()},
                })
        results.append({
            "cohort": name,
            "rows": int(labels.size),
            "positive": int(class_counts[1]),
            "metrics": scores,
            "pairwise_auc": pairs,
            "fold_aucs": fold_aucs,
        })
    return results


def publish_parquet(path: Path, frame: pl.DataFrame, metadata: dict | None = None) -> bool:
    """Publish a complete Parquet without replacing an existing checkpoint."""
    with NamedTemporaryFile(dir=path.parent, suffix=".parquet", delete=False) as file:
        staged = Path(file.name)
    try:
        tags = {METADATA_KEY: json.dumps(metadata, allow_nan=False)} if metadata else None
        frame.write_parquet(staged, metadata=tags)
        os.link(staged, path)
    except FileExistsError:
        return False
    finally:
        staged.unlink()
    return True


def read_metadata(path: Path) -> dict:
    return json.loads(pl.read_parquet_metadata(path)[METADATA_KEY])


def prepare_features(path: Path, frame: pl.DataFrame, p2: dict, p3c: dict, signature: dict) -> None:
    design = build_e015(DATA, frame, p2["features"], p3c["block_profiles"])
    spine = frame.select(KEY)
    stream = next(records for name, _, _, records in behavior_inputs(DATA, spine)
                  if name == "INST")
    print("Building matched payment summaries and order features", flush=True)
    blocks = installment_blocks(stream, spine)
    ordered = ordered_features(latest_records(stream, RECORD_LIMIT), spine)
    tables = [blocks[name][0] for name in (WINDOW, LATEST)] + [ordered]
    for table in tables:
        if not table[KEY].equals(spine[KEY]):
            raise ValueError("Payment feature alignment changed")
        if np.isinf(table.drop(KEY).to_numpy()).any():
            raise ValueError("Nonfinite payment feature")
    profiles = [profile for _, profile in blocks.values()]
    if any(len(profile["features"]) != 7 for profile in profiles):
        raise ValueError("Unexpected payment summary feature count")
    window, latest = (blocks[name][1]["features"] for name in (WINDOW, LATEST))
    window_n = tables[0][f"{WINDOW}_ROWS"].to_numpy()
    latest_n = tables[1][f"{LATEST}_ROWS"].to_numpy()
    if not np.array_equal(latest_n > 0, design.eligible_history["eligible_INST"]):
        raise ValueError("Latest-five coverage differs from eligible installment history")
    if (latest_n > RECORD_LIMIT).any():
        raise ValueError("Latest-five block has more than five records")
    numeric_end = design.base.shape[1]
    categorical_end = numeric_end + len(design.raw_categories)
    feature_frame = pl.concat([
        frame.select(KEY, "fold"),
        pl.DataFrame(design.base, schema=design.fields[:numeric_end], orient="row"),
        frame.select(design.fields[numeric_end:categorical_end]),
        pl.DataFrame(design.additional, schema=design.fields[categorical_end:], orient="row"),
        *(table.drop(KEY).cast(pl.Float32) for table in tables),
    ], how="horizontal")
    metadata = {
        "signature": signature,
        "base_fields": design.fields,
        "numeric_end": numeric_end,
        "categorical_end": categorical_end,
        "arm_fields": {
            CONTROL: [],
            WINDOW: window,
            LATEST: latest,
            ORDERED: latest + list(ORDER_FIELDS),
        },
        "selection": {
            "eligible_rows": "actual and planned payment dates strictly before application",
            "calendar_days": WINDOW_DAYS,
            "latest_row_count": RECORD_LIMIT,
            "tie_order": "actual date descending, planned date descending, loan ID ascending",
            "grain": "original rows with no deduplication",
            "sequence": "last two minus other selected rows; missing unless dates separate",
            "profiles": profiles,
            "identical_selected_applications": int((window_n == latest_n).sum()),
        },
    }
    publish_parquet(path, feature_frame, metadata)


def checkpoint_path(directory: Path, arm: str, fold: int) -> Path:
    return directory / f"fold-{fold + 1}-{arm}.parquet"


def read_checkpoint(
    path: Path, ids: pl.Series, arm: str, fold: int, feature_hash: str,
) -> tuple[np.ndarray, dict]:
    metadata = read_metadata(path)
    scores = pl.read_parquet(path)
    if (
        metadata["experiment"] != arm or metadata["fold"] != fold
        or metadata["features_sha256"] != feature_hash
        or scores.columns != [KEY, "prediction"] or not scores[KEY].equals(ids)
    ):
        raise ValueError(f"Checkpoint does not match the frozen feature snapshot: {path}")
    values = scores["prediction"].to_numpy()
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError(f"Invalid checkpoint probabilities: {path}")
    return values, metadata


def fit_fold(
    fold_id: int, *, path: Path, feature_hash: str, metadata: dict, y: np.ndarray,
) -> None:
    directory = path.parent
    pending = [arm for arm in ARMS if not checkpoint_path(directory, arm, fold_id).exists()]
    if not pending:
        return
    frame = pl.read_parquet(path)
    mask = frame["fold"].to_numpy() == fold_id
    tr, va = np.flatnonzero(~mask), np.flatnonzero(mask)
    all_fields = metadata["base_fields"]
    numeric_end, categorical_end = metadata["numeric_end"], metadata["categorical_end"]
    design = E015Design(
        base=frame.select(all_fields[:numeric_end]).to_numpy(),
        raw_categories=[frame[name].to_list() for name in all_fields[numeric_end:categorical_end]],
        text_categories=[], additional=frame.select(all_fields[categorical_end:]).to_numpy(),
        fields=all_fields, profiles=[], eligible_history={}, build_seconds=0.0,
    )
    xt, xv = design.encode(tr, va)
    ids = frame[KEY].gather(va)
    cfg = metadata["signature"]["model_config"]
    for arm in pending:
        start = time.perf_counter()
        print(f"Fold {fold_id + 1}/5 fitting {arm}", flush=True)
        arm_fields = metadata["arm_fields"][arm]
        train, valid = xt, xv
        if arm_fields:
            extra = frame.select(arm_fields).to_numpy()
            train, valid = np.column_stack((xt, extra[tr])), np.column_stack((xv, extra[va]))
        pred, info = fit_predict(
            "lightgbm", cfg, train, valid, y[tr], design.category_indices, [], [],
        )
        auc = float(roc_auc_score(y[va], pred))
        result = pl.DataFrame({KEY: ids, "prediction": pred})
        publish_parquet(checkpoint_path(directory, arm, fold_id), result, {
            "experiment": arm, "fold": fold_id, "auc": auc, "features_sha256": feature_hash,
            "seconds": time.perf_counter() - start, **info,
        })
        print(f"Fold {fold_id + 1}/5 saved {arm}, AUC {auc:.6f}", flush=True)
        del train, valid


def run(run_id: str, run_dir: Path, workers: int) -> dict:
    tick = time.perf_counter()
    p2 = verify_reference(DATA, MANIFEST, AUDIT / "p2_baseline_summary.json", FREEZE)
    p3c = reference(AUDIT / "p3c_temporal_summary.json", P3C_HASH)
    freeze = p3c["freeze"]
    if p2["freeze"] != freeze:
        raise ValueError("Reference reports use different development folds")
    versions = {name: version("scikit-learn" if name == "sklearn" else name)
                for name in p3c["versions"]}
    if versions != p3c["versions"]:
        raise ValueError("Software differs from the historical E015 environment")
    assignments = pl.read_parquet(FREEZE / "fold_assignments.parquet").sort(KEY)
    frame = (scan(DATA, "application_train.csv").join(assignments.lazy(), on=KEY, how="inner")
             .sort(KEY).collect(engine="streaming"))
    if not frame.select(KEY, "fold").equals(assignments):
        raise ValueError("Application join does not preserve the frozen development folds")
    y, fold = (frame[c].to_numpy() for c in ("TARGET", "fold"))
    if y.size != freeze["development_rows"] or int(y.sum()) != freeze["development_positive"]:
        raise ValueError("Development labels do not match the frozen population")
    historical = pl.read_parquet(p3c["oof_path"]).sort(KEY)
    if not historical.select(KEY, "fold").equals(assignments):
        raise ValueError("Historical E015 scores use different application IDs or folds")
    historical_scores = historical[CONTROL].to_numpy()
    expected = next(r for r in p3c["summary"] if r["experiment"] == CONTROL)
    historical_metrics = metrics(y, historical_scores)
    if any(abs(value - expected[k]) > 1e-12 for k, value in historical_metrics.items()):
        raise ValueError("Historical E015 metrics failed replay")
    del historical

    signature = {
        "run_id": run_id,
        "freeze": freeze,
        "historical_p3c_report_sha256": P3C_HASH,
        "model_config": p3c["model_config"],
        "versions": versions,
        "lightgbm_library_sha256": sha256_file(Path(lgb.basic._LIB._name)),
        "implementation_sha256": {
            path.name: sha256_file(path) for path in (
                Path(__file__),
                *(Path("src/hcdr") / f"{module}.py" for module in (
                    "run_p4", "run_p2", "run_p3a", "adversarial_validation",
                    "temporal_features", "relational_features", "relational_audit",
                )),
            )
        },
    }
    path = run_dir / "features.parquet"
    if not path.exists():
        print("Preparing an immutable feature snapshot", flush=True)
        prepare_features(path, frame, p2, p3c, signature)
    del frame
    metadata = read_metadata(path)
    if metadata["signature"] != signature:
        raise ValueError("Run inputs changed. Start a new run for the new configuration.")
    feature_hash = sha256_file(path)
    snapshot = pl.read_parquet(
        path, columns=[KEY, "fold", f"{WINDOW}_ROWS", f"{LATEST}_ROWS", ORDER_FIELDS[0]],
    )
    if not snapshot.select(KEY, "fold").equals(assignments):
        raise ValueError("Feature snapshot rows differ from frozen folds")
    window_n, latest_n = (snapshot[f"{name}_ROWS"].to_numpy() for name in (WINDOW, LATEST))
    has_history = latest_n > 0
    cohort_masks = {
        "all_development": np.ones(y.size, dtype=bool),
        "no_eligible_installments": ~has_history,
        "sparse_0_to_4_in_30d_with_history": has_history & (window_n < RECORD_LIMIT),
        "zero_in_30d_with_history": has_history & (window_n == 0),
        "one_to_four_in_30d": (window_n > 0) & (window_n < RECORD_LIMIT),
        "dense_5_or_more_in_30d": window_n >= RECORD_LIMIT,
        "latest_five_reaches_before_30d": latest_n > window_n,
        "order_features_observed": np.isfinite(snapshot[ORDER_FIELDS[0]].to_numpy()),
    }

    folds = sorted(set(fold.tolist()))
    pending = []
    for k in folds:
        va = np.flatnonzero(fold == k)
        ids = assignments[KEY].gather(va)
        for arm in ARMS:
            checkpoint = checkpoint_path(run_dir, arm, k)
            if checkpoint.exists():
                read_checkpoint(checkpoint, ids, arm, k, feature_hash)
        if any(not checkpoint_path(run_dir, arm, k).exists() for arm in ARMS):
            pending.append(k)
    fit = partial(fit_fold, path=path, feature_hash=feature_hash, metadata=metadata, y=y)
    if workers == 1:
        for k in pending:
            fit(k)
    elif pending:
        with ProcessPoolExecutor(max_workers=min(workers, len(pending))) as pool:
            list(pool.map(fit, pending))

    oof = {name: np.empty(y.size) for name in ARMS}
    fits = []
    for k in folds:
        va = np.flatnonzero(fold == k)
        for arm in ARMS:
            checkpoint = checkpoint_path(run_dir, arm, k)
            oof[arm][va], fit_info = read_checkpoint(
                checkpoint, assignments[KEY].gather(va), arm, k, feature_hash,
            )
            fits.append(fit_info)
    scored_path = run_dir / "oof.parquet"
    oof_frame = assignments.with_columns(
        pl.Series("rows_in_30_days", window_n.astype(np.uint32)),
        pl.Series("rows_in_latest_5", latest_n.astype(np.uint32)),
        pl.Series("order_features_observed", cohort_masks["order_features_observed"]),
        *(pl.Series(name, pred) for name, pred in oof.items()),
    )
    if not publish_parquet(scored_path, oof_frame):
        if not pl.read_parquet(scored_path).equals(oof_frame):
            raise ValueError(f"Pre-existing OOF does not match fold checkpoints: {scored_path}")
    return {
        **signature,
        "status": "DEVELOPMENT_COMPARISON_COMPLETE",
        "scope": "five frozen development folds, within labelled distribution",
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "historical_E015_auc": historical_metrics["roc_auc"],
        "refit_vs_historical_max_abs_probability_delta": float(
            np.max(np.abs(oof[CONTROL] - historical_scores))
        ),
        "feature_count": {
            arm: len(metadata["base_fields"]) + len(fields)
            for arm, fields in metadata["arm_fields"].items()
        },
        "features_sha256": feature_hash,
        "selection": metadata["selection"],
        "fits": fits,
        "cohort_results": comparisons(y, fold, oof, cohort_masks),
        "oof_path": str(scored_path),
        "oof_sha256": sha256_file(scored_path),
        "holdout_evaluated": False,
        "test_predictions_generated": False,
        "elapsed_seconds": time.perf_counter() - tick,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, metavar="RUN_DIR")
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    prefix = "installment-recency-"
    if args.resume is None:
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        run_dir = RUNS / f"{prefix}{run_id}"
        run_dir.mkdir(parents=True, exist_ok=False)
    else:
        run_dir = args.resume
        if not run_dir.is_dir() or not run_dir.name.startswith(prefix):
            parser.error("--resume requires an existing installment-recency run directory")
        run_id = run_dir.name.removeprefix(prefix)
    print(f"Installment recency run: {run_dir}", flush=True)
    path = AUDIT / f"installment_recency_{run_id}.json"
    if path.exists():
        report = json.loads(path.read_text(encoding="utf-8"))
        if sha256_file(run_dir / "oof.parquet") != report["oof_sha256"]:
            raise ValueError("Completed run OOF differs from its aggregate report")
    else:
        report = run(run_id, run_dir, args.workers)
        publish_once(path, json.dumps(report, indent=2, allow_nan=False))
    print(path, flush=True)


if __name__ == "__main__":
    main()
