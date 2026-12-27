"""Test one strictly historical amount feature on the frozen gap windows."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl

from baseline import (
    ID,
    PAST_PROXY,
    TARGET,
    TIME,
    aligned_transactions,
    digest,
    group_metrics,
    identity_audit,
    proxy_groups,
    read_core,
)
from drift_diagnostics import load_rolling, load_scores
from rolling_diagnostics import day_bootstrap
from rolling_validation import (
    DAY,
    frozen_setup,
    get_scores,
    partition,
    read_json,
    save_json,
)

FEATURE = "prior_90d_log_amount_deviation"
AMOUNT = "TransactionAmt"
KEYS = (*PAST_PROXY, "ProductCD")
LOOKBACK = 90 * DAY
MIN_HISTORY = 3
METRICS = ("roc_auc", "average_precision")
PROTOCOL = Path("reports/AMOUNT_HISTORY_PROTOCOL.md")
DIAGNOSTIC = Path("reports/transaction_drift.json")


def historical_amount(frame: pl.DataFrame) -> pl.Series:
    """Calculate deviation within the supplied transaction stream in original row order."""
    log_amount = (
        pl.when(pl.col(AMOUNT).is_finite() & (pl.col(AMOUNT) >= 0))
        .then(pl.col(AMOUNT).cast(pl.Float64).log1p())
        .alias("log_amount")
    )
    events = frame.select(*KEYS, TIME, log_amount).drop_nulls([*KEYS, TIME]).sort(*KEYS, TIME)
    past = (
        events.rolling(TIME, period=f"{LOOKBACK}i", closed="left", group_by=list(KEYS))
        .agg(pl.col("log_amount").count().alias("prior_count"),
             pl.col("log_amount").median().alias("prior_median"))
        .unique()
    )
    return (
        frame.select(*KEYS, TIME, log_amount)
        .join(past, on=[*KEYS, TIME], how="left", validate="m:1", maintain_order="left")
        .select(pl.when(pl.col("prior_count") >= MIN_HISTORY)
                .then(pl.col("log_amount") - pl.col("prior_median"))
                .cast(pl.Float32).alias(FEATURE))
        .to_series()
    )


def score_group(labels: np.ndarray, old: np.ndarray, new: np.ndarray, mask: np.ndarray) -> dict:
    earlier = group_metrics(labels[mask], old[mask])
    updated = group_metrics(labels[mask], new[mask])
    return {
        "rows": earlier["rows"],
        "positives": earlier["positives"],
        "e001": {metric: earlier.get(metric) for metric in METRICS},
        "e005": {metric: updated.get(metric) for metric in METRICS},
        "delta": {metric: updated[metric] - earlier[metric] for metric in METRICS
                  if metric in earlier},
    }


def evaluate_window(
    info: dict, *, data: Path, reference: Path, out: Path, model: dict, manifest_hash: str,
) -> dict:
    name, start, stop = (info["window"][key] for key in ("name", "start", "stop"))
    core = read_core(data, labelled=True)
    time = core[TIME].to_numpy()
    masks = partition(time, core[ID].to_numpy(), start, stop)
    assignments = pl.read_parquet(reference / "splits.parquet")
    if not core[ID].equals(assignments[ID]) or any(
        not np.array_equal(mask, assignments[f"{name}_{key}"].to_numpy())
        for key, mask in masks.items()
    ):
        raise ValueError(f"Original split changed for {name}")
    val, chosen = masks["validation"], masks["gap30"]
    both = chosen | val
    query = core.filter(pl.Series(val))
    old = load_scores(reference, info, query, "gap30")
    base = aligned_transactions(data, core)
    if base.width != 391:
        raise ValueError("Original E001 transaction fields changed")
    stream = core.select(*PAST_PROXY, TIME).hstack(base.select("ProductCD", AMOUNT))
    extra = historical_amount(stream.filter(pl.Series(both)))
    # Scatter nulls to excluded rows so get_scores can reuse the frozen full-spine masks.
    indices = pl.Series(np.cumsum(both) - 1).set(pl.Series(~both), None)
    augmented = base.with_columns(extra.gather(indices))
    directory = out / name
    directory.mkdir(exist_ok=True)
    new, checkpoint = get_scores(directory, augmented, core, chosen, val, model,
                                 "e005", manifest_hash)
    label = query[TARGET].to_numpy()
    available = extra.filter(pl.Series(val[both])).is_not_null().to_numpy()
    identity = identity_audit(data, "train", core)["covered_mask"][val]
    seen = proxy_groups(core.filter(pl.Series(chosen)), query, PAST_PROXY)["seen"]
    focus = ~identity & seen
    w = base["ProductCD"].filter(pl.Series(val)).fill_null("").to_numpy() == "W"
    groups = {
        "all": np.ones(query.height, dtype=bool),
        "identity_missing_seen": focus,
        "product_w": w,
        "covered": available,
        "uncovered": ~available,
        "identity_missing_seen_covered": focus & available,
        "identity_missing_seen_uncovered": focus & ~available,
    }
    result = {g: score_group(label, old, new, mask) for g, mask in groups.items()}
    days = (time[val] - start) // DAY
    for group in ("all", "identity_missing_seen"):
        mask = groups[group]
        result[group]["day_resample_ci_95"] = day_bootstrap(
            label[mask], old[mask], new[mask], days[mask],
        )
    print(f"{name}: E005 AUC {result['all']['e005']['roc_auc']:.6f}, "
          f"coverage {available.mean():.2%}", flush=True)
    return {"window": name, "train_rows": int(chosen.sum()), "groups": result,
            "checkpoint": checkpoint}


def run(data: Path, reference: Path, out: Path, workers: int) -> None:
    previous, files = frozen_setup(data)
    rolling, _ = load_rolling(reference, data)
    evidence = read_json(DIAGNOSTIC)
    rolling_sha = digest(reference / "report.json")
    if (evidence["status"] != "DRIFT_DIAGNOSTICS_COMPLETE"
            or evidence["rolling_report_sha256"] != rolling_sha
            or evidence["driver_sha256"] != digest(Path("drift_diagnostics.py"))
            or rolling["manifest"]["model"] != previous["model"]):
        raise ValueError("E005 requires the archived rolling study and matching diagnostics")
    manifest = {
        "driver_sha256": digest(Path(__file__)),
        "protocol_sha256": digest(PROTOCOL),
        "diagnostic_sha256": digest(DIAGNOSTIC),
        "rolling_report_sha256": rolling_sha,
        "rolling_split_sha256": rolling["manifest"]["splits_sha256"],
        "source_hashes": {name: digest(Path(name)) for name in (
            "baseline.py", "rolling_validation.py", "rolling_diagnostics.py", "drift_diagnostics.py",
        )},
        "data_files": files,
        "model": previous["model"],
        "versions": previous["versions"],
        "feature": {"name": FEATURE, "keys": list(KEYS), "lookback_seconds": LOOKBACK,
                    "minimum_prior_transactions": MIN_HISTORY},
    }
    path = out / "manifest.json"
    save_json(path, manifest)
    worker = partial(evaluate_window, data=data, reference=reference, out=out,
                     model=previous["model"], manifest_hash=digest(path))
    if workers == 1:
        rows = [worker(info) for info in rolling["windows"]]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(worker, rolling["windows"]))
    means = {
        group: {arm: {metric: float(np.mean([r["groups"][group][arm][metric] for r in rows]))
                      for metric in METRICS} for arm in ("e001", "e005", "delta")}
        for group in rows[0]["groups"]
    }
    wins = {g: sum(r["groups"][g]["delta"]["roc_auc"] > 0 for r in rows)
            for g in ("all", "identity_missing_seen")}
    selected = (means["all"]["delta"]["roc_auc"] >= 0.001
                and min(wins.values()) >= 2 and means["all"]["delta"]["average_precision"] >= 0)
    save_json(out / "report.json", {
        "status": "AMOUNT_HISTORY_DEVELOPMENT_COMPLETE",
        "manifest_sha256": digest(path),
        "manifest": manifest,
        "run_directory": out.as_posix(),
        "windows": rows,
        "equal_window_means": means,
        "auc_positive_windows": wins,
        "select_for_independent_confirmation": selected,
    })
    print(f"Saved E005 report: {out / 'report.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rolling_run", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--resume", type=Path, metavar="RUN_DIR")
    args = parser.parse_args()
    if args.resume is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        out = Path("artifacts/experiments") / f"amount-history-{stamp}"
        out.mkdir(parents=True, exist_ok=False)
    else:
        out = args.resume
        if not out.is_dir() or not out.name.startswith("amount-history-"):
            parser.error("--resume requires an existing amount-history run directory")
    print(f"E005 run directory: {out}", flush=True)
    run(args.data, args.rolling_run, out, args.workers)


if __name__ == "__main__":
    main()
