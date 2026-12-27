"""Compare two proxy keys under past-only and complete-batch behavior statistics."""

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
    encode,
    group_metrics,
    identity_audit,
    proxy_groups,
    read_core,
)
from drift_diagnostics import load_rolling, load_scores
from parallel_experiments import UID_KEYS, fit_candidate
from rolling_diagnostics import REPLICATES, SEED, pair_tables
from rolling_validation import (
    DAY,
    WINDOW,
    frozen_setup,
    partition,
    save_json,
    save_parquet,
)

PROTOCOL = Path("reports/PROXY_BEHAVIOR_PROTOCOL.md")
GROUP_KEYS = {"wide": PAST_PROXY, "anchor": UID_KEYS}
ARMS = {
    "e011": ("wide", "past"),
    "e012": ("anchor", "past"),
    "e013": ("wide", "batch"),
    "e014": ("anchor", "batch"),
}
FEATURES = (
    "proxy_event_count", "proxy_previous_days", "proxy_amount_mean",
    "proxy_amount_std", "proxy_c13_distinct",
)
METRICS = ("roc_auc", "average_precision")
COMPARISONS = {
    **{f"{arm}_minus_e001": {arm: 1, "e001": -1} for arm in ARMS},
    "anchor_minus_wide_past": {"e012": 1, "e011": -1},
    "anchor_minus_wide_batch": {"e014": 1, "e013": -1},
    "batch_minus_past_wide": {"e013": 1, "e011": -1},
    "batch_minus_past_anchor": {"e014": 1, "e012": -1},
    "interaction": {"e014": 1, "e012": -1, "e013": -1, "e011": 1},
}


def feature_labels(mode: str) -> list[str]:
    return [f"{mode}_{field}" for field in FEATURES]


def entity_statistics(stream: pl.DataFrame, keys: tuple[str, ...]) -> pl.DataFrame:
    """Reduce by key and second, then calculate both scopes without same-second events."""
    key_time = [*keys, TIME]
    events = (
        stream.select(ID, *key_time,
                      pl.when(pl.col("TransactionAmt").is_finite() & (pl.col("TransactionAmt") >= 0))
                      .then(pl.col("TransactionAmt").cast(pl.Float64)).alias("amount"),
                      pl.when(pl.col("C13").is_finite()).then(pl.col("C13")).alias("c13"))
        .drop_nulls(key_time)
    )
    lifetimes = events.drop_nulls("c13").group_by(*keys, "c13").agg(
        pl.col(TIME).min().alias("first_second"), pl.col(TIME).max().alias("last_second"),
    )
    newcomers = lifetimes.group_by(*keys, "first_second").agg(
        pl.len().cast(pl.Int64).alias("c13_first"),
        (pl.col("first_second") == pl.col("last_second")).sum().cast(pl.Int64).alias("c13_only"),
    ).rename({"first_second": TIME})
    buckets = (
        events.group_by(key_time).agg(
            pl.len().cast(pl.Int64).alias("events"),
            pl.col("amount").count().cast(pl.Int64).alias("amount_n"),
            pl.col("amount").sum().alias("amount_sum"),
            pl.col("amount").pow(2).sum().alias("amount_sq"),
        )
        .join(newcomers, on=key_time, how="left", validate="1:1")
        .with_columns(pl.col("c13_first", "c13_only").fill_null(0))
        .sort(key_time)
    )
    past_fields = ("events", "amount_n", "amount_sum", "amount_sq", "c13_first")
    batch_fields = past_fields[:-1]
    counts = buckets.with_columns(
        *((pl.col(field).cum_sum().over(*keys) - pl.col(field)).alias(f"past_{field}")
          for field in past_fields),
        *((pl.col(field).sum().over(*keys) - pl.col(field)).alias(f"batch_{field}")
          for field in batch_fields),
        (pl.col("c13_first").sum().over(*keys) - pl.col("c13_only")).alias("batch_c13_first"),
        ((pl.col(TIME) - pl.col(TIME).shift(1).over(*keys)) / DAY).alias("previous_days"),
    )
    result = []
    for mode in ("past", "batch"):
        n = pl.col(f"{mode}_amount_n")
        mean = pl.col(f"{mode}_amount_sum") / n
        variance = (pl.col(f"{mode}_amount_sq") / n - mean.pow(2)).clip(lower_bound=0)
        distinct = pl.col(f"{mode}_c13_first")
        expressions = (pl.col(f"{mode}_events"), pl.col("previous_days"),
                       pl.when(n >= 1).then(mean), pl.when(n >= 2).then(variance.sqrt()),
                       pl.when(distinct >= 1).then(distinct))
        result.extend(expr.cast(pl.Float32).alias(name) for expr, name in
                      zip(expressions, feature_labels(mode), strict=True))
    return stream.select(ID, *key_time).join(
        counts.select(*key_time, *result), on=key_time, how="left", validate="m:1",
        maintain_order="left",
    ).drop(key_time)


def audit_groups(
    stream: pl.DataFrame, valid: np.ndarray, no_identity: np.ndarray, product_w: np.ndarray,
) -> tuple[dict, dict]:
    fit, query = (stream.filter(pl.Series(mask)) for mask in (~valid, valid))
    status = {name: proxy_groups(fit, query, keys) for name, keys in GROUP_KEYS.items()}
    wide, anchor = (item["seen"] for item in status.values())
    joint = ~status["wide"]["incomplete"] & ~status["anchor"]["incomplete"]
    return {
        "all": np.ones(query.height, dtype=bool),
        "product_w": product_w,
        "identity_missing_wide_seen": no_identity & wide,
        "joint_complete": joint,
        "both_seen": joint & wide & anchor,
        "only_wide_seen": joint & wide & ~anchor,
        "only_anchor_seen": joint & ~wide & anchor,
        "neither_seen": joint & ~wide & ~anchor,
        "incomplete_either": ~joint,
    }, {name: {group: int(mask.sum()) for group, mask in item.items()}
        for name, item in status.items()}


def paired_day_intervals(labels: np.ndarray, predictions: dict, days: np.ndarray) -> dict:
    size = WINDOW // DAY
    credits = {}
    for arm, scores in predictions.items():
        pairs, credits[arm] = pair_tables(labels, scores, days, size)
    weight = np.random.default_rng(SEED).multinomial(
        size, np.full(size, 1 / size), size=REPLICATES,
    ).astype(float)
    denominator = np.einsum("bi,ij,bj->b", weight, pairs, weight)
    usable = denominator > 0
    return {
        name: np.quantile(
            np.einsum("bi,ij,bj->b", weight,
                      sum(coeff * credits[arm] for arm, coeff in terms.items()), weight)[usable]
            / denominator[usable], [0.025, 0.975],
        ).tolist() for name, terms in COMPARISONS.items()
    }


def contrasts(metrics: dict, intervals: dict) -> dict:
    result = {}
    for name, terms in COMPARISONS.items():
        scopes = {}
        for group in metrics["e001"]:
            rows = [metrics[arm][group] for arm in terms]
            scopes[group] = {metric: float(sum(coeff * row[metric] for coeff, row in
                                               zip(terms.values(), rows, strict=True)))
                             for metric in METRICS if all(metric in row for row in rows)}
        result[name] = {"scopes": scopes, "day_resample_auc_ci_95": intervals[name]}
    return result


def evaluate_window(
    info: dict, *, data: Path, reference: Path, out: Path, model: dict, manifest_hash: str,
) -> dict:
    name, start, stop = (info["window"][key] for key in ("name", "start", "stop"))
    core = read_core(data, labelled=True)
    assignments = pl.read_parquet(reference / "splits.parquet")
    time = core[TIME].to_numpy()
    masks = partition(time, core[ID].to_numpy(), start, stop)
    if not core[ID].equals(assignments[ID]) or any(
        not np.array_equal(mask, assignments[f"{name}_{key}"].to_numpy())
        for key, mask in masks.items()
    ):
        raise ValueError(f"Frozen masks differ for {name}")
    fit, val = masks["gap30"], masks["validation"]
    used = fit | val
    active = val[used]
    query = core.filter(pl.Series(val))
    predictions = {"e001": load_scores(reference, info, query, "gap30")}
    base = aligned_transactions(data, core).filter(pl.Series(used))
    if base.width != 391:
        raise ValueError("Expected all 391 E001 columns")
    X, V, cats, _ = encode(base, active)
    names = [*base.columns, *FEATURES]
    stream = (core.select(ID, TIME, *PAST_PROXY).filter(pl.Series(used))
              .hstack(base.select("TransactionAmt", "D1", "C13")))
    stream = stream.with_columns((pl.col(TIME) / DAY - pl.col("D1").cast(pl.Float64))
                                 .floor().cast(pl.Int32).alias(UID_KEYS[-1]))
    directory = out / name
    directory.mkdir(exist_ok=True)
    snapshots, features = {}, {}
    for key_name, columns in GROUP_KEYS.items():
        frame = entity_statistics(stream, columns)
        if not frame[ID].equals(stream[ID]):
            raise ValueError(f"History features changed the transaction spine for {name}/{key_name}")
        path = directory / f"features-{key_name}.parquet"
        if path.exists():
            if not pl.read_parquet(path).equals(frame):
                raise ValueError(f"Saved features changed for {name}/{key_name}")
        else:
            save_parquet(path, frame)
        snapshots[key_name] = digest(path)
        features[key_name] = frame

    no_identity = ~identity_audit(data, "train", core)["covered_mask"][val]
    product_w = base["ProductCD"].filter(pl.Series(active)).fill_null("").to_numpy() == "W"
    groups, key_support = audit_groups(stream, active, no_identity, product_w)
    y = core[TARGET].to_numpy()
    receipts, support = {}, {}
    for arm, (key, mode) in ARMS.items():
        extra = features[key].select(feature_labels(mode)).to_numpy()
        scores, receipts[arm] = fit_candidate(directory, arm, query.select(ID, TARGET),
                                             np.column_stack((X, extra[~active])),
                                             np.column_stack((V, extra[active])), y[fit],
                                             names, cats, model, None, manifest_hash)
        predictions[arm] = scores
        support[arm] = {"nonempty_validation_history": int((extra[active, 0] > 0).sum()),
                        "available_values": [int(n) for n in np.isfinite(extra[active]).sum(axis=0)]}
        print(f"{name}/{arm}: AUC {group_metrics(y[val], scores)['roc_auc']:.6f}", flush=True)

    metrics = {arm: {g: group_metrics(y[val][mask], p[mask]) for g, mask in groups.items()}
               for arm, p in predictions.items()}
    intervals = paired_day_intervals(y[val], predictions, (time[val] - start) // DAY)
    return {"window": name, "model_metrics": metrics, "contrasts": contrasts(metrics, intervals),
            "train_rows": int(fit.sum()), "feature_hashes": snapshots, "key_support": key_support,
            "available_support": support, "checkpoints": receipts}


def run(reference: Path, data: Path, out: Path, workers: int) -> None:
    earlier, files = frozen_setup(data)
    rolling, _ = load_rolling(reference, data)
    model = earlier["model"]
    if rolling["manifest"]["model"] != model:
        raise ValueError("Archived E001 model configurations differ")
    manifest = {
        "driver_sha256": digest(Path(__file__)),
        "protocol_sha256": digest(PROTOCOL),
        "rolling_report_sha256": digest(reference / "report.json"),
        "rolling_split_sha256": rolling["manifest"]["splits_sha256"],
        "source_hashes": {name: digest(Path(name)) for name in (
            "baseline.py", "rolling_validation.py", "rolling_diagnostics.py", "drift_diagnostics.py",
            "parallel_experiments.py",
        )},
        "data_files": files,
        "versions": earlier["versions"],
        "model": model,
        "arms": {name: list(settings) for name, settings in ARMS.items()},
        "features": list(FEATURES),
    }
    path = out / "manifest.json"
    save_json(path, manifest)
    manifest_hash = digest(path)
    worker = partial(evaluate_window, data=data, reference=reference, out=out,
                     model=model, manifest_hash=manifest_hash)
    if workers == 1:
        rows = [worker(info) for info in rolling["windows"]]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(worker, rolling["windows"]))

    means = {}
    for comp in COMPARISONS:
        summaries = {}
        for group in rows[0]["contrasts"][comp]["scopes"]:
            scoped = [r["contrasts"][comp]["scopes"][group] for r in rows]
            if all(scoped):
                summaries[group] = {metric: float(np.mean([d[metric] for d in scoped]))
                                    for metric in METRICS}
        means[comp] = summaries
    eligible = {}
    for arm in ARMS:
        comp = f"{arm}_minus_e001"
        wins = {g: sum(r["contrasts"][comp]["scopes"][g]["roc_auc"] > 0 for r in rows)
                for g in ("all", "product_w")}
        avg = means[comp]["all"]
        eligible[arm] = {"positive_auc_windows": wins, "passes": bool(
            min(wins.values()) >= 2 and avg["roc_auc"] >= 0.001 and avg["average_precision"] >= 0,
        )}
    save_json(out / "report.json", {
        "status": "PROXY_BEHAVIOR_DEVELOPMENT_COMPLETE",
        "run_directory": out.as_posix(),
        "manifest_sha256": manifest_hash,
        "manifest": manifest,
        "windows": rows,
        "equal_window_mean_contrasts": means,
        "screening": eligible,
    })
    print(f"Saved 2x2 proxy behavior report: {out / 'report.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rolling_run", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--resume", type=Path, metavar="RUN_DIR")
    args = parser.parse_args()
    if args.resume is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        directory = Path("artifacts/experiments") / f"proxy-behavior-{stamp}"
        directory.mkdir(parents=True, exist_ok=False)
    else:
        directory = args.resume
        if not directory.is_dir() or not directory.name.startswith("proxy-behavior-"):
            parser.error("--resume requires an existing proxy-behavior run directory")
    print(f"Proxy behavior run: {directory}", flush=True)
    run(args.rolling_run, args.data, directory, args.workers)


if __name__ == "__main__":
    main()
