"""Compare E014 with three frozen card1 frequency strategies."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl

from baseline import CATEGORIES, ID, TARGET, TIME, aligned_transactions, digest, encode, proxy_groups, read_core
from d15_origin_experiment import day_intervals, differences, metric_rows
from long_proxy_batch import REPLICATES
from parallel_experiments import UID_KEYS, fit_candidate
from proxy_behavior_experiment import FEATURES, feature_labels
from proxy_group_features import LONG, SHORT, references
from rolling_diagnostics import SEED
from rolling_validation import DAY, GAP, WINDOW, frozen_setup, read_json, save_json, save_parquet

PROTOCOL = Path("reports/CARD1_FREQUENCY_PROTOCOL.md")
RAW = "card1"
FREQUENCY = "card1_log_frequency"
HISTORICAL = "training_frequency"
BATCH = "batch_frequency"
ARMS = {"e030": (HISTORICAL, True), "e031": (HISTORICAL, False), "e032": (BATCH, True)}


def frequency_features(stream: pl.DataFrame, is_test: np.ndarray) -> pl.DataFrame:
    counts = stream.select(ID, RAW).with_columns(pl.Series("in_fit", ~is_test).cast(pl.Int64))
    counts = counts.with_columns(pl.col("in_fit").sum().over(RAW).alias("fit_count"),
                                 pl.len().over(RAW).cast(pl.Int64).alias("batch_count"))
    observed = pl.col(RAW).is_not_null()
    return counts.select(
        ID, pl.when(observed).then((pl.col("fit_count") - pl.col("in_fit")).log1p()).cast(pl.Float32)
        .alias(HISTORICAL),
        pl.when(observed).then((pl.col("batch_count") - 1).log1p()).cast(pl.Float32).alias(BATCH),
    )


def evaluate(item: dict, *, data: Path, out: Path, model: dict, stamp: str, arms: tuple[str, ...]) -> dict:
    case = item["case"]
    name, start, end = (case[k] for k in ("name", "start", "end"))
    core = read_core(data, labelled=True)
    times, y = core[TIME].to_numpy(), core[TARGET].to_numpy()
    fit, val = times <= start - GAP, (times >= start) & (times < end)
    if (int(fit.sum()), int(y[fit].sum())) != (case["train_rows"], case["train_positives"]):
        raise ValueError(f"Archived training rows changed for {name}")
    used = fit | val
    active = val[used]
    expected = core.select(ID, TARGET).filter(pl.Series(val))
    base = aligned_transactions(data, core).filter(pl.Series(used))
    if base.width != 391:
        raise ValueError("Expected the original 391 E014 inputs")
    names = [*base.columns, *FEATURES]
    train, query, _, _ = encode(base, active)
    w = base["ProductCD"].filter(pl.Series(active)).fill_null("").to_numpy() == "W"
    stream = core.select(ID, TIME, RAW, "addr1").filter(pl.Series(used)).hstack(base.select("D1"))
    stream = stream.with_columns((pl.col(TIME) / DAY - pl.col("D1").cast(pl.Float64))
                                 .floor().cast(pl.Int32).alias(UID_KEYS[-1]))
    del base
    old = Path(item["source"]) / name
    pred, features = old / "e014-predictions.parquet", old / item["feature_file"]
    if digest(pred) != item["checkpoint"]["predictions_sha256"] or digest(features) != item["feature_sha256"]:
        raise ValueError(f"E014 control files changed for {name}")
    control, coarse = pl.read_parquet(pred), pl.read_parquet(features)
    if not control.select(ID, TARGET).equals(expected) or not coarse[ID].equals(stream[ID]):
        raise ValueError("Frozen E014 transaction IDs or labels changed")
    directory = out / name
    directory.mkdir(exist_ok=True)
    frequencies = frequency_features(stream, active)
    snapshot = directory / "frequency-features.parquet"
    if snapshot.exists():
        if not pl.read_parquet(snapshot).equals(frequencies):
            raise ValueError(f"Frequency checkpoint changed for {name}")
    else:
        save_parquet(snapshot, frequencies)
    old_block = coarse.select(feature_labels("batch")).to_numpy()
    train = np.column_stack((train, old_block[~active]))
    query = np.column_stack((query, old_block[active]))
    fit_spine, val_spine = (stream.filter(pl.Series(mask)) for mask in (~active, active))
    unseen = proxy_groups(fit_spine, val_spine, UID_KEYS)["unseen_complete"] & (old_block[active, 0] > 0)
    unseen_card1 = proxy_groups(fit_spine, val_spine, (RAW,))["unseen_complete"]
    masks = {"all": np.ones(expected.height, bool), "product_w": w,
             "unseen_batch_peer": unseen, "unseen_batch_peer_w": unseen & w,
             "unseen_card1": unseen_card1}
    scores, receipts = {"e014": control["prediction"].to_numpy()}, {}
    full_positions = np.arange(len(names))
    for a in arms:
        field, retain_category = ARMS[a]
        positions = full_positions if retain_category else full_positions[full_positions != names.index(RAW)]
        columns = [names[i] for i in positions] + [FREQUENCY]
        categories = [i for i, field_name in enumerate(columns) if field_name in CATEGORIES]
        extra = frequencies[field].to_numpy()
        print(f"Fitting {name}/{a}", flush=True)
        scores[a], receipts[a] = fit_candidate(
            directory, a, expected, np.column_stack((train[:, positions], extra[~active])),
            np.column_stack((query[:, positions], extra[active])), y[fit], columns, categories, model, None, stamp,
        )

    labels, days = y[val], (times[val] - start) // DAY
    weights = {a: {a: 1, "e014": -1} for a in arms}
    if "e030" in arms:
        weights.update({f"{a}_minus_e030": {a: 1, "e030": -1} for a in arms if a != "e030"})
    metrics = metric_rows(labels, scores, masks)
    segments = []
    for band in range(case["windows"]):
        group = days // (WINDOW // DAY) == band
        rows = metric_rows(labels, scores, {g: m & group for g, m in masks.items()})
        segments.append({"band": band + 1, "metrics": rows, "deltas": differences(rows, weights)})
    validation_frequency = frequencies.filter(pl.Series(active))
    coverage = {g: {c: {"non_null": int((m & validation_frequency[c].is_not_null().to_numpy()).sum()),
                        "positive_reference": int((m & (validation_frequency[c].fill_null(0).to_numpy() > 0)).sum())}
                    for c in (HISTORICAL, BATCH)} for g, m in masks.items()}
    result = {"case": case, "metrics": metrics, "deltas": differences(metrics, weights), "segments": segments,
              "conditional_day_ci_95": day_intervals(labels, scores, days, w, case["windows"] * WINDOW // DAY),
              "coverage": coverage, "features_sha256": digest(snapshot), "checkpoints": receipts}
    print(name, {a: round(row["all"]["roc_auc"], 7) for a, row in metrics.items()}, flush=True)
    return result


def run(data: Path, out: Path, workers: int) -> None:
    previous, files = frozen_setup(data)
    cases, models = references()
    if len(cases) != 3 or any(model != previous["model"] for model in models.values()):
        raise ValueError("Expected the three compatible archived E014 controls")
    short = read_json(SHORT)
    later = next(r for r in short["cases"] if r["case"]["name"] == "long84")
    confirm = {"case": {**later["case"], "windows": 3, "train_rows": later["train_rows"],
                         "train_positives": later["train_positives"]}, "source": short["run_directory"],
               "feature_file": "features-anchor-batch.parquet", "feature_sha256": later["feature_hash"],
               "checkpoint": later["checkpoints"]["e014"]}
    manifest = {"driver_sha256": digest(Path(__file__)), "protocol_sha256": digest(PROTOCOL),
                "data_files": files, "versions": previous["versions"], "model": previous["model"],
                "arms": {a: list(v) for a, v in ARMS.items()}, "cases": cases, "confirmation_case": confirm,
                "gap_seconds": GAP, "bootstrap": {"seed": SEED, "draws": REPLICATES},
                "references_sha256": {str(p): digest(p) for p in (SHORT, LONG)},
                "related_source_sha256": {p: digest(Path(p)) for p in (
                    "baseline.py", "d15_origin_experiment.py", "long_proxy_batch.py", "parallel_experiments.py",
                    "proxy_behavior_experiment.py", "proxy_group_features.py", "rolling_diagnostics.py",
                    "rolling_validation.py",
                )}}
    path = out / "manifest.json"
    save_json(path, manifest)
    work = partial(evaluate, data=data, out=out, model=previous["model"], stamp=digest(path))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        screen = list(pool.map(partial(work, arms=tuple(ARMS)), cases))
    save_json(out / "screen.json", {"results": screen})
    long = [r for r in screen if r["case"]["windows"] > 1]
    minimum_lift = {a: min(r["deltas"][a]["all"]["roc_auc"] for r in long) for a in ARMS}
    eligible = [a for a in ARMS if minimum_lift[a] > 0
                and all(r["conditional_day_ci_95"][a][k][1] >= 0 for k in ("w_auc", "w_ap") for r in long)]
    candidate = max(eligible, key=minimum_lift.__getitem__, default=None)
    confirmation = work(confirm, arms=(candidate,)) if candidate else None
    save_json(out / "report.json", {"status": "CARD1_FREQUENCY_COMPLETE", "manifest": manifest,
                                     "manifest_sha256": digest(path), "run_directory": out.as_posix(),
                                     "screen": screen, "candidate": candidate, "confirmation": confirmation})
    print(f"Saved {out / 'report.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.resume:
        out = args.resume
        if not out.is_dir() or not out.name.startswith("card1-frequency-"):
            parser.error("--resume expects an existing card1-frequency directory")
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        out = Path("artifacts/experiments") / f"card1-frequency-{stamp}"
        out.mkdir(parents=True, exist_ok=False)
    print(f"Card1 frequency experiment: {out}", flush=True)
    run(args.data, out, args.workers)


if __name__ == "__main__":
    main()
