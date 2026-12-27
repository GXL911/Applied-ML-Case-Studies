"""Run the D15 origin and agreement factorial using the archived E014 control."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl

from baseline import ID, TARGET, TIME, aligned_transactions, digest, encode, group_metrics, proxy_groups, read_core
from long_proxy_batch import PRODUCT, REPLICATES, ap_order, weighted_ap
from parallel_experiments import UID_KEYS, fit_candidate
from proxy_behavior_experiment import FEATURES, METRICS, feature_labels
from proxy_group_features import LONG, SHORT, references
from rolling_diagnostics import SEED, pair_tables
from rolling_validation import DAY, GAP, WINDOW, frozen_setup, read_json, save_json, save_parquet

PROTOCOL = Path("reports/D15_ORIGIN_PROTOCOL.md")
ORIGIN = "d15_origin_day"
AGREEMENT = "d15_anchor_agreement"
DATE = "transaction_day_control"
SECONDS = "origin_seconds"
ARMS = {"e023": (ORIGIN,), "e024": (AGREEMENT,), "e025": (ORIGIN, AGREEMENT)}
CALENDAR = {"e026": (DATE,)}


def nearby_counts(rows: pl.DataFrame, keys: tuple[str, ...], prefix: str) -> pl.DataFrame:
    """Return valid row count and inclusive one-day neighbor count in each block."""
    ordered = rows.sort(*keys, SECONDS).with_columns(pl.struct(*keys).rle_id().alias("block"))
    _, starts, sizes = np.unique(ordered["block"].to_numpy(), return_index=True, return_counts=True)
    origins = ordered[SECONDS].to_numpy()
    nearby = np.ones(len(origins), dtype=np.int64)
    multiple = sizes > 1
    for start, size in zip(starts[multiple], sizes[multiple], strict=True):
        block = slice(start, start + size)
        values = origins[block]
        nearby[block] = (np.searchsorted(values, values + DAY, side="right")
                         - np.searchsorted(values, values - DAY, side="left"))
    return ordered.select(ID).with_columns(pl.Series(f"{prefix}_size", np.repeat(sizes, sizes)),
                                          pl.Series(f"{prefix}_nearby", nearby))


def d15_features(stream: pl.DataFrame) -> pl.DataFrame:
    d15 = pl.col("D15").cast(pl.Float64)
    origin = stream.with_columns(
        pl.when(d15.is_finite() & (d15 >= 0)).then(pl.col(TIME) - DAY * d15).alias(SECONDS),
    )
    events = origin.drop_nulls([*UID_KEYS, SECONDS])
    whole = nearby_counts(events, UID_KEYS, "anchor")
    same_second = nearby_counts(events, (*UID_KEYS, TIME), "second")
    peers = pl.col("anchor_size") - pl.col("second_size")
    matches = pl.col("anchor_nearby") - pl.col("second_nearby")
    ratios = whole.join(same_second, on=ID, validate="1:1").select(
        ID, pl.when(peers > 0).then(matches / peers).cast(pl.Float32).alias(AGREEMENT),
    )
    return origin.select(
        ID, (pl.col(SECONDS) / DAY).cast(pl.Float32).alias(ORIGIN),
        (pl.col(TIME) / DAY).cast(pl.Float32).alias(DATE),
    ).join(ratios, on=ID, how="left", validate="1:1", maintain_order="left")


def metric_rows(y: np.ndarray, scores: dict, masks: dict) -> dict:
    return {a: {g: group_metrics(y[m], p[m]) for g, m in masks.items()} for a, p in scores.items()}


def contrasts(scores: dict) -> dict:
    result = {a: {a: 1, "e014": -1} for a in scores if a != "e014"}
    if all(a in scores for a in ARMS):
        result["interaction"] = {"e025": 1, "e023": -1, "e024": -1, "e014": 1}
    if "e026" in scores:
        result.update({f"{a}_minus_e026": {a: 1, "e026": -1} for a in scores if a in ("e023", "e025")})
    return result


def differences(metrics: dict, weights: dict) -> dict:
    baseline = metrics["e014"]
    return {name: {g: {key: sum(c * metrics[a][g][key] for a, c in coefficients.items())
                       for key in METRICS if key in row}
                   for g, row in baseline.items()} for name, coefficients in weights.items()}


def day_intervals(y: np.ndarray, scores: dict, days: np.ndarray, w: np.ndarray, n_days: int) -> dict:
    draws = np.random.default_rng(SEED).multinomial(n_days, np.full(n_days, 1 / n_days), size=REPLICATES)
    samples = {}
    for metric, mask in (("overall_auc", np.ones(len(y), dtype=bool)), ("w_auc", w)):
        samples[metric] = {}
        for a, p in scores.items():
            pairs, credit = pair_tables(y[mask], p[mask], days[mask], n_days)
            total = np.einsum("bi,ij,bj->b", draws, pairs, draws)
            valid = total > 0
            samples[metric][a] = np.einsum("bi,ij,bj->b", draws, credit, draws)[valid] / total[valid]
    labels_w, days_w = y[w], days[w]
    ap_draws = draws[(draws @ np.bincount(days_w, weights=labels_w, minlength=n_days)) > 0]
    samples["w_ap"] = {}
    for a, p in scores.items():
        order, ties = ap_order(p[w])
        target, day = labels_w[order], days_w[order]
        samples["w_ap"][a] = np.array([weighted_ap(target, draw[day], ties) for draw in ap_draws])
    return {name: {metric: np.quantile(sum(c * values[a] for a, c in weights.items()), [0.025, 0.975]).tolist()
                   for metric, values in samples.items()} for name, weights in contrasts(scores).items()}


def run_case(item: dict, *, data: Path, out: Path, model: dict, stamp: str, arms: dict) -> dict:
    spec = item["case"]
    name, start, end = (spec[k] for k in ("name", "start", "end"))
    core = read_core(data, labelled=True)
    time, y = core[TIME].to_numpy(), core[TARGET].to_numpy()
    fit, val = time <= start - GAP, (time >= start) & (time < end)
    if int(fit.sum()) != spec["train_rows"] or int(y[fit].sum()) != spec["train_positives"]:
        raise ValueError(f"Training roles changed for {name}")
    used = fit | val
    active = val[used]
    expected = core.select(ID, TARGET).filter(pl.Series(val))
    base = aligned_transactions(data, core).filter(pl.Series(used))
    if base.width != 391:
        raise ValueError("Expected 391 original fields")
    train, query, categories, _ = encode(base, active)
    stream = core.select(ID, TIME, "card1", "addr1").filter(pl.Series(used)).hstack(base.select("D1", "D15"))
    stream = stream.with_columns((pl.col(TIME) / DAY - pl.col("D1").cast(pl.Float64))
                                 .floor().cast(pl.Int32).alias(UID_KEYS[-1]))
    reference = Path(item["source"]) / name
    control_path, feature_path = reference / "e014-predictions.parquet", reference / item["feature_file"]
    if digest(control_path) != item["checkpoint"]["predictions_sha256"] or digest(feature_path) != item["feature_sha256"]:
        raise ValueError(f"The E014 control changed for {name}")
    control, anchor = pl.read_parquet(control_path), pl.read_parquet(feature_path)
    if not control.select(ID, TARGET).equals(expected) or not anchor[ID].equals(stream[ID]):
        raise ValueError(f"E014 transaction IDs or labels changed for {name}")
    extras = d15_features(stream)
    if not extras[ID].equals(stream[ID]):
        raise ValueError("Feature calculation changed transaction order")
    directory = out / name
    directory.mkdir(exist_ok=True)
    snapshot = directory / "d15-features.parquet"
    if snapshot.exists():
        if not pl.read_parquet(snapshot).equals(extras):
            raise ValueError(f"Saved D15 features differ for {name}")
    else:
        save_parquet(snapshot, extras)

    common = anchor.select(feature_labels("batch")).to_numpy()
    train = np.column_stack((train, common[~active]))
    query = np.column_stack((query, common[active]))
    fields = [*base.columns, *FEATURES]
    w = base[PRODUCT].filter(pl.Series(active)).fill_null("").to_numpy() == "W"
    del base
    support = proxy_groups(stream.filter(pl.Series(~active)), stream.filter(pl.Series(active)), UID_KEYS)
    count = anchor[feature_labels("batch")[0]].to_numpy()[active]
    unseen = support["unseen_complete"] & (count > 0)
    masks = {"all": np.ones(expected.height, dtype=bool), "product_w": w,
             "unseen_batch_peer": unseen, "unseen_batch_peer_w": unseen & w}
    scores, receipts = {"e014": control["prediction"].to_numpy()}, {}
    for a, columns in arms.items():
        print(f"Fitting {name}/{a} with {int(fit.sum()):,} training rows", flush=True)
        x = extras.select(columns).to_numpy()
        scores[a], receipts[a] = fit_candidate(
            directory, a, expected, np.column_stack((train, x[~active])), np.column_stack((query, x[active])),
            y[fit], [*fields, *columns], categories, model, None, stamp,
        )
    labels, days = y[val], (time[val] - start) // DAY
    metrics, weights = metric_rows(labels, scores, masks), contrasts(scores)
    segments = []
    for band in range(spec["windows"]):
        band_mask = days // (WINDOW // DAY) == band
        rows = metric_rows(labels, scores, {g: m & band_mask for g, m in masks.items()})
        segments.append({"band": band + 1, "metrics": rows, "deltas": differences(rows, weights)})
    coverage = {g: {f: int((extras[f].is_not_null().to_numpy()[active] & m).sum())
                    for f in (ORIGIN, AGREEMENT)} for g, m in masks.items()}
    result = {"case": spec, "metrics": metrics, "deltas": differences(metrics, weights), "segments": segments,
              "conditional_day_ci_95": day_intervals(labels, scores, days, w, spec["windows"] * WINDOW // DAY),
              "coverage": coverage, "features_sha256": digest(snapshot), "checkpoints": receipts}
    print(name, {a: round(row["all"]["roc_auc"], 7) for a, row in metrics.items()}, flush=True)
    return result


def select_candidate(screens: list, calendar: list) -> str | None:
    long = [r for r in screens if r["case"]["windows"] > 1]
    calendar_lift = {r["case"]["name"]: r["deltas"]["e026"]["all"]["roc_auc"] for r in calendar}
    eligible = {}
    for a, fields in ARMS.items():
        benchmark = calendar_lift if ORIGIN in fields else {}
        lifts = {r["case"]["name"]: r["deltas"][a]["all"]["roc_auc"] for r in long}
        if (all(delta > max(0, benchmark.get(name, 0)) for name, delta in lifts.items())
                and all(r["conditional_day_ci_95"][a][m][1] >= 0 for r in long for m in ("w_auc", "w_ap"))):
            eligible[a] = (min(lifts.values()), -len(fields))
    return max(eligible, key=eligible.__getitem__, default=None)


def run(data: Path, out: Path, workers: int) -> None:
    previous, files = frozen_setup(data)
    cases, models = references()
    if len(cases) != 3 or any(model != previous["model"] for model in models.values()):
        raise ValueError("Expected three archived screening scenarios with E014 parameters")
    short = read_json(SHORT)
    later = next(r for r in short["cases"] if r["case"]["name"] == "long84")
    confirm = {"case": {**later["case"], "windows": 3, "train_rows": later["train_rows"],
                         "train_positives": later["train_positives"]},
               "source": short["run_directory"], "feature_file": "features-anchor-batch.parquet",
               "feature_sha256": later["feature_hash"], "checkpoint": later["checkpoints"]["e014"]}
    manifest = {"driver_sha256": digest(Path(__file__)), "protocol_sha256": digest(PROTOCOL),
                "data_files": files, "model": previous["model"], "versions": previous["versions"],
                "day_bootstrap_seed": SEED, "day_bootstrap_replicates": REPLICATES, "gap_seconds": GAP,
                "cases": cases, "confirmation_case": confirm, "arms": {k: list(v) for k, v in (ARMS | CALENDAR).items()},
                "references_sha256": {str(p): digest(p) for p in (SHORT, LONG)},
                "related_source_sha256": {p: digest(Path(p)) for p in (
                    "baseline.py", "rolling_validation.py", "rolling_diagnostics.py", "proxy_behavior_experiment.py",
                    "parallel_experiments.py", "long_proxy_batch.py", "proxy_group_features.py",
                )}}
    path = out / "manifest.json"
    save_json(path, manifest)
    work = partial(run_case, data=data, out=out, model=previous["model"], stamp=digest(path))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        screen = list(pool.map(partial(work, arms=ARMS), cases))
        save_json(out / "screen.json", {"results": screen})
        calendar = []
        if any(r["deltas"]["e023"]["all"]["roc_auc"] > 0 for r in screen):
            calendar = list(pool.map(partial(work, arms=CALENDAR), cases))
            save_json(out / "calendar.json", {"results": calendar})
    candidate = select_candidate(screen, calendar)
    confirmation = None
    if candidate:
        arms = {candidate: ARMS[candidate]}
        if ORIGIN in arms[candidate] and calendar:
            arms.update(CALENDAR)
        confirmation = work(confirm, arms=arms)
    save_json(out / "report.json", {"status": "D15_ORIGIN_COMPLETE", "manifest": manifest,
                                     "manifest_sha256": digest(path), "run_directory": out.as_posix(),
                                     "screen": screen, "calendar": calendar, "selected_candidate": candidate,
                                     "confirmation": confirmation})
    print(f"Saved {out / 'report.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.resume:
        out = args.resume
        if not out.is_dir() or not out.name.startswith("d15-origin-"):
            parser.error("--resume expects an existing d15-origin directory")
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        out = Path("artifacts/experiments") / f"d15-origin-{stamp}"
        out.mkdir(parents=True, exist_ok=False)
    print(f"D15 experiment: {out}", flush=True)
    run(args.data, out, args.workers)


if __name__ == "__main__":
    main()
