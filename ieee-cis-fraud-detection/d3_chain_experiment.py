"""Compare E014 aggregations with D3-linked and coarse-fallback peers."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl

from baseline import ID, TARGET, TIME, aligned_transactions, digest, encode, proxy_groups, read_core
from d15_origin_experiment import day_intervals, differences, metric_rows
from long_proxy_batch import PRODUCT, REPLICATES
from parallel_experiments import UID_KEYS, fit_candidate
from proxy_behavior_experiment import FEATURES, entity_statistics, feature_labels
from proxy_group_features import LONG, SHORT, references
from rolling_diagnostics import SEED, pair_tables
from rolling_validation import DAY, GAP, WINDOW, frozen_setup, read_json, save_json, save_parquet

PROTOCOL = Path("reports/D3_CHAIN_PROTOCOL.md")
CHAIN = "d3_chain_id"
PARENT = "d3_parent_id"
CANDIDATES = "d3_candidate_count"
ARMS = ("e027", "e028")


def d3_links(stream: pl.DataFrame) -> pl.DataFrame:
    """Find unique earlier rows and group the connected chains by their root IDs."""
    ordered = stream.select(ID, TIME, "D3", *UID_KEYS).drop_nulls(UID_KEYS).sort(*UID_KEYS, TIME, ID)
    blocks = ordered.select(pl.struct(*UID_KEYS).rle_id()).to_series().to_numpy()
    _, starts, counts = np.unique(blocks, return_index=True, return_counts=True)
    times, ids = ordered[TIME].to_numpy(), ordered[ID].to_numpy()
    d3 = np.asarray(ordered["D3"].to_numpy(), dtype=np.float64)
    valid = np.isfinite(d3) & (d3 >= 0)
    candidates = np.zeros(ordered.height, dtype=np.int64)
    parent = np.full(ordered.height, -1, dtype=np.int64)
    multiple = counts > 1
    for start, size in zip(starts[multiple], counts[multiple], strict=True):
        block = slice(start, start + size)
        local_time = times[block]
        actual = np.flatnonzero(valid[block]) + start
        back_day = np.floor(times[actual] / DAY - d3[actual])
        first = np.searchsorted(local_time, (back_day - 1) * DAY, side="left")
        before = np.minimum(times[actual], (back_day + 2) * DAY)
        last = np.searchsorted(local_time, before, side="left")
        count = np.maximum(last - first, 0)
        single = count == 1
        candidates[actual] = count
        parent[actual[single]] = start + first[single]

    linked = parent >= 0
    root = np.arange(ordered.height, dtype=np.int64)
    if np.any(parent[linked] >= root[linked]):
        raise ValueError("D3 links must go to strictly earlier events")
    root[linked] = parent[linked]
    while not np.array_equal(root, root[root]):
        root = root[root]
    found = ordered.select(ID).with_columns(
        pl.Series(CHAIN, ids[root]),
        pl.Series(CANDIDATES, candidates).set(~pl.Series(valid), None),
        pl.Series(PARENT, ids[parent]).set(~pl.Series(linked), None),
    )
    return stream.select(ID).join(found, on=ID, how="left", validate="1:1", maintain_order="left")


def chain_features(stream: pl.DataFrame, links: pl.DataFrame) -> pl.DataFrame:
    if not links[ID].equals(stream[ID]):
        raise ValueError("D3 links and transaction inputs have different IDs")
    return entity_statistics(stream.hstack(links.select(CHAIN)), (CHAIN,)).select(ID, *feature_labels("batch"))


def cover(masks: dict, active: np.ndarray, links: pl.DataFrame, coarse: pl.DataFrame, fine: pl.DataFrame) -> dict:
    fields = feature_labels("batch")
    raw_count = links[CANDIDATES].fill_null(-1).to_numpy()[active]
    complete = links[CHAIN].is_not_null().to_numpy()[active]
    coarse_peer = coarse[fields[0]].fill_null(0).to_numpy()[active] > 0
    fine_peer = fine[fields[0]].fill_null(0).to_numpy()[active] > 0
    if np.any(fine_peer & ~coarse_peer):
        raise ValueError("A D3 chain escaped its E014 group")
    support = {"missing_key": ~complete, "unavailable_d3": complete & (raw_count == -1),
               "zero_candidates": raw_count == 0, "unique_candidate": raw_count == 1,
               "multiple_candidates": raw_count > 1, "coarse_peer": coarse_peer, "chain_peer": fine_peer,
               "coarse_peer_lost": coarse_peer & ~fine_peer}
    return {g: {**{k: int((m & condition).sum()) for k, condition in support.items()},
                "non_null": {label: {f: int((m & table[f].is_not_null().to_numpy()[active]).sum()) for f in fields}
                             for label, table in (("coarse", coarse), ("chain", fine))}}
            for g, m in masks.items()}


def pair_contributions(y: np.ndarray, scores: dict, w: np.ndarray) -> dict:
    pairs, baseline = pair_tables(y, scores["e014"], w.astype(np.int8), 2)
    result = {}
    for a in scores.keys() - {"e014"}:
        _, credit = pair_tables(y, scores[a], w.astype(np.int8), 2)
        delta = (credit - baseline) / pairs.sum()
        result[a] = {"w_vs_w": float(delta[1, 1]), "other_vs_other": float(delta[0, 0]),
                     "cross_product_group": float(delta[0, 1] + delta[1, 0])}
    return dict(sorted(result.items()))


def run_case(item: dict, *, data: Path, out: Path, model: dict, stamp: str, arms: tuple[str, ...]) -> dict:
    spec = item["case"]
    name, start, end = (spec[k] for k in ("name", "start", "end"))
    core = read_core(data, labelled=True)
    times, y = core[TIME].to_numpy(), core[TARGET].to_numpy()
    fit, val = times <= start - GAP, (times >= start) & (times < end)
    if (int(fit.sum()), int(y[fit].sum())) != (spec["train_rows"], spec["train_positives"]):
        raise ValueError(f"Training rows changed for {name}")
    used = fit | val
    active = val[used]
    expected = core.select(ID, TARGET).filter(pl.Series(val))
    base = aligned_transactions(data, core).filter(pl.Series(used))
    if base.width != 391:
        raise ValueError("Expected 391 original fields for E014")
    fields = [*base.columns, *FEATURES]
    train, query, categories, _ = encode(base, active)
    w = base[PRODUCT].filter(pl.Series(active)).fill_null("").to_numpy() == "W"
    stream = core.select(ID, TIME, "card1", "addr1").filter(pl.Series(used)).hstack(
        base.select("D1", "D3", "TransactionAmt", "C13"),
    ).with_columns((pl.col(TIME) / DAY - pl.col("D1").cast(pl.Float64)).floor().cast(pl.Int32).alias(UID_KEYS[-1]))
    del base
    reference = Path(item["source"]) / name
    control_path, feature_path = reference / "e014-predictions.parquet", reference / item["feature_file"]
    if digest(control_path) != item["checkpoint"]["predictions_sha256"] or digest(feature_path) != item["feature_sha256"]:
        raise ValueError(f"The E014 control changed for {name}")
    control, anchor = pl.read_parquet(control_path), pl.read_parquet(feature_path)
    if not control.select(ID, TARGET).equals(expected) or not anchor[ID].equals(stream[ID]):
        raise ValueError(f"E014 IDs or labels changed for {name}")

    links = d3_links(stream)
    fine = chain_features(stream, links)
    if not fine[ID].equals(stream[ID]):
        raise ValueError("D3 statistics changed transaction order")
    directory = out / name
    directory.mkdir(exist_ok=True)
    columns = feature_labels("batch")
    snapshot = directory / "chain-features.parquet"
    frame = links.hstack(fine.select(columns))
    if snapshot.exists():
        if not pl.read_parquet(snapshot).equals(frame):
            raise ValueError(f"D3 feature checkpoint changed for {name}")
    else:
        save_parquet(snapshot, frame)

    coarse = anchor.select(columns)
    has_peer = fine[columns[0]].fill_null(0) > 0
    fallback = fine.select(columns).with_columns(
        pl.when(has_peer).then(pl.col(c)).otherwise(coarse[c]).alias(c) for c in columns
    )
    support = proxy_groups(stream.filter(pl.Series(~active)), stream.filter(pl.Series(active)), UID_KEYS)
    unseen = support["unseen_complete"] & (coarse[columns[0]].fill_null(0).to_numpy()[active] > 0)
    masks = {"all": np.ones(expected.height, dtype=bool), "product_w": w,
             "unseen_batch_peer": unseen, "unseen_batch_peer_w": unseen & w}
    scores, receipts = {"e014": control["prediction"].to_numpy()}, {}
    feature_blocks = {"e027": fine.select(columns), "e028": fallback}
    for a in arms:
        print(f"Fitting {name}/{a}", flush=True)
        block = feature_blocks[a].to_numpy()
        scores[a], receipts[a] = fit_candidate(
            directory, a, expected, np.column_stack((train, block[~active])), np.column_stack((query, block[active])),
            y[fit], fields, categories, model, None, stamp,
        )
    labels, days = y[val], (times[val] - start) // DAY
    weights = {a: {a: 1, "e014": -1} for a in arms}
    if len(arms) > 1:
        weights["fallback_minus_strict"] = {"e028": 1, "e027": -1}
    metrics = metric_rows(labels, scores, masks)
    segments = []
    for band in range(spec["windows"]):
        mask = days // (WINDOW // DAY) == band
        rows = metric_rows(labels, scores, {g: m & mask for g, m in masks.items()})
        segments.append({"band": band + 1, "metrics": rows, "deltas": differences(rows, weights)})
    report = {"case": spec, "metrics": metrics, "deltas": differences(metrics, weights), "segments": segments,
              "conditional_day_ci_95": day_intervals(labels, scores, days, w, spec["windows"] * WINDOW // DAY),
              "test_coverage": cover(masks, active, links, coarse, fine),
              "training_coverage": cover({"all": np.ones(int(fit.sum()), bool)}, ~active, links, coarse, fine)["all"],
              "pair_contributions": pair_contributions(labels, scores, w), "checkpoints": receipts,
              "features_sha256": digest(snapshot)}
    print(name, {a: round(row["all"]["roc_auc"], 7) for a, row in metrics.items()}, flush=True)
    return report


def run(data: Path, out: Path, workers: int) -> None:
    previous, files = frozen_setup(data)
    cases, models = references()
    if len(cases) != 3 or any(spec != previous["model"] for spec in models.values()):
        raise ValueError("Expected three archived E014 comparisons")
    short = read_json(SHORT)
    later = next(row for row in short["cases"] if row["case"]["name"] == "long84")
    confirm = {"case": {**later["case"], "windows": 3, "train_rows": later["train_rows"],
                         "train_positives": later["train_positives"]}, "source": short["run_directory"],
               "feature_file": "features-anchor-batch.parquet", "feature_sha256": later["feature_hash"],
               "checkpoint": later["checkpoints"]["e014"]}
    manifest = {"driver_sha256": digest(Path(__file__)), "protocol_sha256": digest(PROTOCOL),
                "data_files": files, "versions": previous["versions"], "model": previous["model"],
                "arms": list(ARMS), "cases": cases, "later_cutoff": confirm, "gap_seconds": GAP,
                "bootstrap": {"seed": SEED, "draws": REPLICATES},
                "references_sha256": {str(p): digest(p) for p in (SHORT, LONG)},
                "related_source_sha256": {p: digest(Path(p)) for p in (
                    "baseline.py", "d15_origin_experiment.py", "long_proxy_batch.py", "parallel_experiments.py",
                    "proxy_behavior_experiment.py", "proxy_group_features.py", "rolling_diagnostics.py",
                    "rolling_validation.py",
                )}}
    path = out / "manifest.json"
    save_json(path, manifest)
    work = partial(run_case, data=data, out=out, model=previous["model"], stamp=digest(path))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        screens = list(pool.map(partial(work, arms=ARMS), cases))
    save_json(out / "screen.json", {"results": screens})
    long = [r for r in screens if r["case"]["windows"] > 1]
    minimum_lift = {a: min(r["deltas"][a]["all"]["roc_auc"] for r in long) for a in ARMS}
    eligible = [a for a in ARMS if minimum_lift[a] > 0
                and all(r["conditional_day_ci_95"][a][k][1] >= 0 for k in ("w_auc", "w_ap") for r in long)]
    candidate = max(eligible, key=minimum_lift.__getitem__, default=None)
    confirmation = work(confirm, arms=(candidate,)) if candidate else None
    save_json(out / "report.json", {"status": "D3_CHAIN_COMPLETE", "manifest": manifest,
                                     "manifest_sha256": digest(path), "run_directory": out.as_posix(),
                                     "screen": screens, "candidate": candidate, "confirmation": confirmation})
    print(f"Saved {out / 'report.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.resume:
        out = args.resume
        if not out.is_dir() or not out.name.startswith("d3-chain-"):
            parser.error("--resume expects an existing d3-chain directory")
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        out = Path("artifacts/experiments") / f"d3-chain-{stamp}"
        out.mkdir(parents=True, exist_ok=False)
    print(f"D3 chain experiment: {out}", flush=True)
    run(args.data, out, args.workers)


if __name__ == "__main__":
    main()
