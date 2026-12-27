"""Test later-peer timing and D3 chain support on the frozen E040 inputs."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from baseline import CATEGORIES, ID, TARGET, TIME, aligned_transactions, digest, encode, read_core
from card1_frequency_experiment import FREQUENCY, HISTORICAL
from d15_origin_experiment import day_intervals, metric_rows
from d3_chain_experiment import CHAIN, d3_links
from e031_bottleneck_audit import verify_scores
from e040_residual_audit import groups
from long_proxy_batch import REPLICATES
from parallel_experiments import UID_KEYS, fit_candidate
from proxy_behavior_experiment import FEATURES, METRICS, feature_labels
from rolling_diagnostics import SEED
from rolling_validation import DAY, GAP, WINDOW, frozen_setup, read_json, save_json, save_parquet

PROTOCOL = Path("reports/E040_PEER_TIMING_PROTOCOL.md")
STUDY = Path("reports/e031_adaptive_results.json")
SCORED = Path("reports/kaggle_e036_e039_e040_scores.json")
NEXT_GAP = "next_peer_log_seconds"
HAS_CHAIN = "d3_chain_peer_available"
ARMS = {"e043": (NEXT_GAP,), "e044": (HAS_CHAIN,), "e045": (NEXT_GAP, HAS_CHAIN)}


def peer_features(stream: pl.DataFrame) -> pl.DataFrame:
    key_time = [*UID_KEYS, TIME]
    times = stream.select(key_time).drop_nulls(key_time).unique().sort(key_time)
    times = times.with_columns(((pl.col(TIME).shift(-1).over(*UID_KEYS) - pl.col(TIME)).log1p())
                               .cast(pl.Float32).alias(NEXT_GAP))
    timing = stream.select(ID, *key_time).join(times, on=key_time, how="left", validate="m:1",
                                               maintain_order="left").select(ID, NEXT_GAP)
    links = d3_links(stream)
    if not timing[ID].equals(stream[ID]) or not links[ID].equals(stream[ID]):
        raise ValueError("Peer features changed transaction order")
    chain = links.select(CHAIN).hstack(stream.select(TIME)).select(
        pl.when(pl.col(CHAIN).is_not_null()).then(pl.col(TIME).n_unique().over(CHAIN) > 1)
        .cast(pl.Float32).alias(HAS_CHAIN),
    )
    return timing.hstack(chain)


def delta_rows(metrics: dict) -> dict:
    coefficients = {**{a: {a: 1, "e040": -1} for a in ARMS},
                    "interaction": {"e045": 1, "e043": -1, "e044": -1, "e040": 1}}
    return {a: {group: {key: sum(weight * metrics[z][group][key] for z, weight in weights.items())
                        for key in METRICS if key in base}
                for group, base in metrics["e040"].items()} for a, weights in coefficients.items()}


def evaluate(item: dict, receipt: dict, *, data: Path, out: Path, old: Path, model: dict, stamp: str) -> dict:
    ref, archive = item["ref"], item["row"]
    case = ref["case"]
    name, start, stop = (case[k] for k in ("name", "start", "end"))
    raw = read_core(data, labelled=True)
    t, y = raw[TIME].to_numpy(), raw[TARGET].to_numpy()
    fit, val = t <= start - GAP, (t >= start) & (t < stop)
    if (int(fit.sum()), int(y[fit].sum())) != (case["train_rows"], case["train_positives"]):
        raise ValueError(f"Archived group membership changed for {name}")
    used, active = fit | val, val[fit | val]
    query = raw.select(ID, TARGET).filter(pl.Series(val))
    base = aligned_transactions(data, raw).filter(pl.Series(used))
    fields = [*base.columns, *FEATURES]
    keep = [i for i, f in enumerate(fields) if f not in ("card1", "card2")]
    fields = [fields[i] for i in keep] + [FREQUENCY]
    if len(fields) != 395:
        raise ValueError("Unexpected E040 feature width")
    stream = raw.select(ID, TIME, "card1", "addr1").filter(pl.Series(used)).hstack(base.select("D1", "D3", "ProductCD"))
    stream = stream.with_columns((pl.col(TIME) / DAY - pl.col("D1").cast(pl.Float64))
                                 .floor().cast(pl.Int32).alias(UID_KEYS[-1]))
    X, V, _, _ = encode(base, active)
    del base
    a = Path(ref["source"]) / name / ref["feature_file"]
    b = Path(item["e031_run"]) / name / "frequency-features.parquet"
    if digest(a) != ref["feature_sha256"] or digest(b) != archive["features_sha256"]:
        raise ValueError("Archived anchors or training frequency changed")
    coarse, freq = pl.read_parquet(a), pl.read_parquet(b)
    if not coarse[ID].equals(stream[ID]) or not freq[ID].equals(stream[ID]):
        raise ValueError("Archived matrices do not match transaction roles")
    shared = coarse.select(feature_labels("batch")).to_numpy()
    count = freq[HISTORICAL].to_numpy()
    X = np.column_stack((np.column_stack((X, shared[~active]))[:, keep], count[~active]))
    V = np.column_stack((np.column_stack((V, shared[active]))[:, keep], count[active]))
    control = verify_scores(old / name / "e040-predictions.parquet", receipt, query)
    model_path = old / name / "e040.txt"
    if digest(model_path) != receipt["model_sha256"]:
        raise ValueError("Archived E040 model changed")
    booster = lgb.Booster(model_file=str(model_path))
    if booster.feature_name() != fields or not np.array_equal(booster.predict(V, num_threads=model["n_jobs"]), control):
        raise ValueError(f"E040 failed its exact replay for {name}")

    more = peer_features(stream)
    directory = out / name
    directory.mkdir(exist_ok=True)
    snapshot = directory / "peer-features.parquet"
    if snapshot.exists():
        if not pl.read_parquet(snapshot).equals(more):
            raise ValueError("Peer feature checkpoint changed")
    else:
        save_parquet(snapshot, more)
    scores, receipts = {"e040": control}, {}
    cats = [i for i, f in enumerate(fields) if f in CATEGORIES]
    for arm, names in ARMS.items():
        x = more.select(names).to_numpy()
        print(f"Fitting {name}/{arm}", flush=True)
        scores[arm], receipts[arm] = fit_candidate(
            directory, arm, query, np.column_stack((X, x[~active])), np.column_stack((V, x[active])),
            y[fit], [*fields, *names], cats, model, None, stamp,
        )
    labels, days = y[val], (t[val] - start) // DAY
    before, after = (stream.filter(pl.Series(mask)) for mask in (~active, active))
    cohort, near, w = groups(before, after)
    masks = {"all": np.ones(len(labels), bool), "w": w, **cohort, "w_new_later_within_hour": near}
    metrics = metric_rows(labels, scores, masks)
    period_rows = []
    for period in range(case["windows"]):
        period_mask = days // (WINDOW // DAY) == period
        measured = metric_rows(labels, scores, {"all": period_mask, "w": period_mask & w})
        period_rows.append({"band": period + 1, "metrics": measured, "deltas": delta_rows(measured)})
    cap = int(np.ceil(w.sum() * .01))
    ids = query[ID].to_numpy()[w]
    head = {a: int(labels[w][np.lexsort((ids, -p[w]))[:cap]].sum()) for a, p in scores.items()}
    features = {f: np.asarray(more[f].to_numpy(), dtype=np.float64)[active] for f in (NEXT_GAP, HAS_CHAIN)}
    support = {g: {"next_available": int((m & np.isfinite(features[NEXT_GAP])).sum()),
                   "chain_flag_observed": int((m & np.isfinite(features[HAS_CHAIN])).sum()),
                   "has_chain_peer": int((m & (features[HAS_CHAIN] == 1)).sum())} for g, m in masks.items()}
    ci = day_intervals(labels, {"e014": control, **{a: scores[a] for a in ARMS}}, days, w, case["windows"] * WINDOW // DAY)
    print(name, {a: round(m["all"]["roc_auc"], 6) for a, m in metrics.items()}, flush=True)
    return {"case": case, "metrics": metrics, "deltas": delta_rows(metrics), "support": support,
            "conditional_day_ci_95": ci, "periods": period_rows, "top_one_percent_w": {"rows": cap, "positives": head},
            "snapshot_sha256": digest(snapshot), "checkpoints": receipts}


def run(data: Path, out: Path, workers: int) -> None:
    prior, files = frozen_setup(data)
    study, scored = read_json(STUDY), read_json(SCORED)
    old, official_dir = Path(study["run_directory"]), Path(scored["run_directory"])
    control_plan = {"drop": ["card2"], "frequency": [], "recency": False, "cat_smooth": 40, "rare": []}
    source = read_json(old / "manifest.json")
    official = read_json(official_dir / "manifest.json")
    if (digest(old / "report.json") != digest(STUDY) or digest(old / "manifest.json") != study["manifest_sha256"]
            or digest(official_dir / "manifest.json") != scored["manifest_sha256"]
            or study["followup_plans"]["e040"] != control_plan or official["arms"]["e040"] != control_plan
            or scored["submissions"]["e040"]["ref"] != 59168114
            or any(s[k] != prior[k] for s in (source, official) for k in ("data_files", "model", "versions"))):
        raise ValueError("Archived E040 local/official specifications changed")
    cases = [*source["cases"], source["w3_case"]]
    controls = [r["checkpoints"]["e040"] for r in [*study["stage2"], study["w3_review"]]]
    model = {**prior["model"], "cat_smooth": 40}
    manifest = {"driver_sha256": digest(Path(__file__)), "protocol_sha256": digest(PROTOCOL),
                "references": {p.as_posix(): digest(p) for p in (STUDY, SCORED)},
                "related_source_sha256": {n: digest(Path(n)) for n in (
                    "baseline.py", "card1_frequency_experiment.py", "d15_origin_experiment.py", "d3_chain_experiment.py",
                    "e040_residual_audit.py", "e031_bottleneck_audit.py", "long_proxy_batch.py",
                    "parallel_experiments.py", "proxy_behavior_experiment.py", "rolling_diagnostics.py",
                    "rolling_validation.py",)},
                "data_files": files, "versions": prior["versions"], "model": model,
                "arms": {a: list(f) for a, f in ARMS.items()}, "cases": cases, "e040_controls": controls,
                "gap_seconds": GAP, "bootstrap": {"seed": SEED, "draws": REPLICATES}}
    path = out / "manifest.json"
    save_json(path, manifest)
    work = partial(evaluate, data=data, out=out, old=old, model=model, stamp=digest(path))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        first = list(pool.map(work, cases[:-1], controls[:-1]))
    save_json(out / "screen.json", {"results": first})
    latest = work(cases[-1], controls[-1])
    save_json(out / "report.json", {"status": "E040_PEER_TIMING_COMPLETE", "run_directory": out.as_posix(),
                                     "manifest_sha256": digest(path), "screen": first, "w3": latest})
    print(f"Saved {out / 'report.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.resume:
        out = args.resume
        if not out.is_dir() or not out.name.startswith("e040-peer-timing-"):
            parser.error("--resume expects an existing e040-peer-timing directory")
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        out = Path("artifacts/experiments") / f"e040-peer-timing-{stamp}"
        out.mkdir(parents=True, exist_ok=False)
    print(f"E040 peer timing study: {out}", flush=True)
    run(args.data, out, args.workers)


if __name__ == "__main__":
    main()
