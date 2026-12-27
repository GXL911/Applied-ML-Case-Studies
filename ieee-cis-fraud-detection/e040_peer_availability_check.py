"""Compare measured next-peer delay with a presence-only feature at two cutoffs."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from baseline import CATEGORIES, ID, TARGET, TIME, aligned_transactions, digest, encode, read_core
from card1_frequency_experiment import FREQUENCY, HISTORICAL
from d15_origin_experiment import day_intervals, metric_rows
from e031_bottleneck_audit import verify_scores
from e040_peer_timing_experiment import NEXT_GAP, STUDY
from e040_residual_audit import groups
from parallel_experiments import UID_KEYS, fit_candidate
from proxy_behavior_experiment import FEATURES, feature_labels
from rolling_validation import DAY, GAP, WINDOW, frozen_setup, read_json, save_json

FEATURE = "next_peer_available"


def compare(item: dict, result: dict, *, data: Path, parent: Path, out: Path, old: Path,
            model: dict, stamp: str, reference: dict) -> dict:
    ref, archive = item["ref"], item["row"]
    case = ref["case"]
    name, start, end = (case[k] for k in ("name", "start", "end"))
    core = read_core(data, labelled=True)
    t, y = core[TIME].to_numpy(), core[TARGET].to_numpy()
    train, val = t <= start - GAP, (t >= start) & (t < end)
    if (int(train.sum()), int(y[train].sum())) != (case["train_rows"], case["train_positives"]):
        raise ValueError("Archived training roles changed")
    used, active = train | val, val[train | val]
    expected = core.select(ID, TARGET).filter(pl.Series(val))
    base = aligned_transactions(data, core).filter(pl.Series(used))
    original = [*base.columns, *FEATURES]
    keep = [i for i, f in enumerate(original) if f not in ("card1", "card2")]
    fields = [original[i] for i in keep] + [FREQUENCY]
    stream = core.select(ID, TIME, "card1", "addr1").filter(pl.Series(used)).hstack(base.select("D1", "ProductCD"))
    stream = stream.with_columns((pl.col(TIME) / DAY - pl.col("D1").cast(pl.Float64))
                                 .floor().cast(pl.Int32).alias(UID_KEYS[-1]))
    X, V, _, _ = encode(base, active)
    del base
    paths = [Path(ref["source"]) / name / ref["feature_file"],
             Path(item["e031_run"]) / name / "frequency-features.parquet", parent / name / "peer-features.parquet"]
    hashes = [ref["feature_sha256"], archive["features_sha256"], result["snapshot_sha256"]]
    if any(digest(p) != sha for p, sha in zip(paths, hashes, strict=True)):
        raise ValueError("Frozen inputs changed")
    coarse, freq, peer = (pl.read_parquet(p) for p in paths)
    if any(not block[ID].equals(stream[ID]) for block in (coarse, freq, peer)):
        raise ValueError("Stored feature transaction order changed")
    stats = coarse.select(feature_labels("batch")).to_numpy()
    counts = freq[HISTORICAL].to_numpy()
    X = np.column_stack((np.column_stack((X, stats[~active]))[:, keep], counts[~active]))
    V = np.column_stack((np.column_stack((V, stats[active]))[:, keep], counts[active]))
    e040 = verify_scores(old / name / "e040-predictions.parquet", reference, expected)
    e043 = verify_scores(parent / name / "e043-predictions.parquet", result["checkpoints"]["e043"], expected)
    booster_path = old / name / "e040.txt"
    if digest(booster_path) != reference["model_sha256"]:
        raise ValueError("E040 model changed")
    booster = lgb.Booster(model_file=str(booster_path))
    if booster.feature_name() != fields or not np.array_equal(booster.predict(V, num_threads=model["n_jobs"]), e040):
        raise ValueError("Named feature matrix does not replay E040")
    feature = peer[NEXT_GAP].is_not_null().cast(pl.Float32).to_numpy()
    folder = out / name
    folder.mkdir(exist_ok=True)
    cats = [i for i, f in enumerate(fields) if f in CATEGORIES]
    p, fitted = fit_candidate(folder, "e046", expected, np.column_stack((X, feature[~active])),
                             np.column_stack((V, feature[active])), y[train], [*fields, FEATURE], cats, model, None, stamp)
    tr, va = (stream.filter(pl.Series(mask)) for mask in (~active, active))
    cohorts, _, w = groups(tr, va)
    masks = {"all": np.ones(len(p), bool), "w": w, **cohorts}
    labels = y[val]
    scores = {"e040": e040, "e043": e043, "e046": p}
    metrics = metric_rows(labels, scores, masks)
    ci = day_intervals(labels, {"e014": p, "e043": e043}, (t[val] - start) // DAY, w,
                       case["windows"] * WINDOW // DAY)["e043"]
    print(name, {a: round(m["all"]["roc_auc"], 6) for a, m in metrics.items()}, flush=True)
    return {"case": case, "metrics": metrics, "conditional_day_ci_95_delay_minus_presence": ci,
            "presence_coverage": int(feature[active].sum()), "checkpoint": fitted}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/raw/original"))
    args = p.parse_args()
    parent = args.run
    out = parent / "availability-check"
    out.mkdir(exist_ok=True)
    state, report = read_json(parent / "manifest.json"), read_json(parent / "report.json")
    prior, files = frozen_setup(args.data)
    if (report["status"] != "E040_PEER_TIMING_COMPLETE" or digest(parent / "manifest.json") != report["manifest_sha256"]
            or state["data_files"] != files or state["model"] != {**prior["model"], "cat_smooth": 40}
            or state["references"][STUDY.as_posix()] != digest(STUDY)):
        raise ValueError("Pinned peer timing study changed")
    earlier = read_json(STUDY)
    old = Path(earlier["run_directory"])
    inputs = [(c, r, r0) for c, r, r0 in zip(state["cases"], [*report["screen"], report["w3"]],
                                             state["e040_controls"], strict=True)
              if c["ref"]["case"]["name"] in ("long84", "w3")]
    path = out / "manifest.json"
    save_json(path, {"driver_sha256": digest(Path(__file__)), "parent_report_sha256": digest(parent / "report.json"),
                     "cases": [x[0]["ref"]["case"]["name"] for x in inputs], "feature": FEATURE,
                     "definition": f"{NEXT_GAP} not null"})
    work = partial(compare, data=args.data, parent=parent, out=out, model=state["model"], old=old, stamp=digest(path))
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(work, c, r, reference=r0) for c, r, r0 in inputs]
        results = [job.result() for job in jobs]
    save_json(out / "report.json", {"status": "E040_AVAILABILITY_CHECK_COMPLETE", "directory": out.as_posix(),
                                     "manifest_sha256": digest(path), "results": results})
    print(f"Saved {out / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
