"""Check category smoothing alone and isolate the E029 scoring rule on finalists."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from baseline import ID, TARGET, TIME, aligned_transactions, digest, encode, proxy_groups, read_core
from card1_frequency_experiment import FREQUENCY, HISTORICAL
from d15_origin_experiment import day_intervals, metric_rows
from e031_adaptive_experiment import evaluate
from e031_bottleneck_audit import verify_scores
from kaggle_e029_submission import unsupported_w
from parallel_experiments import UID_KEYS
from proxy_behavior_experiment import FEATURES, feature_labels
from rolling_validation import DAY, GAP, frozen_setup, read_json, save_json, save_parquet


def replay(item: dict, case_result: dict, *, data: Path, parent: Path, out: Path, finalists: dict) -> dict:
    ref, archived = item["ref"], item["row"]
    case = ref["case"]
    name, start, end = (case[k] for k in ("name", "start", "end"))
    core = read_core(data, labelled=True)
    time = core[TIME].to_numpy()
    tr, val = time <= start - GAP, (time >= start) & (time < end)
    used = tr | val
    active = val[used]
    expected = core.select(ID, TARGET).filter(pl.Series(val))
    base = aligned_transactions(data, core).filter(pl.Series(used))
    names = [*base.columns, *FEATURES, FREQUENCY]
    stream = core.select(ID, TIME, "card1", "addr1").filter(pl.Series(used)).hstack(base.select("D1", "D3", "ProductCD"))
    stream = stream.with_columns((pl.col(TIME) / DAY - pl.col("D1").cast(pl.Float64))
                                 .floor().cast(pl.Int32).alias(UID_KEYS[-1]))
    train, query, _, _ = encode(base, active)
    del base, train
    coarse_path = Path(ref["source"]) / name / ref["feature_file"]
    freq_path = Path(item["e031_run"]) / name / "frequency-features.parquet"
    if digest(coarse_path) != ref["feature_sha256"] or digest(freq_path) != archived["features_sha256"]:
        raise ValueError("Archived feature input changed")
    coarse, freq = pl.read_parquet(coarse_path), pl.read_parquet(freq_path)
    if not coarse[ID].equals(stream[ID]) or not freq[ID].equals(stream[ID]):
        raise ValueError("Feature order changed")
    mask = unsupported_w(stream, active, coarse)
    train_stream, val_stream = (stream.filter(pl.Series(m)) for m in (~active, active))
    w = val_stream["ProductCD"].fill_null("").to_numpy() == "W"
    unseen = proxy_groups(train_stream, val_stream, UID_KEYS)["unseen_complete"]
    agg = coarse.select(feature_labels("batch")).to_numpy()[active]
    new_with_peer = w & unseen & (agg[:, 0] > 0)
    full = np.column_stack((query, agg, freq[HISTORICAL].to_numpy()[active]))
    del query
    y = expected[TARGET].to_numpy()
    scores, intervals = {}, {}
    trace = expected.with_columns(pl.Series("selected", mask))
    for a, setting in finalists.items():
        if setting["frequency"] or setting["rare"]:
            raise ValueError("This replay expects the two drop-only finalist representations")
        keep = [i for i, f in enumerate(names) if f not in {"card1", *setting["drop"]}]
        columns = [names[i] for i in keep]
        file = parent / name / f"{a}.txt"
        checkpoint = case_result["checkpoints"][a]
        if digest(file) != checkpoint["model_sha256"]:
            raise ValueError(f"The saved model changed: {file}")
        booster = lgb.Booster(model_file=str(file))
        baseline = verify_scores(parent / name / f"{a}-predictions.parquet", checkpoint, expected)
        values = full[:, keep]
        if booster.feature_name() != columns or not np.array_equal(booster.predict(values, num_threads=8), baseline):
            raise ValueError(f"Archived score did not replay: {name}/{a}")
        selected = values[mask].copy()
        selected[:, columns.index(FEATURES[0])] = 0
        selected[:, [columns.index(f) for f in FEATURES[1:]]] = np.nan
        adjusted = baseline.copy()
        adjusted[mask] = booster.predict(selected, num_threads=8)
        scores[a], scores[a + "_mask"] = baseline, adjusted
        trace = trace.with_columns(pl.Series(a + "_mask", adjusted))
        if name == "w3":
            intervals[a] = day_intervals(y, {"e014": baseline, "mask": adjusted},
                                         (time[val] - start) // DAY, w, 28)["mask"]
    folder = out / name
    folder.mkdir(exist_ok=True)
    trace_path = folder / "masked-finalists.parquet"
    if trace_path.exists():
        if not trace.equals(pl.read_parquet(trace_path)):
            raise ValueError("The replay checkpoint changed")
    else:
        save_parquet(trace_path, trace)
    cap = int(np.ceil(w.sum() * .01))
    ids_w = expected[ID].to_numpy()[w]
    head = {a: int(y[w][np.lexsort((ids_w, -p[w]))[:cap]].sum()) for a, p in scores.items()}
    metrics = metric_rows(y, scores, {"all": np.ones(len(y), bool), "w": w, "w_new_with_peer": new_with_peer})
    print("E029 replay", name, {a: round(metrics[a + "_mask"]["all"]["roc_auc"] - metrics[a]["all"]["roc_auc"], 6)
                                   for a in finalists}, flush=True)
    return {"case": case, "metrics": metrics, "mask_rows": int(mask.sum()), "ci": intervals,
            "top_one_percent_w": {"rows": cap, "positives": head}, "prediction_sha256": digest(trace_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    args = parser.parse_args()
    parent = args.run
    out = parent / "head-review"
    out.mkdir(exist_ok=True)
    prior, _ = frozen_setup(args.data)
    report, original = read_json(parent / "report.json"), read_json(parent / "manifest.json")
    selection = read_json(parent / "selection.json")
    if (report["status"] != "E031_ADAPTIVE_COMPLETE" or digest(parent / "manifest.json") != report["manifest_sha256"]
            or digest(parent / "selection.json") != report["selection_sha256"]):
        raise ValueError("The completed adaptive experiment changed")
    checks = {"parent_report_sha256": digest(parent / "report.json"), "driver_sha256": digest(Path(__file__)),
              "scoring_rule_sha256": digest(Path("kaggle_e029_submission.py")),
              "w3_smoothing": original["first_plans"]["e039"], "review_masks": selection["finalists"]}
    path = out / "manifest.json"
    save_json(path, checks)
    details = [*original["cases"], original["w3_case"]]
    training_results = [*report["stage2"], report["w3_review"]]
    for first, second in zip(report["stage1"], training_results, strict=False):
        second["checkpoints"] = first["checkpoints"] | second["checkpoints"]
    work = partial(replay, data=args.data, parent=parent, out=out, finalists=selection["finalists"])
    print(f"W3 head review: {out}", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        on_w3 = pool.submit(evaluate, original["w3_case"], data=args.data, out=out, plans={"e039": checks["w3_smoothing"]},
                            params=prior["model"], stamp=digest(path), late=True)
        replays = list(pool.map(work, details, training_results))
        smoothing = on_w3.result()
    save_json(out / "report.json", {"status": "E040_HEAD_REVIEW_COMPLETE", "manifest_sha256": digest(path),
                                     "directory": out.as_posix(), "replays": replays, "w3_smoothing": smoothing})
    print(f"Saved {out / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
