"""Compare short and full later-peer intervals using the frozen E040 setup."""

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
from e031_bottleneck_audit import verify_scores
from e040_peer_timing_experiment import NEXT_GAP, STUDY
from e040_residual_audit import groups
from long_proxy_batch import REPLICATES
from parallel_experiments import UID_KEYS, fit_candidate
from proxy_behavior_experiment import FEATURES, feature_labels
from rolling_diagnostics import SEED, pair_tables
from rolling_validation import DAY, GAP, WINDOW, frozen_setup, read_json, save_json, save_parquet

PARENT = Path("reports/e040_peer_timing_results.json")
PROTOCOL = Path("reports/E040_SHORT_PEER_PROTOCOL.md")
SECONDS = "next_peer_seconds"
SHORT = 3600
ARMS = {"e047": "peer_within_hour", "e048": "peer_delay_capped_hour", "e049": "peer_delay_capped_day"}


def next_seconds(stream: pl.DataFrame) -> pl.DataFrame:
    keys = [*UID_KEYS, TIME]
    chronology = stream.select(keys).drop_nulls(keys).unique().sort(keys).with_columns(
        (pl.col(TIME).shift(-1).over(*UID_KEYS) - pl.col(TIME)).alias(SECONDS),
    )
    return stream.select(ID, *keys).join(chronology, on=keys, validate="m:1", how="left",
                                         maintain_order="left").select(ID, SECONDS)


def shorten(timing: pl.DataFrame) -> pl.DataFrame:
    gap = pl.col(SECONDS)
    return timing.with_columns(
        (gap <= SHORT).cast(pl.Float32).alias(ARMS["e047"]),
        gap.clip(upper_bound=SHORT + 1).log1p().cast(pl.Float32).alias(ARMS["e048"]),
        gap.clip(upper_bound=DAY + 1).log1p().cast(pl.Float32).alias(ARMS["e049"]),
    )


def pair_changes(labels: np.ndarray, scores: dict, w: np.ndarray, cohorts: dict) -> dict:
    target, seen = (cohorts[c] for c in ("w_new_later_only", "w_seen"))
    labels_order = ["target", "w_seen", "w_other", "other_products"]
    kind = np.select([target, seen, w], [0, 1, 2], default=3)
    sizes, control = pair_tables(labels, scores["e040"], kind, 4)
    total = sizes.sum()
    result = {}
    for arm, p in scores.items():
        if arm == "e040":
            continue
        _, ordered = pair_tables(labels, p, kind, 4)
        contribution = (ordered - control) / total
        result[arm] = {"target_positive_vs": dict(zip(labels_order, contribution[0].tolist(), strict=True)),
                       "remaining_positive": float(contribution[1:].sum()),
                       "pair_delta_total": float(contribution.sum())}
    return {"bucket_order": labels_order, "pair_sizes": sizes.tolist(), "deltas_vs_e040": result}


def evaluate(item: dict, prior_result: dict, reference: dict, *, data: Path, parent: Path, original: Path,
             out: Path, model: dict, stamp: str) -> dict:
    ref, archive = item["ref"], item["row"]
    case = ref["case"]
    name, start, stop = (case[k] for k in ("name", "start", "end"))
    core = read_core(data, labelled=True)
    t, y = core[TIME].to_numpy(), core[TARGET].to_numpy()
    fit, val = t <= start - GAP, (t >= start) & (t < stop)
    if (int(fit.sum()), int(y[fit].sum())) != (case["train_rows"], case["train_positives"]):
        raise ValueError(f"Archived sample roles changed for {name}")
    used = fit | val
    active = val[used]
    expected = core.select(ID, TARGET).filter(pl.Series(val))
    base = aligned_transactions(data, core).filter(pl.Series(used))
    inherited = [*base.columns, *FEATURES]
    keep = [i for i, name in enumerate(inherited) if name not in ("card1", "card2")]
    columns = [inherited[i] for i in keep] + [FREQUENCY]
    X, V, _, _ = encode(base, active)
    stream = core.select(ID, TIME, "card1", "addr1").filter(pl.Series(used)).hstack(base.select("D1", "ProductCD"))
    stream = stream.with_columns((pl.col(TIME) / DAY - pl.col("D1").cast(pl.Float64)).floor()
                                 .cast(pl.Int32).alias(UID_KEYS[-1]))
    del base
    a = Path(ref["source"]) / name / ref["feature_file"]
    b = Path(item["e031_run"]) / name / "frequency-features.parquet"
    c = parent / name / "peer-features.parquet"
    if any(digest(p) != checksum for p, checksum in (
        (a, ref["feature_sha256"]), (b, archive["features_sha256"]), (c, prior_result["snapshot_sha256"]),
    )):
        raise ValueError("E040 or E043 archived features changed")
    coarse, freq, peer = (pl.read_parquet(path) for path in (a, b, c))
    if any(not block[ID].equals(stream[ID]) for block in (coarse, freq, peer)):
        raise ValueError("Archived feature row order changed")
    raw_timing = next_seconds(stream)
    timing = shorten(raw_timing)
    measured = timing.select(pl.col(SECONDS).log1p().cast(pl.Float32).alias(NEXT_GAP))[NEXT_GAP]
    if not timing[ID].equals(stream[ID]) or not measured.equals(peer[NEXT_GAP]):
        raise ValueError("Rebuilt exact seconds do not match archived E043 delays")
    del raw_timing
    folder = out / name
    folder.mkdir(exist_ok=True)
    snapshot = folder / "short-peer-features.parquet"
    if snapshot.exists():
        if not pl.read_parquet(snapshot).equals(timing):
            raise ValueError("Short-delay feature checkpoint differs")
    else:
        save_parquet(snapshot, timing)

    stats = coarse.select(feature_labels("batch")).to_numpy()
    card_count = freq[HISTORICAL].to_numpy()
    X = np.column_stack((np.column_stack((X, stats[~active]))[:, keep], card_count[~active]))
    V = np.column_stack((np.column_stack((V, stats[active]))[:, keep], card_count[active]))
    e043_receipt = prior_result["checkpoints"]["e043"]
    scores = {"e040": verify_scores(original / name / "e040-predictions.parquet", reference, expected),
              "e043": verify_scores(parent / name / "e043-predictions.parquet", e043_receipt, expected)}
    for arm, model_path, receipt, inputs, names in (
        ("e040", original / name / "e040.txt", reference, V, columns),
        ("e043", parent / name / "e043.txt", e043_receipt,
         np.column_stack((V, measured.to_numpy()[active])), [*columns, NEXT_GAP]),
    ):
        if digest(model_path) != receipt["model_sha256"]:
            raise ValueError(f"Archived {arm} changed")
        saved = lgb.Booster(model_file=str(model_path))
        if saved.feature_name() != names or not np.array_equal(saved.predict(inputs, num_threads=model["n_jobs"]), scores[arm]):
            raise ValueError(f"Could not exactly replay {name}/{arm}")
    del inputs
    cats = [i for i, f in enumerate(columns) if f in CATEGORIES]
    checkpoints = {}
    for arm, f in ARMS.items():
        extra = timing[f].to_numpy()
        print(f"Fitting {name}/{arm}", flush=True)
        scores[arm], checkpoints[arm] = fit_candidate(
            folder, arm, expected, np.column_stack((X, extra[~active])), np.column_stack((V, extra[active])),
            y[fit], [*columns, f], cats, model, None, stamp,
        )
    tr, va = (stream.filter(pl.Series(index)) for index in (~active, active))
    cohorts, near, w = groups(tr, va)
    labels, relative_day = y[val], (t[val] - start) // DAY
    metrics = metric_rows(labels, scores, {"all": np.ones(len(labels), bool), "w": w,
                                          **cohorts, "w_new_later_within_hour": near})
    intervals = day_intervals(labels, {"e014": scores["e040"], **{a: scores[a] for a in ARMS}},
                              relative_day, w, case["windows"] * WINDOW // DAY)
    cap = int(np.ceil(w.sum() * .01))
    ids = expected[ID].to_numpy()[w]
    head = {a: int(labels[w][np.lexsort((ids, -p[w]))[:cap]].sum()) for a, p in scores.items()}
    comparison = {"case": case, "metrics": metrics, "checkpoints": checkpoints, "snapshot_sha256": digest(snapshot),
                  "conditional_ci_vs_e040": intervals, "pair_changes": pair_changes(labels, scores, w, cohorts),
                  "top_one_percent_w": {"rows": cap, "tps": head}}
    if name == "w3":
        comparison["conditional_ci_vs_e043"] = day_intervals(
            labels, {"e014": scores["e043"], **{a: scores[a] for a in ARMS}}, relative_day, w, 28,
        )
    print(name, {a: round(m["all"]["roc_auc"], 6) for a, m in metrics.items()}, flush=True)
    return comparison


def run(data: Path, out: Path, workers: int) -> None:
    prior, files = frozen_setup(data)
    history = read_json(PARENT)
    parent = Path(history["run_directory"])
    config = read_json(parent / "manifest.json")
    original = Path(read_json(STUDY)["run_directory"])
    model = config["model"]
    if (digest(parent / "report.json") != digest(PARENT) or digest(parent / "manifest.json") != history["manifest_sha256"]
            or digest(STUDY) != config["references"][STUDY.as_posix()] or config["data_files"] != files
            or model != {**prior["model"], "cat_smooth": 40}):
        raise ValueError("Parent experiment provenance changed")
    manifest = {"driver_sha256": digest(Path(__file__)), "protocol_sha256": digest(PROTOCOL),
                "parent_sha256": digest(PARENT), "data_files": files, "versions": prior["versions"], "model": model,
                "baseline_study_sha256": digest(STUDY), "arms": ARMS, "limits_seconds": [SHORT, DAY],
                "gap_seconds": GAP, "bootstrap": {"seed": SEED, "draws": REPLICATES},
                "sources": {p: digest(Path(p)) for p in (
                    "baseline.py", "card1_frequency_experiment.py", "d15_origin_experiment.py",
                    "e031_bottleneck_audit.py", "e040_peer_timing_experiment.py", "e040_residual_audit.py",
                    "parallel_experiments.py", "proxy_behavior_experiment.py", "rolling_diagnostics.py",
                    "rolling_validation.py", "long_proxy_batch.py")}}
    path = out / "manifest.json"
    save_json(path, manifest)
    work = partial(evaluate, data=data, parent=parent, original=original, out=out, model=model, stamp=digest(path))
    args = [config["cases"], [*history["screen"], history["w3"]], config["e040_controls"]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        first = list(pool.map(work, *(x[:-1] for x in args)))
    save_json(out / "screen.json", {"results": first})
    latest = work(*(x[-1] for x in args))
    save_json(out / "report.json", {"status": "E040_SHORT_PEER_COMPLETE", "run_directory": out.as_posix(),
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
        if not out.is_dir() or not out.name.startswith("e040-short-peer-"):
            parser.error("--resume expects an existing e040-short-peer directory")
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        out = Path("artifacts/experiments") / f"e040-short-peer-{stamp}"
        out.mkdir(parents=True, exist_ok=False)
    print(f"E040 short-peer run: {out}", flush=True)
    run(args.data, out, args.workers)


if __name__ == "__main__":
    main()
