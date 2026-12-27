"""Keep full-batch scoring fixed and vary only the source of training features."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from baseline import (
    ID,
    TARGET,
    TIME,
    aligned_transactions,
    digest,
    encode,
    group_metrics,
    read_core,
)
from long_proxy_batch import PRODUCT, REPLICATES, bounds, saved_scores
from parallel_experiments import UID_KEYS, fit_candidate
from proxy_behavior_experiment import (
    FEATURES,
    METRICS,
    entity_statistics,
    feature_labels,
)
from rolling_validation import (
    DAY,
    GAP,
    WINDOW,
    frozen_setup,
    read_json,
    save_json,
    save_parquet,
)

PROTOCOL = Path("reports/PROXY_TRAIN_CONTEXT_PROTOCOL.md")
REFERENCE = Path("reports/proxy_long_batch_results.json")
REPLAY = Path("reports/proxy_long_batch_replay.json")
KEYS = {"e014": UID_KEYS, "e017": (*UID_KEYS, PRODUCT)}
PREFIX = 3 * WINDOW
PRIMARY = (("e017-full", "e017-prefix84"), ("e014-full", "e017-prefix84"))
COMPARISONS = (*PRIMARY,
               ("e014-full", "e014-prefix84"), ("e014-full", "e014-train"),
               ("e017-full", "e017-train"), ("e001", "e017-prefix84"))


def training_contexts(time: np.ndarray, train: np.ndarray, valid: np.ndarray, start: int) -> dict:
    return {"train": train, "prefix84": train | (valid & (time < start + PREFIX))}


def evaluate_scored_rows(scores: dict, y: np.ndarray, w: np.ndarray, rows: np.ndarray) -> dict:
    scopes = {"all": rows, "product_w": rows & w}
    metrics = {arm: {g: group_metrics(y[mask], p[mask]) for g, mask in scopes.items()}
               for arm, p in scores.items()}
    differences = {f"{b}_minus_{a}": {g: {m: metrics[b][g][m] - metrics[a][g][m] for m in METRICS}
                                      for g in scopes} for a, b in COMPARISONS}
    return {"metrics": metrics, "contrasts": differences}


def record_parquet(path: Path, frame: pl.DataFrame) -> str:
    if path.exists():
        if not pl.read_parquet(path).equals(frame):
            raise ValueError(f"Resume snapshot differs: {path}")
    else:
        save_parquet(path, frame)
    return digest(path)


def rescore_existing(
    source: Path, short: dict, arm: str, features: np.ndarray, names: list[str],
    query: pl.DataFrame, out: Path, manifest_sha: str, threads: int,
) -> tuple[np.ndarray, dict]:
    path = source / short["case"]["name"] / f"{arm}.txt"
    source_checkpoint = short["checkpoints"][arm]
    if digest(path) != source_checkpoint["model_sha256"]:
        raise ValueError(f"Original prefix model changed for {arm}")
    booster = lgb.Booster(model_file=str(path))
    if booster.feature_name() != names:
        raise ValueError(f"Original prefix feature names changed for {arm}")
    p = booster.predict(features, num_threads=threads)
    file = out / f"{arm}-prefix84-predictions.parquet"
    fingerprint = record_parquet(file, query.with_columns(pl.Series("prediction", p)))
    receipt = {"manifest_sha256": manifest_sha, "predictions_sha256": fingerprint,
               "source_model": path.as_posix(), "model_sha256": source_checkpoint["model_sha256"]}
    save_json(out / f"{arm}-prefix84.json", receipt)
    return p, receipt


def compare_case(
    run: dict, *, data: Path, source: Path, short: dict, old_replay: dict, out: Path,
    config_hash: str, model: dict,
) -> dict:
    case = run["case"]
    name, start, stop = (case[k] for k in ("name", "start", "end"))
    actual = read_core(data, labelled=True)
    t, y = actual[TIME].to_numpy(), actual[TARGET].to_numpy()
    fit, valid = t <= start - GAP, (t >= start) & (t < stop)
    if int(fit.sum()) != case["train_rows"] or int(y[fit].sum()) != case["train_positives"]:
        raise ValueError("Training mask changed from the long-batch control")
    used, active = fit | valid, valid[fit | valid]
    expected = actual.select(ID, TARGET).filter(pl.Series(valid))
    fit_ids = actual[ID].filter(pl.Series(fit))
    base = aligned_transactions(data, actual).filter(pl.Series(used))
    X, V, cats, _ = encode(base, active)
    if base.width != 391:
        raise ValueError("Original E001 transaction fields differ")
    names = [*base.columns, *FEATURES]
    stream = actual.select(ID, TIME, "card1", "addr1").filter(pl.Series(used)).hstack(
        base.select("D1", "TransactionAmt", "C13", PRODUCT),
    ).with_columns((pl.col(TIME) / DAY - pl.col("D1").cast(pl.Float64))
                   .floor().cast(pl.Int32).alias(UID_KEYS[-1]))
    stream_masks = {k: v[used] for k, v in training_contexts(t, fit, valid, start).items()}
    directory = out / name
    directory.mkdir(exist_ok=True)
    baseline = saved_scores(source, run, "e001")
    if not baseline.select(ID, TARGET).equals(expected):
        raise ValueError("Original E001 score rows differ")
    scores = {"e001": baseline["prediction"].to_numpy()}
    receipts, support = {}, {}
    fields = feature_labels("batch")
    w = base[PRODUCT].filter(pl.Series(active)).fill_null("").to_numpy() == "W"
    first = t[valid] < start + PREFIX
    for arm, keys in KEYS.items():
        whole_path = source / name / f"features-{arm}.parquet"
        if digest(whole_path) != run["feature_hashes"][arm]:
            raise ValueError(f"Full scoring feature snapshot changed for {arm}")
        whole = pl.read_parquet(whole_path)
        if not whole[ID].equals(stream[ID]):
            raise ValueError("Full features differ from the frozen transaction spine")
        stored = saved_scores(source, run, arm)
        if not stored.select(ID, TARGET).equals(expected):
            raise ValueError("Full prediction rows differ")
        scores[f"{arm}-full"] = stored["prediction"].to_numpy()
        query_matrix = np.column_stack((V, whole.select(fields).filter(pl.Series(active)).to_numpy()))
        full_count = whole[fields[0]].filter(pl.Series(~active)).to_numpy()
        for mode, context in stream_masks.items():
            key = f"{arm}-{mode}"
            if mode == "prefix84" and name == "w0_112":
                file = source / short["case"]["name"] / f"features-{arm}.parquet"
                if digest(file) != short["feature_hashes"][arm]:
                    raise ValueError(f"Original prefix feature snapshot changed for {arm}")
                batch = pl.read_parquet(file)
                if not batch[ID].equals(stream[ID].filter(pl.Series(context))):
                    raise ValueError("Original prefix feature scope differs")
                scores[key], receipts[key] = rescore_existing(
                    source, short, arm, query_matrix, names, expected, directory, config_hash,
                    model["n_jobs"],
                )
                prior = old_replay["models"][arm]["metrics"]["short_model_long_input"]
                actual_w_ap = group_metrics(y[valid][first & w], scores[key][first & w])["average_precision"]
                if abs(actual_w_ap - prior["w_ap"]) > 1e-12:
                    raise ValueError("Prefix model scoring does not match the previous replay")
            else:
                batch = entity_statistics(stream.filter(pl.Series(context)), keys).select(ID, *fields)
            training = batch.join(pl.DataFrame({ID: fit_ids}), on=ID, how="semi", maintain_order="left")
            if not training[ID].equals(fit_ids):
                raise ValueError("Feature scope must preserve every labeled training row")
            training_sha = record_parquet(directory / f"training-{key}.parquet", training)
            if key not in scores:
                feature_matrix = np.column_stack((X, training.select(fields).to_numpy()))
                scores[key], receipts[key] = fit_candidate(directory, key, expected, feature_matrix,
                                                           query_matrix, y[fit], names, cats, model,
                                                           None, config_hash)
            count = training[fields[0]].to_numpy()
            support[key] = {
                "train_feature_sha256": training_sha,
                "context_rows": int(context.sum()),
                "train_rows_with_peer": int((count > 0).sum()),
                "train_rows_with_fewer_peers_than_full": int((count < full_count).sum()),
            }
            print(f"{name}/{key} scored {len(scores[key]):,} rows with full features", flush=True)

    labels, dt = y[valid], (t[valid] - start) // DAY
    overall = evaluate_scored_rows(scores, labels, w, np.ones(len(labels), bool))
    overall["primary_ci_95"] = {
        f"{b}_minus_{a}": bounds(labels, scores[a], scores[b], dt, w, case["windows"] * 28)
        for a, b in PRIMARY
    }
    vals = overall["contrasts"]["e017-prefix84_minus_e017-full"]
    print(name, "prefix vs full training", vals, flush=True)
    return {"case": case, "overall": overall, "prefix84": evaluate_scored_rows(scores, labels, w, first),
            "tail": evaluate_scored_rows(scores, labels, w, ~first),
            "training_support": support, "receipts": receipts}


def run(data: Path, out: Path, workers: int) -> None:
    setup, files = frozen_setup(data)
    previous, old_replay = read_json(REFERENCE), read_json(REPLAY)
    origin = Path(previous["run_directory"])
    if (digest(origin / "report.json") != digest(REFERENCE)
            or digest(origin / "manifest.json") != previous["manifest_sha256"]
            or previous["manifest"]["model"] != setup["model"]
            or old_replay["source_report_sha256"] != digest(REFERENCE)):
        raise ValueError("Archived features and cross-replay must match the long-batch experiment")
    short = next(r for r in previous["runs"] if r["case"]["name"] == "w0_84")
    long = [r for r in previous["runs"] if r["case"]["name"] in ("w0_112", "wm1_140")]
    if len(long) != 2:
        raise ValueError("Expected the two original long batches")
    config = {"driver_sha256": digest(Path(__file__)), "protocol_sha256": digest(PROTOCOL),
              "long_batch_sha256": digest(REFERENCE), "replay_sha256": digest(REPLAY),
              "data_files": files, "versions": setup["versions"], "model": setup["model"],
              "source_hashes": {name: digest(Path(name)) for name in (
                  "baseline.py", "parallel_experiments.py", "proxy_behavior_experiment.py",
                  "long_proxy_batch.py", "rolling_diagnostics.py", "rolling_validation.py",
              )},
              "replicates": REPLICATES, "cases": [r["case"] for r in long], "prefix_days": 84}
    manifest = out / "manifest.json"
    save_json(manifest, config)
    work = partial(compare_case, data=data, source=origin, short=short, old_replay=old_replay,
                   out=out, config_hash=digest(manifest), model=setup["model"])
    if workers == 1:
        results = [work(r) for r in long]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(work, long))
    save_json(out / "report.json", {"status": "PROXY_TRAIN_CONTEXT_COMPLETE", "manifest": config,
                                     "manifest_sha256": digest(manifest), "run_directory": out.as_posix(),
                                     "results": results})
    print(f"Saved {out / 'report.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.resume:
        out = args.resume
        if not out.is_dir() or not out.name.startswith("proxy-train-context-"):
            parser.error("--resume expects an existing proxy-train-context directory")
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        out = Path("artifacts/experiments") / f"proxy-train-context-{stamp}"
        out.mkdir(parents=True, exist_ok=False)
    print(f"Proxy training context run: {out}", flush=True)
    run(args.data, out, args.workers)


if __name__ == "__main__":
    main()
