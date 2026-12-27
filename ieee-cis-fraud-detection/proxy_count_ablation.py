"""Separate batch proxy counts from the other behavior features on frozen windows."""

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
    TARGET,
    TIME,
    aligned_transactions,
    digest,
    encode,
    group_metrics,
    read_core,
)
from drift_diagnostics import load_rolling, load_scores
from parallel_experiments import fit_candidate
from proxy_behavior_experiment import FEATURES, METRICS, feature_labels
from rolling_diagnostics import day_bootstrap
from rolling_validation import DAY, frozen_setup, read_json, save_json

PROTOCOL = Path("reports/PROXY_COUNT_ABLATION_PROTOCOL.md")
MAIN = Path("reports/proxy_behavior_results.json")
ARMS = {"e015": FEATURES[:1], "e016": FEATURES[1:]}
CONTRASTS = (("e001", "e015"), ("e001", "e016"), ("e015", "e014"), ("e016", "e014"))


def fit_window(
    pair: tuple[dict, dict], *, reference: Path, study: Path, data: Path, out: Path,
    model: dict, manifest_hash: str,
) -> dict:
    info, earlier = pair
    name, start = (info["window"][k] for k in ("name", "start"))
    if name != earlier["window"]:
        raise ValueError("The source runs have a different window order")
    core = read_core(data, labelled=True)
    assigns = pl.read_parquet(reference / "splits.parquet")
    if not assigns[ID].equals(core[ID]):
        raise ValueError("Frozen phases have different transaction IDs")
    fit, val = (assigns[f"{name}_{role}"].to_numpy() for role in ("gap30", "validation"))
    used = fit | val
    active = val[used]
    query = core.select(ID, TARGET).filter(pl.Series(val))
    path = study / name / "features-anchor.parquet"
    before_path = study / name / "e014-predictions.parquet"
    frozen = pl.read_parquet(path)
    saved = pl.read_parquet(before_path)
    if (digest(path) != earlier["feature_hashes"]["anchor"]
            or digest(before_path) != earlier["checkpoints"]["e014"]["predictions_sha256"]
            or not frozen[ID].equals(core[ID].filter(pl.Series(used)))
            or not saved.select(ID, TARGET).equals(query)):
        raise ValueError(f"Model or feature artifacts changed for {name}")
    predictions = {"e001": load_scores(reference, info, query, "gap30"),
                   "e014": saved["prediction"].to_numpy()}
    base = aligned_transactions(data, core).filter(pl.Series(used))
    X, V, cats, _ = encode(base, active)
    if base.width != 391:
        raise ValueError("E001 feature schema changed")
    batch = frozen.select(feature_labels("batch"))
    labels = core[TARGET].to_numpy()
    directory = out / name
    directory.mkdir(exist_ok=True)
    receipts = {}
    for arm, names in ARMS.items():
        extra = batch.select(f"batch_{feature}" for feature in names).to_numpy()
        predictions[arm], receipts[arm] = fit_candidate(
            directory, arm, query, np.column_stack((X, extra[~active])),
            np.column_stack((V, extra[active])), labels[fit], [*base.columns, *names],
            cats, model, None, manifest_hash,
        )
    y = labels[val]
    product = base["ProductCD"].filter(pl.Series(active)).fill_null("").to_numpy()
    groups = {"all": np.ones(len(y), dtype=bool), "product_w": product == "W"}
    metrics = {arm: {g: group_metrics(y[m], p[m]) for g, m in groups.items()}
               for arm, p in predictions.items()}
    days = (core[TIME].to_numpy()[val] - start) // DAY
    comparisons = {}
    for a, b in CONTRASTS:
        comparisons[f"{b}_minus_{a}"] = {
            "scopes": {g: {k: metrics[b][g][k] - metrics[a][g][k] for k in METRICS} for g in groups},
            "day_resample_auc_ci_95": day_bootstrap(y, predictions[a], predictions[b], days),
        }
    print(f"{name}: E015 {metrics['e015']['all']['roc_auc']:.6f}, "
          f"E016 {metrics['e016']['all']['roc_auc']:.6f}", flush=True)
    return {"window": name, "metrics": metrics, "contrasts": comparisons, "checkpoints": receipts}


def run(reference: Path, study: Path, data: Path, out: Path, workers: int) -> None:
    baseline, files = frozen_setup(data)
    rolling, _ = load_rolling(reference, data)
    prior_path = study / "report.json"
    prior = read_json(prior_path)
    if (digest(prior_path) != digest(MAIN)
            or prior["manifest_sha256"] != digest(study / "manifest.json")
            or prior["manifest"]["rolling_report_sha256"] != digest(reference / "report.json")
            or prior["manifest"]["model"] != baseline["model"]
            or prior["manifest"]["driver_sha256"] != digest(Path("proxy_behavior_experiment.py"))):
        raise ValueError("Expected the original archived 2x2 study")
    manifest = {
        "driver_sha256": digest(Path(__file__)),
        "protocol_sha256": digest(PROTOCOL),
        "behavior_report_sha256": digest(prior_path),
        "rolling_report_sha256": digest(reference / "report.json"),
        "source_driver_sha256": prior["manifest"]["driver_sha256"],
        "rolling_split_sha256": rolling["manifest"]["splits_sha256"],
        "data_files": files,
        "model": baseline["model"],
        "arms": {arm: list(names) for arm, names in ARMS.items()},
    }
    path = out / "manifest.json"
    save_json(path, manifest)
    pairs = list(zip(rolling["windows"], prior["windows"], strict=True))
    work = partial(fit_window, reference=reference, study=study, data=data, out=out,
                   model=baseline["model"], manifest_hash=digest(path))
    if workers == 1:
        rows = list(map(work, pairs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(work, pairs))
    means = {a: {g: {k: float(np.mean([row["metrics"][a][g][k] for row in rows])) for k in METRICS}
                 for g in ("all", "product_w")} for a in ("e001", "e015", "e016", "e014")}
    save_json(out / "report.json", {
        "status": "PROXY_COUNT_ABLATION_COMPLETE", "manifest": manifest,
        "manifest_sha256": digest(path), "run_directory": out.as_posix(),
        "windows": rows, "equal_window_means": means,
    })
    print(f"Saved count ablation: {out / 'report.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rolling_run", type=Path)
    parser.add_argument("proxy_study", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--resume", type=Path, metavar="RUN_DIR")
    args = parser.parse_args()
    if args.resume is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        out = Path("artifacts/experiments") / f"proxy-count-ablation-{stamp}"
        out.mkdir(parents=True, exist_ok=False)
    else:
        out = args.resume
        if not out.is_dir() or not out.name.startswith("proxy-count-ablation-"):
            parser.error("--resume requires an existing proxy count ablation directory")
    print(f"Proxy count ablation run: {out}", flush=True)
    run(args.rolling_run, args.proxy_study, args.data, out, args.workers)


if __name__ == "__main__":
    main()
