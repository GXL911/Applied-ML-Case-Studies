"""Evaluate existing candidates on earlier windows and one fixed 84-day batch."""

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
from drift_diagnostics import load_rolling
from parallel_experiments import UID_KEYS, fit_candidate, recency_weights
from proxy_behavior_experiment import (
    FEATURES,
    METRICS,
    entity_statistics,
    feature_labels,
)
from rolling_diagnostics import day_bootstrap
from rolling_validation import (
    DAY,
    GAP,
    WINDOW,
    frozen_setup,
    read_json,
    save_json,
    save_parquet,
)

PROTOCOL = Path("reports/PROXY_VALIDATION_EXTENSION_PROTOCOL.md")
ARMS = {"e001": (), "e006": (), "e014": FEATURES, "e016": FEATURES[1:]}
ARCHIVES = {
    "e006": Path("reports/parallel_results.json"),
    "e014": Path("reports/proxy_behavior_results.json"),
    "e016": Path("reports/proxy_count_ablation_results.json"),
}


def reference_w1(rolling: dict, reference: Path) -> tuple[dict, dict]:
    options = {"e001": reference / "w1/gap30-predictions.parquet"}
    hashes = {"e001": rolling["windows"][0]["models"]["gap30"]["checkpoint"]["predictions_sha256"]}
    for arm, archive in ARCHIVES.items():
        report = read_json(archive)
        run = Path(report["run_directory"])
        if digest(run / "report.json") != digest(archive):
            raise ValueError(f"The archive and source run differ for {arm}")
        old = report["windows"][0]
        receipt = old["candidates"][arm]["checkpoint"] if arm == "e006" else old["checkpoints"][arm]
        options[arm] = run / "w1" / f"{arm}-predictions.parquet"
        hashes[arm] = receipt["predictions_sha256"]
    if any(digest(path) != hashes[arm] for arm, path in options.items()):
        raise ValueError("Reference W1 prediction hashes differ")
    return options, hashes


def check_section(
    scores: dict, y: np.ndarray, time: np.ndarray, product_w: np.ndarray,
    start: int, mask: np.ndarray, peers: np.ndarray,
) -> dict:
    groups = {"all": mask, "product_w": mask & product_w}
    metrics = {arm: {key: group_metrics(y[g], p[g]) for key, g in groups.items()}
               for arm, p in scores.items()}
    changes = {
        arm: {key: {metric: results[metric] - metrics["e001"][key][metric] for metric in METRICS}
              for key, results in values.items()}
        for arm, values in metrics.items() if arm != "e001"
    }
    result = {"metrics": metrics, "delta_vs_e001": changes,
              "anchor_rows_with_peer": int((mask & peers).sum())}
    days = (time[mask] - start) // DAY
    if days.max() < WINDOW // DAY:
        result["conditional_day_ci_95"] = {
            arm: day_bootstrap(y[mask], scores["e001"][mask], p[mask], days)
            for arm, p in scores.items() if arm != "e001"
        }
    return result


def fit_case(
    spec: dict, *, data: Path, out: Path, model: dict, manifest_hash: str, short_w1: dict,
) -> dict:
    name, start, end = (spec[k] for k in ("name", "start", "end"))
    core = read_core(data, labelled=True)
    t = core[TIME].to_numpy()
    fit, val = t <= start - GAP, (t >= start) & (t < end)
    used = fit | val
    active = val[used]
    target = core[TARGET].to_numpy()
    val_rows = core.select(ID, TARGET).filter(pl.Series(val))
    base = aligned_transactions(data, core).filter(pl.Series(used))
    X, V, cats, _ = encode(base, active)
    if base.width != 391:
        raise ValueError("Expected E001's original fields")
    stream = core.select(ID, TIME, "card1", "addr1").filter(pl.Series(used)).hstack(
        base.select("D1", "TransactionAmt", "C13"),
    ).with_columns((pl.col(TIME) / DAY - pl.col("D1").cast(pl.Float64))
                   .floor().cast(pl.Int32).alias(UID_KEYS[-1]))
    feature = entity_statistics(stream, UID_KEYS).select(ID, *feature_labels("batch"))
    if not feature[ID].equals(stream[ID]):
        raise ValueError("Feature spine changed")
    directory = out / name
    directory.mkdir(exist_ok=True)
    path = directory / "features-anchor-batch.parquet"
    if path.exists():
        if not pl.read_parquet(path).equals(feature):
            raise ValueError("Stored feature snapshot differs")
    else:
        save_parquet(path, feature)
    scores, receipts = {}, {}
    for arm, names in ARMS.items():
        train, query = X, V
        if names:
            extra = feature.select(f"batch_{f}" for f in names).to_numpy()
            train, query = np.column_stack((X, extra[~active])), np.column_stack((V, extra[active]))
        weights = recency_weights(t[fit]) if arm == "e006" else None
        scores[arm], receipts[arm] = fit_candidate(
            directory, arm, val_rows, train, query, target[fit], [*base.columns, *names], cats,
            model, weights, manifest_hash,
        )

    y, time = target[val], t[val]
    product = base["ProductCD"].filter(pl.Series(active)).fill_null("").to_numpy() == "W"
    peers = feature["batch_proxy_event_count"].filter(pl.Series(active)).fill_null(0).to_numpy() > 0
    result = {"case": spec, "train_rows": int(fit.sum()), "train_positives": int(target[fit].sum()),
              "feature_hash": digest(path), "checkpoints": receipts}
    result["overall"] = check_section(scores, y, time, product, start, np.ones(len(y), bool), peers)
    if name == "long84":
        bands = {}
        for i in range(3):
            lo = start + i * WINDOW
            band = (time >= lo) & (time < lo + WINDOW)
            bands[f"w{i + 1}"] = check_section(scores, y, time, product, lo, band, peers)
        result["bands"] = bands
        first = time < start + WINDOW
        comparisons = {}
        for arm, file in short_w1.items():
            stored = pl.read_parquet(file)
            if not stored.select(ID, TARGET).equals(val_rows.filter(pl.Series(first))):
                raise ValueError(f"Short and long W1 scores differ in row identity for {arm}")
            earlier, extended = stored["prediction"].to_numpy(), scores[arm][first]
            exact = bool(np.array_equal(earlier, extended))
            if arm in ("e001", "e006") and not exact:
                raise ValueError(f"Unchanged features must reproduce the original W1 predictions for {arm}")
            a, b = group_metrics(y[first], earlier), group_metrics(y[first], extended)
            comparisons[arm] = {
                "short": a, "long_batch": b, "exact_prediction_replay": exact,
                "delta": {key: b[key] - a[key] for key in METRICS},
                "conditional_day_ci_95": day_bootstrap(y[first], earlier, extended,
                                                         (time[first] - start) // DAY),
            }
        result["w1_long_minus_short"] = comparisons
    print(name, {a: round(v["all"]["roc_auc"], 6) for a, v in
                 result["overall"]["metrics"].items()}, flush=True)
    return result


def run(data: Path, reference: Path, out: Path, workers: int) -> None:
    prior, files = frozen_setup(data)
    rolling, assigned = load_rolling(reference, data)
    windows = list(rolling["manifest"]["windows"])
    start = windows[0]["start"]
    stop = windows[-1]["stop"]
    if len(windows) != 3 or stop - start != 3 * WINDOW or prior["model"] != rolling["manifest"]["model"]:
        raise ValueError("Expected original model and three adjacent frozen windows")
    core = read_core(data, labelled=True)
    time = core[TIME].to_numpy()
    if not core[ID].equals(assigned[ID]) or not np.array_equal(
        time <= start - GAP, assigned["w1_gap30"].to_numpy(),
    ):
        raise ValueError("Long-batch training must exactly match W1")
    cases = [{"name": "earlier1", "start": start - 2 * WINDOW, "end": start - WINDOW},
             {"name": "earlier0", "start": start - WINDOW, "end": start},
             {"name": "long84", "start": start, "end": stop}]
    sources, prediction_hashes = reference_w1(rolling, reference)
    manifest = {
        "driver_sha256": digest(Path(__file__)), "protocol_sha256": digest(PROTOCOL),
        "rolling_report_sha256": digest(reference / "report.json"),
        "rolling_split_sha256": rolling["manifest"]["splits_sha256"],
        "source_hashes": {name: digest(Path(name)) for name in (
            "baseline.py", "rolling_validation.py", "rolling_diagnostics.py", "drift_diagnostics.py",
            "parallel_experiments.py", "proxy_behavior_experiment.py",
        )},
        "archive_hashes": {a: digest(path) for a, path in ARCHIVES.items()},
        "w1_prediction_hashes": prediction_hashes,
        "data_files": files, "versions": prior["versions"], "model": prior["model"],
        "cases": cases, "arms": {a: list(fields) for a, fields in ARMS.items()},
    }
    path = out / "manifest.json"
    save_json(path, manifest)
    job = partial(fit_case, data=data, out=out, model=prior["model"], manifest_hash=digest(path),
                  short_w1=sources)
    if workers == 1:
        rows = [job(c) for c in cases]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(job, cases))
    earlier = {arm: [r["overall"]["delta_vs_e001"][arm]["all"] for r in rows[:2]]
               for arm in ARMS if arm != "e001"}
    means = {arm: {metric: float(np.mean([r[metric] for r in values])) for metric in METRICS}
             for arm, values in earlier.items()}
    confirmation = {
        arm: (all(r["roc_auc"] > 0 for r in values) and means[arm]["roc_auc"] >= 0.001
              and means[arm]["average_precision"] >= 0)
        for arm, values in earlier.items()
    }
    save_json(out / "report.json", {
        "status": "VALIDATION_EXTENSION_COMPLETE", "manifest": manifest,
        "manifest_sha256": digest(path), "run_directory": out.as_posix(), "cases": rows,
        "earlier_window_mean_delta": means, "earlier_window_direction_pass": confirmation,
    })
    print(f"Saved validation extension: {out / 'report.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rolling_run", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.resume:
        out = args.resume
        if not out.is_dir() or not out.name.startswith("proxy-validation-extension-"):
            parser.error("--resume requires a prior proxy validation extension directory")
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        out = Path("artifacts/experiments") / f"proxy-validation-extension-{stamp}"
        out.mkdir(parents=True, exist_ok=False)
    print(f"Proxy validation extension: {out}", flush=True)
    run(args.data, args.rolling_run, out, args.workers)


if __name__ == "__main__":
    main()
