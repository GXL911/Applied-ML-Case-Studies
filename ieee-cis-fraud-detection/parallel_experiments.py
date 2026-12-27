"""Screen five independent changes against E001 on the same gap windows."""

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
    PAST_PROXY,
    TARGET,
    TIME,
    aligned_transactions,
    digest,
    encode,
    fit_scores,
    group_metrics,
    identity_audit,
    prior_counts,
    proxy_groups,
    read_core,
)
from drift_diagnostics import load_rolling, load_scores
from rolling_diagnostics import day_bootstrap
from rolling_validation import (
    DAY,
    frozen_setup,
    partition,
    read_json,
    save_json,
    save_parquet,
)

ARMS = ("e006", "e007", "e008", "e009", "e010")
METRICS = ("roc_auc", "average_precision")
SCOPES = ("all", "product_w", "identity_missing_seen")
TIME_FIELDS = tuple(f"D{i}" for i in range(1, 16))
UID_KEYS = ("card1", "addr1", "anchor_day")
UID_FEATURE = "prior_anchored_key_count"
HALF_LIFE = 60 * DAY
PRODUCT_RECENT = 30 * DAY
PRODUCT = "ProductCD"
PROTOCOL = Path("reports/PARALLEL_EXPERIMENT_PROTOCOL.md")


def recency_weights(time: np.ndarray) -> np.ndarray:
    weights = np.exp2((time - time.max()) / HALF_LIFE)
    return weights / weights.mean()


def product_weights(time: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, dict]:
    names, codes, totals = np.unique(groups, return_inverse=True, return_counts=True)
    recent = time > time.max() - PRODUCT_RECENT
    recent_counts = np.bincount(codes[recent], minlength=len(names))
    ratio = (recent_counts / recent.sum()) / (totals / len(time))
    ratio[recent_counts == 0] = 0.5
    weights = ratio[codes]
    weights /= weights.mean()
    counts = {name: {"full": int(a), "recent": int(b)}
              for name, a, b in zip(names, totals, recent_counts, strict=True)}
    return weights, counts


def anchored_counts(frame: pl.DataFrame) -> pl.Series:
    anchor = (pl.col(TIME) / DAY - pl.col("D1").cast(pl.Float64)).floor()
    with_anchor = frame.with_columns(anchor.cast(pl.Int32).alias(UID_KEYS[-1]))
    return prior_counts(with_anchor, UID_KEYS).cast(pl.Float32).rename(UID_FEATURE)


def weights_summary(weights: np.ndarray) -> dict:
    return {
        "min": float(weights.min()),
        "max": float(weights.max()),
        "mean": float(weights.mean()),
        "effective_sample_size": float(weights.sum() ** 2 / (weights @ weights)),
    }


def fit_candidate(
    directory: Path, arm: str, expected: pl.DataFrame, train: np.ndarray, val: np.ndarray,
    y: np.ndarray, names: list[str], categories: list[int], params: dict,
    weights: np.ndarray | None, manifest_hash: str,
) -> tuple[np.ndarray, dict]:
    model_path = directory / f"{arm}.txt"
    output = directory / f"{arm}-predictions.parquet"
    receipt_path = directory / f"{arm}.json"
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        saved = pl.read_parquet(output)
        if (
            receipt["manifest_sha256"] != manifest_hash
            or receipt["model_sha256"] != digest(model_path)
            or receipt["predictions_sha256"] != digest(output)
            or not saved.select(ID, TARGET).equals(expected)
        ):
            raise ValueError(f"Snapshot differs for {receipt_path}")
        return saved["prediction"].to_numpy(), receipt

    if weights is None:
        scores = fit_scores(train, val, y, names, categories, params, model_path)
    else:
        print(f"Fitting {directory.name}/{arm}: {len(train):,} weighted training rows", flush=True)
        model = lgb.LGBMClassifier(**params)
        model.fit(train, y, sample_weight=weights, feature_name=names, categorical_feature=categories)
        scores = model.booster_.predict(val, num_threads=params["n_jobs"])
        model.booster_.save_model(str(model_path))
        replay = lgb.Booster(model_file=str(model_path)).predict(val, num_threads=params["n_jobs"])
        if not np.array_equal(scores, replay):
            raise ValueError(f"Saved model failed prediction replay for {arm}")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError(f"Invalid probabilities for {arm}")
    save_parquet(output, expected.with_columns(pl.Series("prediction", scores)))
    receipt = {
        "manifest_sha256": manifest_hash,
        "predictions_sha256": digest(output),
        "model_sha256": digest(model_path),
    }
    save_json(receipt_path, receipt)
    return scores, receipt


def evaluate_window(
    info: dict, *, reference: Path, data: Path, out: Path, model: dict, manifest_hash: str,
) -> dict:
    name, start, stop = (info["window"][key] for key in ("name", "start", "stop"))
    core = read_core(data, labelled=True)
    assignments = pl.read_parquet(reference / "splits.parquet")
    time = core[TIME].to_numpy()
    masks = partition(time, core[ID].to_numpy(), start, stop)
    if not core[ID].equals(assignments[ID]) or any(
        not np.array_equal(mask, assignments[f"{name}_{key}"].to_numpy())
        for key, mask in masks.items()
    ):
        raise ValueError(f"Training or validation rows differ for {name}")
    fitted, valid = (masks[side] for side in ("gap30", "validation"))
    used = fitted | valid
    query = core.filter(pl.Series(valid))
    expected = query.select(ID, TARGET)
    old = load_scores(reference, info, query, "gap30")
    all_features = aligned_transactions(data, core)
    if all_features.width != 391 or not set(TIME_FIELDS).issubset(all_features.columns):
        raise ValueError("Expected the archived E001 transaction schema")

    active = valid[used]
    base = all_features.filter(pl.Series(used))
    names = base.columns
    X, V, cats, _ = encode(base, active)
    y, z = core[TARGET].to_numpy()[fitted], query[TARGET].to_numpy()
    days = (time[valid] - start) // DAY
    product = base[PRODUCT].fill_null("<missing>").to_numpy()
    rw = recency_weights(time[fitted])
    pw, counts = product_weights(time[fitted], product[~active])
    seen = proxy_groups(core.filter(pl.Series(fitted)), query, PAST_PROXY)["seen"]
    identity = identity_audit(data, "train", core)["covered_mask"][valid]
    groups = {"all": np.ones(len(z), dtype=bool), "product_w": product[active] == "W",
              "identity_missing_seen": seen & ~identity}
    base_metrics = {g: group_metrics(z[mask], old[mask]) for g, mask in groups.items()}
    keep = [i for i, field in enumerate(names) if field not in TIME_FIELDS]
    reduced = [names[i] for i in keep]
    reduced_cats = [reduced.index(names[i]) for i in cats]
    directory = out / name
    directory.mkdir(exist_ok=True)

    histories = anchored_counts(core.select(TIME, "card1", "addr1").filter(pl.Series(used))
                                .hstack(base.select("D1")))
    history = histories.to_numpy()
    models = {}
    for arm in ARMS:
        train, val, columns, categories, params, weights = X, V, names, cats, model, None
        if arm == "e006":
            weights = rw
        elif arm == "e007":
            weights = pw
        elif arm == "e008":
            train, val = X[:, keep], V[:, keep]
            columns, categories = reduced, reduced_cats
        elif arm == "e009":
            params = {**model, "num_leaves": 15}
        elif arm == "e010":
            train = np.column_stack((X, history[~active]))
            val = np.column_stack((V, history[active]))
            columns = [*names, UID_FEATURE]
        scores, receipt = fit_candidate(directory, arm, expected, train, val, y, columns,
                                        categories, params, weights, manifest_hash)
        stats = {g: group_metrics(z[m], scores[m]) for g, m in groups.items()}
        delta = {g: {k: stats[g][k] - base_metrics[g][k] for k in METRICS} for g in groups}
        models[arm] = {
            "metrics": stats,
            "delta_vs_e001": delta,
            "auc_day_resample_ci_95": day_bootstrap(z, old, scores, days),
            "checkpoint": receipt,
        }
        print(f"{name}/{arm}: AUC {stats['all']['roc_auc']:.6f}, "
              f"delta {delta['all']['roc_auc']:+.6f}", flush=True)
    return {
        "window": name,
        "train_rows": int(fitted.sum()),
        "train_positives": int(y.sum()),
        "e001": base_metrics,
        "candidates": models,
        "training_weights": {"e006": weights_summary(rw), "e007": weights_summary(pw)},
        "product_counts": counts,
        "e010_feature_coverage": {"train": int(np.isfinite(history[~active]).sum()),
                                 "validation": int(np.isfinite(history[active]).sum())},
    }


def run(reference: Path, data: Path, out: Path, workers: int) -> None:
    earlier, files = frozen_setup(data)
    report, _ = load_rolling(reference, data)
    model = earlier["model"]
    if report["manifest"]["model"] != model:
        raise ValueError("Rolling and baseline model parameters differ")
    manifest = {
        "driver_sha256": digest(Path(__file__)),
        "source_hashes": {name: digest(Path(name)) for name in (
            "baseline.py", "rolling_validation.py", "rolling_diagnostics.py", "drift_diagnostics.py",
        )},
        "protocol_sha256": digest(PROTOCOL),
        "rolling_report_sha256": digest(reference / "report.json"),
        "rolling_split_sha256": report["manifest"]["splits_sha256"],
        "data_files": files,
        "versions": earlier["versions"],
        "model": model,
        "candidates": list(ARMS),
    }
    path = out / "manifest.json"
    save_json(path, manifest)
    stamp = digest(path)
    worker = partial(evaluate_window, reference=reference, data=data, out=out,
                     model=model, manifest_hash=stamp)
    if workers == 1:
        rows = [worker(info) for info in report["windows"]]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(worker, report["windows"]))
    means = {}
    for arm in ARMS:
        delta = {g: {k: float(np.mean([r["candidates"][arm]["delta_vs_e001"][g][k] for r in rows]))
                     for k in METRICS} for g in SCOPES}
        wins = {g: sum(r["candidates"][arm]["delta_vs_e001"][g]["roc_auc"] > 0 for r in rows)
                for g in SCOPES}
        means[arm] = {
            "equal_window_mean_delta": delta,
            "auc_positive_windows": wins,
            "select_for_followup": (delta["all"]["roc_auc"] >= 0.001
                                    and delta["all"]["average_precision"] >= 0
                                    and min(wins["all"], wins["product_w"]) >= 2),
        }
    save_json(out / "report.json", {
        "status": "PARALLEL_DEVELOPMENT_COMPLETE",
        "run_directory": out.as_posix(),
        "manifest": manifest,
        "manifest_sha256": stamp,
        "windows": rows,
        "summary": means,
    })
    print(f"Saved parallel experiment report: {out / 'report.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rolling_run", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--resume", type=Path, metavar="RUN_DIR")
    args = parser.parse_args()
    if args.resume is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        directory = Path("artifacts/experiments") / f"parallel-{stamp}"
        directory.mkdir(parents=True, exist_ok=False)
    else:
        directory = args.resume
        if not directory.is_dir() or not directory.name.startswith("parallel-"):
            parser.error("--resume requires an existing parallel run directory")
    print(f"Parallel run directory: {directory}", flush=True)
    run(args.rolling_run, args.data, directory, args.workers)


if __name__ == "__main__":
    main()
