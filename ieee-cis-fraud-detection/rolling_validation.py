"""Run matched IEEE-CIS time-window diagnostics using the archived E001 setup."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl

from baseline import (
    ID,
    MODEL,
    PAST_PROXY,
    TARGET,
    TIME,
    aligned_transactions,
    digest,
    encode,
    fit_scores,
    group_metrics,
    identity_audit,
    proxy_groups,
    read_core,
    split_profile,
)

DAY = 86_400
GAP = 2_592_093
WINDOW = 28 * DAY
ARMS = ("full_no_gap", "matched_recent", "gap30")
REFERENCE = Path("reports/first_round.json")
PROTOCOL = Path("reports/ROLLING_PROTOCOL.md")


def time_windows(time: np.ndarray) -> list[tuple[int, int]]:
    end = int(time.max()) + 1
    return [(end - i * WINDOW, end - (i - 1) * WINDOW) for i in (3, 2, 1)]


def partition(
    time: np.ndarray, ids: np.ndarray, start: int, stop: int, gap: int = GAP,
) -> dict[str, np.ndarray]:
    validation = (start <= time) & (time < stop)
    available = time < start
    earlier = available & (time <= start - gap)
    n = int(earlier.sum())
    if not n or not validation.any():
        raise ValueError("Expected nonempty gap training and validation rows")
    order = np.lexsort((ids, time))
    eligible = order[available[order]]
    recent = np.zeros(len(time), dtype=bool)
    recent[eligible[-n:]] = True
    return dict(
        validation=validation, full_no_gap=available, matched_recent=recent, gap30=earlier,
    )


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload: dict) -> None:
    if path.exists():
        if read_json(path) != payload:
            raise ValueError(f"Saved metadata differs: {path}")
        return
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def save_parquet(path: Path, frame: pl.DataFrame) -> None:
    temp = path.with_suffix(".tmp")
    frame.write_parquet(temp)
    temp.replace(path)


def frozen_setup(root: Path) -> tuple[dict, dict]:
    prior = read_json(REFERENCE)
    files = prior["data_files"]
    if (
        prior["status"] != "DEVELOPMENT_BASELINES_COMPLETE"
        or prior["train_end_to_test_start_seconds"] != GAP
        or prior["model"] != {**MODEL, "n_jobs": 8}
        or prior["implementation_sha256"] != digest(Path("baseline.py"))
        or prior["versions"] != {name: version(name) for name in prior["versions"]}
    ):
        raise ValueError("The archived E001 source, gap, model or versions differ")
    for name, expected in files.items():
        path = root / name
        if path.stat().st_size != expected["bytes"] or digest(path) != expected["sha256"]:
            raise ValueError(f"Official file differs from the E001 audit: {name}")
    return prior, files


def get_scores(
    directory: Path, feature_frame: pl.DataFrame, train: pl.DataFrame, chosen: np.ndarray,
    val: np.ndarray, model: dict, arm: str, config_hash: str,
) -> tuple[np.ndarray, dict]:
    predictions = directory / f"{arm}-predictions.parquet"
    booster = directory / f"{arm}.txt"
    receipt = directory / f"{arm}.json"
    expected = train.select(ID, TARGET).filter(pl.Series(val))
    if receipt.exists():
        saved = read_json(receipt)
        if (
            saved["manifest_sha256"] != config_hash
            or saved["predictions_sha256"] != digest(predictions)
            or saved["model_sha256"] != digest(booster)
        ):
            raise ValueError(f"Cannot resume changed checkpoint: {receipt}")
        restored = pl.read_parquet(predictions)
        if not restored.select(ID, TARGET).equals(expected):
            raise ValueError(f"Resume validation IDs differ: {predictions}")
        return restored["prediction"].to_numpy(), saved

    both = chosen | val
    mini = feature_frame.filter(pl.Series(both))
    fit, query, categorical, unknown = encode(mini, val[both])
    output = fit_scores(fit, query, train[TARGET].to_numpy()[chosen], mini.columns,
                        categorical, model, booster)
    save_parquet(predictions, expected.with_columns(pl.Series("prediction", output)))
    saved = {
        "manifest_sha256": config_hash,
        "predictions_sha256": digest(predictions),
        "model_sha256": digest(booster),
        "unseen_categorical_values": unknown,
    }
    save_json(receipt, saved)
    return output, saved


def window_run(
    details: dict, *, root: Path, run: Path, model: dict, config_hash: str,
) -> dict:
    name, start, stop = details["name"], details["start"], details["stop"]
    directory = run / name
    directory.mkdir(exist_ok=True)
    train = read_core(root, labelled=True)
    time, ids = train[TIME].to_numpy(), train[ID].to_numpy()
    masks = partition(time, ids, start, stop)
    split = pl.read_parquet(run / "splits.parquet", columns=[
        ID, *(f"{name}_{key}" for key in masks),
    ])
    if not split[ID].equals(train[ID]) or any(
        not np.array_equal(mask, split[f"{name}_{key}"].to_numpy())
        for key, mask in masks.items()
    ):
        raise ValueError(f"{name} does not match the frozen assignment")
    features = aligned_transactions(root, train)
    if features.width != 391:
        raise ValueError("Unexpected E001 feature count")
    val = masks["validation"]
    query = train.filter(pl.Series(val))
    identity = identity_audit(root, "train", train)["covered_mask"][val]
    anchor = train.filter(pl.Series(masks["gap30"]))
    proxy = proxy_groups(anchor, query, PAST_PROXY)
    groups = {
        **{f"gap_proxy_{group}": mask for group, mask in proxy.items()},
        "identity_present": identity,
        "identity_missing": ~identity,
    }
    result = {
        "window": details,
        "validation": split_profile(query),
        "models": {},
    }
    y = query[TARGET].to_numpy()
    if set(y) != {0, 1}:
        raise ValueError(f"{name} validation requires both classes")
    for arm in ARMS:
        mask = masks[arm]
        fit = train.filter(pl.Series(mask))
        if set(fit[TARGET].to_numpy()) != {0, 1} or (mask & val).any():
            raise ValueError(f"Invalid training assignment for {name}/{arm}")
        p, checkpoint = get_scores(directory, features, train, mask, val, model, arm, config_hash)
        seen = proxy_groups(fit, query, PAST_PROXY)
        result["models"][arm] = {
            "fit": split_profile(fit),
            "fit_end_to_validation_start_seconds": int(query[TIME].min() - fit[TIME].max()),
            **group_metrics(y, p),
            "fixed_groups": {key: group_metrics(y[m], p[m]) for key, m in groups.items()},
            "proxy_rows_by_own_fit": {key: int(m.sum()) for key, m in seen.items()},
            "checkpoint": checkpoint,
        }
        print(
            f"{name}/{arm}: AUC {result['models'][arm]['roc_auc']:.6f}, "
            f"AP {result['models'][arm]['average_precision']:.6f}",
            flush=True,
        )
    while_gap = result["models"]["gap30"]
    result["gap_contrasts"] = {
        arm: {
            metric: while_gap[metric] - result["models"][arm][metric]
            for metric in ("roc_auc", "average_precision")
        }
        for arm in ARMS if arm != "gap30"
    }
    return result


def run_study(root: Path, directory: Path, workers: int) -> None:
    prior, files = frozen_setup(root)
    train = read_core(root, labelled=True)
    time, ids = train[TIME].to_numpy(), train[ID].to_numpy()
    windows = [
        {"name": f"w{i}", "start": start, "stop": stop}
        for i, (start, stop) in enumerate(time_windows(time), 1)
    ]
    assignments = train.select(ID).with_columns(
        *(pl.Series(f"{w['name']}_{key}", mask)
          for w in windows for key, mask in partition(time, ids, w["start"], w["stop"]).items())
    )
    split_path = directory / "splits.parquet"
    if split_path.exists():
        if not pl.read_parquet(split_path).equals(assignments):
            raise ValueError("Resume split differs from the frozen transaction roles")
    else:
        save_parquet(split_path, assignments)
    manifest = {
        "source_report_sha256": digest(REFERENCE),
        "baseline_source_sha256": prior["implementation_sha256"],
        "driver_sha256": digest(Path(__file__)),
        "protocol_sha256": digest(PROTOCOL),
        "gap_seconds": GAP,
        "window_seconds": WINDOW,
        "windows": windows,
        "model": prior["model"],
        "versions": prior["versions"],
        "data_files": files,
        "splits_sha256": digest(split_path),
    }
    path = directory / "manifest.json"
    save_json(path, manifest)
    config_hash = digest(path)
    work = partial(window_run, root=root, run=directory, model=prior["model"],
                   config_hash=config_hash)
    if workers == 1:
        results = [work(w) for w in windows]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(work, windows))
    summary = {
        arm: {
            metric: float(np.mean([row["gap_contrasts"][arm][metric] for row in results]))
            for metric in ("roc_auc", "average_precision")
        }
        for arm in ARMS if arm != "gap30"
    }
    save_json(directory / "report.json", {
        "status": "ROLLING_DEVELOPMENT_COMPLETE",
        "manifest": manifest,
        "manifest_sha256": config_hash,
        "run_directory": directory.as_posix(),
        "windows": results,
        "equal_window_mean_of_gap_minus_comparator": summary,
    })
    print(f"Saved rolling report: {directory / 'report.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--resume", type=Path, metavar="RUN_DIR")
    args = parser.parse_args()
    if args.resume is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        directory = Path("artifacts/experiments") / f"rolling-validation-{stamp}"
        directory.mkdir(parents=True, exist_ok=False)
    else:
        directory = args.resume
        if not directory.is_dir() or not directory.name.startswith("rolling-validation-"):
            parser.error("--resume requires an existing rolling-validation directory")
    print(f"Rolling study directory: {directory}", flush=True)
    run_study(args.data, directory, args.workers)


if __name__ == "__main__":
    main()
