"""Measure identity availability and payload separately on the frozen time windows."""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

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
    proxy_groups,
    read_core,
)
from rolling_diagnostics import day_bootstrap
from rolling_validation import DAY, GAP, frozen_setup, read_json, save_json, save_parquet

FLAG = "has_identity_record"
ATTRIBUTES = (*(f"id_{i:02d}" for i in range(1, 39)), "DeviceType", "DeviceInfo")
CATEGORICAL = frozenset(ATTRIBUTES[11:])
E001, E003, E004 = "E001_transaction", "E003_identity_presence", "E004_identity_payload"
PROTOCOL = Path("reports/IDENTITY_PROTOCOL.md")
ROLLING = Path("reports/rolling_validation.json")


def load_identity(path: Path) -> pl.DataFrame:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        names = next(csv.reader(stream))
    canonical = {name: name.replace("id-", "id_", 1) for name in names}
    if len(names) != len(ATTRIBUTES) + 1 or set(canonical.values()) != {ID, *ATTRIBUTES}:
        raise ValueError(f"Unexpected identity columns: {path}")
    schema = {
        name: (
            pl.Int64 if field == ID else pl.String if field in CATEGORICAL else pl.Float32
        )
        for name, field in canonical.items()
    }
    identity = (
        pl.scan_csv(path, schema_overrides=schema, null_values=["", "NaN"])
        .rename({name: field for name, field in canonical.items() if name != field})
        .select(ID, *ATTRIBUTES)
        .collect()
    )
    if identity[ID].null_count() or identity[ID].n_unique() != identity.height:
        raise ValueError(f"Identity keys must be complete and unique: {path}")
    return identity


def attach_identity(spine: pl.DataFrame, identity: pl.DataFrame) -> pl.DataFrame:
    joined = spine.select(ID).join(
        identity.with_columns(pl.lit(1, dtype=pl.Float32).alias(FLAG)),
        on=ID, how="left", maintain_order="left",
    ).with_columns(pl.col(FLAG).fill_null(0))
    if not joined[ID].equals(spine[ID]) or int(joined[FLAG].sum()) != identity.height:
        raise ValueError("The identity join changed the spine or found orphan identity rows")
    return joined.select(FLAG, *ATTRIBUTES)


def encode_identity(
    identity: pl.DataFrame, val: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[int], dict]:
    train_side = pl.Series(~val)
    query_side = pl.Series(val)
    features = np.empty((identity.height, identity.width), dtype=np.float32, order="F")
    categories = []
    unknown = {}
    for i, name in enumerate(identity.columns):
        col = identity[name]
        if name in CATEGORICAL:
            vocab = col.filter(train_side).drop_nulls().unique().sort()
            coded = col.replace_strict(
                vocab, range(len(vocab)), default=None, return_dtype=pl.Float32,
            )
            unknown[name] = int((col.is_not_null() & coded.is_null()).filter(query_side).sum())
            features[:, i] = coded.to_numpy()
            categories.append(i)
        else:
            values = col.to_numpy().astype(np.float32, copy=True)
            values[~np.isfinite(values)] = np.nan
            features[:, i] = values
    return features[~val], features[val], categories, unknown


def run_fit(
    directory: Path, arm: str, expected: pl.DataFrame, x: np.ndarray, v: np.ndarray,
    y: np.ndarray, names: list[str], categories: list[int], model: dict, manifest_hash: str,
) -> tuple[np.ndarray, dict]:
    path = directory / f"{arm}-predictions.parquet"
    booster = directory / f"{arm}.txt"
    receipt = directory / f"{arm}.json"
    if receipt.exists():
        saved = read_json(receipt)
        restored = pl.read_parquet(path)
        if (
            saved["manifest_sha256"] != manifest_hash
            or saved["prediction_sha256"] != digest(path)
            or saved["model_sha256"] != digest(booster)
            or not restored.select(ID, TARGET).equals(expected)
        ):
            raise ValueError(f"Identity checkpoint changed: {receipt}")
        return restored["prediction"].to_numpy(), saved
    p = fit_scores(x, v, y, names, categories, model, booster)
    save_parquet(path, expected.with_columns(pl.Series("prediction", p)))
    saved = {
        "manifest_sha256": manifest_hash,
        "prediction_sha256": digest(path),
        "model_sha256": digest(booster),
    }
    save_json(receipt, saved)
    return p, saved


def evaluate_window(
    info: dict, *, data: Path, reference: Path, out: Path, model: dict, manifest_hash: str,
) -> dict:
    window = info["window"]
    name, start = window["name"], window["start"]
    path = reference / name / "gap30-predictions.parquet"
    prior = info["models"]["gap30"]
    if (
        digest(path) != prior["checkpoint"]["predictions_sha256"]
        or digest(reference / name / "gap30.txt") != prior["checkpoint"]["model_sha256"]
    ):
        raise ValueError("Reference predictions or model differ")
    directory = out / name
    directory.mkdir(exist_ok=True)
    actual = read_core(data, labelled=True)
    assignment = pl.read_parquet(reference / "splits.parquet")
    val, chosen = (assignment[f"{name}_{arm}"].to_numpy() for arm in ("validation", "gap30"))
    time = actual[TIME].to_numpy()
    if (
        not actual[ID].equals(assignment[ID])
        or not np.array_equal(val, (time >= start) & (time < window["stop"]))
        or not np.array_equal(chosen, time <= start - GAP)
        or (val & chosen).any()
    ):
        raise ValueError("Identity experiment roles differ from the rolling validation")
    old = pl.read_parquet(path)
    expected = actual.select(ID, TARGET).filter(pl.Series(val))
    if not old.select(ID, TARGET).equals(expected):
        raise ValueError("E001 predictions do not align to the same labelled validation rows")
    labels = expected[TARGET].to_numpy()
    baseline = old["prediction"].to_numpy()
    if abs(group_metrics(labels, baseline)["roc_auc"] - prior["roc_auc"]) > 1e-12:
        raise ValueError("E001 AUC differs from the archived window")

    both = chosen | val
    active = val[both]
    transaction = aligned_transactions(data, actual).filter(pl.Series(both))
    identity = attach_identity(actual, load_identity(data / "train_identity.csv"))
    a, b, base_cats, _ = encode(transaction, active)
    i, j, identity_cats, unseen = encode_identity(identity.filter(pl.Series(both)), active)
    names = transaction.columns
    if len(names) != 391:
        raise ValueError("Expected the transaction-only E001 fields")
    cohorts = proxy_groups(
        actual.filter(pl.Series(chosen)), actual.filter(pl.Series(val)), PAST_PROXY,
    )
    has = j[:, 0] == 1
    cohorts.update(identity_present=has, identity_missing=~has)
    result = {E001: group_metrics(labels, baseline)}
    scores = {E001: baseline}
    result[E001]["groups"] = {key: group_metrics(labels[m], baseline[m])
                              for key, m in cohorts.items()}
    variants = (
        (E003, i[:, :1], j[:, :1], [FLAG], base_cats),
        (E004, i, j, [FLAG, *ATTRIBUTES], [*base_cats, *(len(names) + c for c in identity_cats)]),
    )
    for arm, train_extra, val_extra, extra_names, cats in variants:
        p, saved = run_fit(
            directory, arm, expected, np.column_stack((a, train_extra)),
            np.column_stack((b, val_extra)), actual[TARGET].to_numpy()[chosen],
            [*names, *extra_names], cats, model, manifest_hash,
        )
        scores[arm] = p
        result[arm] = {
            **group_metrics(labels, p),
            "groups": {key: group_metrics(labels[m], p[m]) for key, m in cohorts.items()},
            "checkpoint": saved,
        }
        print(f"{name}/{arm}: AUC {result[arm]['roc_auc']:.6f}", flush=True)
    contrasts = {}
    days = (time[val] - start) // DAY
    for old_arm, new_arm in ((E001, E003), (E003, E004), (E001, E004)):
        contrasts[f"{new_arm}_minus_{old_arm}"] = {
            **{metric: result[new_arm][metric] - result[old_arm][metric]
               for metric in ("roc_auc", "average_precision")},
            "day_resample_ci_95": day_bootstrap(labels, scores[old_arm], scores[new_arm], days),
        }
    return {
        "window": name, "train_rows": int(chosen.sum()), "models": result,
        "contrasts": contrasts, "payload_unknown_categorical": unseen,
    }


def run(data: Path, reference: Path, out: Path, workers: int) -> None:
    previous, files = frozen_setup(data)
    source = reference / "report.json"
    recorded = read_json(source)
    if (
        recorded["status"] != "ROLLING_DEVELOPMENT_COMPLETE"
        or digest(source) != digest(ROLLING)
        or digest(reference / "splits.parquet") != recorded["manifest"]["splits_sha256"]
        or digest(reference / "manifest.json") != recorded["manifest_sha256"]
        or recorded["manifest"]["model"] != previous["model"]
    ):
        raise ValueError("Identity experiment must reuse the archived rolling inputs")
    # Parse both schemas to verify the official train/test spelling difference.
    identity_counts = {
        part: load_identity(data / f"{part}_identity.csv").height for part in ("train", "test")
    }
    manifest = {
        "driver_sha256": digest(Path(__file__)),
        "protocol_sha256": digest(PROTOCOL),
        "rolling_report_sha256": digest(source),
        "rolling_split_sha256": recorded["manifest"]["splits_sha256"],
        "data_files": files,
        "model": previous["model"],
        "versions": previous["versions"],
        "identity_rows": identity_counts,
        "payload_fields": list(ATTRIBUTES),
    }
    path = out / "manifest.json"
    save_json(path, manifest)
    work = partial(
        evaluate_window, data=data, reference=reference, out=out, model=previous["model"],
        manifest_hash=digest(path),
    )
    if workers == 1:
        results = [work(window) for window in recorded["windows"]]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(work, recorded["windows"]))
    summary = {
        name: {metric: float(np.mean([r["models"][name][metric] for r in results]))
               for metric in ("roc_auc", "average_precision")}
        for name in (E001, E003, E004)
    }
    save_json(out / "report.json", {
        "status": "IDENTITY_DEVELOPMENT_COMPLETE",
        "manifest": manifest,
        "manifest_sha256": digest(path),
        "run_directory": out.as_posix(),
        "windows": results,
        "equal_window_means": summary,
    })
    print(f"Saved identity report: {out / 'report.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rolling_run", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--resume", type=Path, metavar="RUN_DIR")
    args = parser.parse_args()
    if args.resume is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        directory = Path("artifacts/experiments") / f"identity-{stamp}"
        directory.mkdir(parents=True, exist_ok=False)
    else:
        directory = args.resume
        if not directory.is_dir() or not directory.name.startswith("identity-"):
            parser.error("--resume requires an existing identity run directory")
    print(f"Identity experiment directory: {directory}", flush=True)
    run(args.data, args.rolling_run, directory, args.workers)


if __name__ == "__main__":
    main()
