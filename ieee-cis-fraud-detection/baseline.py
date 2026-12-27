"""Audit IEEE-CIS and compare transaction baselines on two frozen holdouts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

ID, TIME, TARGET = "TransactionID", "TransactionDT", "isFraud"
PRIOR = "prior_proxy_transactions"
FILES = (
    "train_transaction.csv", "train_identity.csv", "test_transaction.csv",
    "test_identity.csv", "sample_submission.csv",
)
PROXIES = {
    "card1": ("card1",),
    "card1_card2_addr1": ("card1", "card2", "addr1"),
    "card1_card2_addr1_email": ("card1", "card2", "addr1", "P_emaildomain"),
}
PAST_PROXY = PROXIES["card1_card2_addr1"]
CATEGORIES = (
    "ProductCD", *(f"card{i}" for i in range(1, 7)), "addr1", "addr2",
    "P_emaildomain", "R_emaildomain", *(f"M{i}" for i in range(1, 10)),
)
CORE = (ID, TIME, *PROXIES["card1_card2_addr1_email"])
SEED = 2026
MODEL = {
    "objective": "binary",
    "n_estimators": 400,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 100,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": SEED,
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1,
}


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def unpack(archive: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as package:
        names = package.namelist()
        if any(names.count(name) != 1 for name in FILES):
            raise ValueError("Expected exactly one archive entry for each official CSV")
        for name in FILES:
            with (
                package.open(name) as source,
                NamedTemporaryFile(dir=target, suffix=".part", delete=False) as staged,
            ):
                temp = Path(staged.name)
                try:
                    shutil.copyfileobj(source, staged)
                except BaseException:
                    staged.close()
                    temp.unlink()
                    raise
            destination = target / name
            try:
                if destination.exists():
                    if digest(temp) != digest(destination):
                        raise ValueError(f"Existing original CSV differs: {destination}")
                else:
                    os.link(temp, destination)
            finally:
                temp.unlink()
            print(f"Verified and extracted {name}", flush=True)


def csv_scan(path: Path) -> pl.LazyFrame:
    overrides = {ID: pl.Int64}
    if path.name.endswith("_transaction.csv"):
        with path.open(encoding="utf-8-sig", newline="") as file:
            names = next(csv.reader(file))
        known = {ID: pl.Int64, TIME: pl.Int64, TARGET: pl.Int8}
        known.update(dict.fromkeys(CATEGORIES, pl.String))
        overrides = {name: known.get(name, pl.Float32) for name in names}
    return pl.scan_csv(
        path, infer_schema_length=10_000, schema_overrides=overrides, null_values=["", "NaN"],
    )


def read_core(root: Path, labelled: bool) -> pl.DataFrame:
    split = "train" if labelled else "test"
    cols = [*CORE, TARGET] if labelled else list(CORE)
    frame = csv_scan(root / f"{split}_transaction.csv").select(cols).sort(ID).collect()
    for name in (ID, TIME):
        if frame[name].null_count():
            raise ValueError(f"Missing {name} in {split}")
    if frame[ID].n_unique() != frame.height or frame.height == 0:
        raise ValueError(f"Expected a nonempty, unique transaction spine in {split}")
    if labelled and (
        frame[TARGET].null_count() or set(frame[TARGET].unique().to_list()) != {0, 1}
    ):
        raise ValueError("Expected binary integer labels without missing values")
    return frame


def validation_masks(time: np.ndarray, y: np.ndarray) -> tuple[dict[str, np.ndarray], int]:
    split_index = 4 * len(time) // 5
    cutoff = int(np.partition(time, split_index)[split_index])
    chronological = time >= cutoff
    if any(np.unique(y[side]).size != 2 for side in (chronological, ~chronological)):
        raise ValueError("Each chronological side needs both classes")
    _, random_ids = train_test_split(
        np.arange(len(y)), test_size=int(chronological.sum()), random_state=SEED, stratify=y,
    )
    random = np.zeros(len(y), dtype=bool)
    random[random_ids] = True
    return {"random": random, "chronological": chronological}, cutoff


def proxy_groups(
    reference: pl.DataFrame, query: pl.DataFrame, keys: tuple[str, ...],
) -> dict[str, np.ndarray]:
    lookup = reference.select(keys).drop_nulls().unique().with_columns(pl.lit(True).alias("seen"))
    registered = query.select(keys).join(lookup, on=keys, how="left", maintain_order="left")
    complete = registered.select(pl.all_horizontal(pl.col(keys).is_not_null())).to_series()
    seen = registered["seen"].fill_null(False).to_numpy()
    ok = complete.to_numpy()
    return {"seen": seen, "unseen_complete": ok & ~seen, "incomplete": ~ok}


def prior_counts(frame: pl.DataFrame, keys: tuple[str, ...]) -> pl.Series:
    """Count only rows with fully known keys at a strictly earlier transaction time."""
    buckets = (
        frame.select(*keys, TIME).drop_nulls().group_by(*keys, TIME)
        .agg(pl.len().cast(pl.Int64).alias("events"))
        .sort(*keys, TIME)
        .with_columns((pl.col("events").cum_sum().over(*keys) - pl.col("events")).alias(PRIOR))
    )
    return frame.select(*keys, TIME).join(
        buckets.drop("events"), on=[*keys, TIME], how="left", maintain_order="left",
    )[PRIOR]


def identity_audit(root: Path, split: str, transaction: pl.DataFrame) -> dict:
    frame = csv_scan(root / f"{split}_identity.csv").select(ID).collect()
    if frame[ID].null_count() or frame[ID].n_unique() != frame.height:
        raise ValueError(f"Expected unique identity keys in {split}")
    joined = transaction.select(ID).join(
        frame.with_columns(pl.lit(True).alias("has_identity")),
        on=ID, how="left", maintain_order="left",
    )
    if not joined[ID].equals(transaction[ID]):
        raise ValueError(f"The {split} identity join altered the transaction spine")
    covered = joined["has_identity"].fill_null(False).to_numpy()
    return {
        "identity_rows": frame.height,
        "covered_transactions": int(covered.sum()),
        "orphan_identity_rows": int(frame.height - covered.sum()),
        "coverage": float(covered.mean()),
        "covered_mask": covered,
    }


def split_profile(frame: pl.DataFrame) -> dict:
    data = {
        "rows": frame.height,
        "min_relative_seconds": int(frame[TIME].min()),
        "max_relative_seconds": int(frame[TIME].max()),
    }
    if TARGET in frame:
        data.update(positives=int(frame[TARGET].sum()), fraud_rate=float(frame[TARGET].mean()))
    return data


def group_metrics(y: np.ndarray, p: np.ndarray | None) -> dict:
    row = {"rows": len(y), "positives": int(y.sum())}
    if len(y):
        row["positive_rate"] = float(y.mean())
    if p is not None and np.unique(y).size == 2:
        row["roc_auc"] = float(roc_auc_score(y, p))
        row["average_precision"] = float(average_precision_score(y, p))
    return row


def aligned_transactions(root: Path, spine: pl.DataFrame) -> pl.DataFrame:
    raw = csv_scan(root / "train_transaction.csv")
    schema = raw.collect_schema()
    names = [c for c in schema if c not in (ID, TIME, TARGET)]
    test_names = [
        c for c in csv_scan(root / "test_transaction.csv").collect_schema() if c not in (ID, TIME)
    ]
    if names != test_names:
        raise ValueError("Train and test feature names or ordering differ")
    strings = [name for name in names if not schema[name].is_numeric()]
    if set(strings) - set(CATEGORIES):
        raise ValueError(f"Unexpected string columns: {sorted(set(strings) - set(CATEGORIES))}")
    expressions = [
        pl.col(c) if c in CATEGORIES
        else pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c)
        for c in names
    ]
    data = raw.select(ID, *expressions).sort(ID).collect()
    if not data[ID].equals(spine[ID]):
        raise ValueError("Feature matrix does not match the labelled transaction spine")
    return data.drop(ID)


def encode(
    data: pl.DataFrame, validation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[int], dict]:
    """Encode each category using values present only on this split's training side."""
    categorical = [i for i, name in enumerate(data.columns) if name in CATEGORIES]
    x = np.empty((data.height, data.width), dtype=np.float32, order="F")
    unknown = {}
    for i, (name, column) in enumerate(data.to_dict(as_series=True).items()):
        if name in CATEGORIES:
            reference = column.filter(pl.Series(~validation)).drop_nulls().unique().sort()
            code = column.replace_strict(
                reference, range(len(reference)), default=None, return_dtype=pl.Float32,
            )
            unknown[name] = int(
                (column.is_not_null() & code.is_null()).filter(pl.Series(validation)).sum()
            )
            x[:, i] = code.to_numpy()
        else:
            x[:, i] = column.to_numpy()
    return x[~validation], x[validation], categorical, unknown


def fit_scores(
    reference: np.ndarray, query: np.ndarray, y: np.ndarray, names: list[str],
    categories: list[int], model: dict, path: Path,
) -> np.ndarray:
    print(
        f"Fitting {path.stem}: {len(reference):,} training, {len(query):,} validation",
        flush=True,
    )
    estimator = lgb.LGBMClassifier(**model)
    estimator.fit(reference, y, feature_name=names, categorical_feature=categories)
    probability = estimator.booster_.predict(query, num_threads=model["n_jobs"])
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("Invalid probabilities")
    estimator.booster_.save_model(str(path))
    saved = lgb.Booster(model_file=str(path))
    if not np.array_equal(saved.predict(query, num_threads=model["n_jobs"]), probability):
        raise ValueError("Saved booster did not reproduce the validation predictions")
    return probability


def audit(root: Path, directory: Path) -> tuple:
    inventory = {
        name: {"bytes": (root / name).stat().st_size, "sha256": digest(root / name)}
        for name in FILES
    }
    train = read_core(root, labelled=True)
    test = read_core(root, labelled=False)
    sample = csv_scan(root / "sample_submission.csv").select(ID).collect()
    if (
        not sample.sort(ID)[ID].equals(test[ID])
        or train.select(ID).join(test.select(ID), on=ID, how="semi").height
    ):
        raise ValueError("Official submission IDs or train/test separation differ")
    if TARGET in csv_scan(root / "test_transaction.csv").collect_schema():
        raise ValueError("Unexpected label in the official test transaction file")
    y = train[TARGET].to_numpy()
    masks, cutoff = validation_masks(train[TIME].to_numpy(), y)
    assignments = train.select(ID).with_columns(
        *(pl.Series(f"{name}_validation", mask) for name, mask in masks.items())
    )
    assignments.write_parquet(directory / "splits.parquet")
    identity = {name: identity_audit(root, name, df)
                for name, df in (("train", train), ("test", test))}
    train_identity = identity["train"].pop("covered_mask")
    identity["test"].pop("covered_mask")
    profiles = {}
    masks_by_proxy = {}
    print(f"Auditing {train.height:,} train and {test.height:,} official test rows", flush=True)
    for name, mask in masks.items():
        fit = train.filter(pl.Series(~mask))
        val = train.filter(pl.Series(mask))
        groups = {proxy: proxy_groups(fit, val, cols) for proxy, cols in PROXIES.items()}
        masks_by_proxy[name] = groups
        profiles[name] = {
            "fit": split_profile(fit),
            "validation": split_profile(val),
            "validation_identity_rate": float(train_identity[mask].mean()),
            "proxy_validation": {
                proxy: {key: group_metrics(y[mask][sel], None) for key, sel in subsets.items()}
                for proxy, subsets in groups.items()
            },
        }
    test_repeats = {
        name: {key: int(sel.sum()) for key, sel in proxy_groups(train, test, cols).items()}
        for name, cols in PROXIES.items()
    }
    stats = {
        "competition": "ieee-fraud-detection",
        "data_files": inventory,
        "train": split_profile(train),
        "official_test": split_profile(test),
        "train_end_to_test_start_seconds": int(test[TIME].min() - train[TIME].max()),
        "official_test_proxy_vs_all_train": test_repeats,
        "identity": identity,
        "chronological_cutoff_relative_seconds": cutoff,
        "split_sha256": digest(directory / "splits.parquet"),
        "split_seed": SEED,
        "splits": profiles,
    }
    (directory / "audit.json").write_text(json.dumps(stats, indent=2, allow_nan=False), "utf-8")
    return train, y, masks, masks_by_proxy, stats


def run(root: Path, directory: Path, threads: int, audit_only: bool) -> None:
    train, y, masks, masks_by_proxy, report = audit(root, directory)
    print(f"Saved split and coverage audit: {directory / 'audit.json'}", flush=True)
    if audit_only:
        return

    frame = aligned_transactions(root, train)
    history = prior_counts(train, PAST_PROXY).cast(pl.Float32)
    model = {**MODEL, "n_jobs": threads}
    scores = {}
    for scenario, mask in masks.items():
        reference, query, categories, unknown = encode(frame, mask)
        variants = {"E001_transaction": None}
        if scenario == "chronological":
            variants["E002_prior_count"] = history.to_numpy()
        scores[scenario] = {}
        names = frame.columns
        ids = train[ID].filter(pl.Series(mask))
        predictions = pl.DataFrame({ID: ids, TARGET: y[mask]})
        for arm, extra in variants.items():
            feature_names = names
            a, b = reference, query
            if extra is not None:
                a = np.column_stack((a, extra[~mask]))
                b = np.column_stack((b, extra[mask]))
                feature_names = [*names, PRIOR]
            prediction = fit_scores(
                a, b, y[~mask], feature_names, categories, model,
                directory / f"{scenario}-{arm}.txt",
            )
            predictions = predictions.with_columns(pl.Series(arm, prediction))
            scores[scenario][arm] = {
                **group_metrics(y[mask], prediction),
                "features": feature_names,
                "validation_unseen_categories": unknown,
                "by_proxy": {
                    proxy: {k: group_metrics(y[mask][v], prediction[v]) for k, v in groups.items()}
                    for proxy, groups in masks_by_proxy[scenario].items()
                },
            }
            print(
                f"{scenario}/{arm}: AUC {scores[scenario][arm]['roc_auc']:.6f}, "
                f"AP {scores[scenario][arm]['average_precision']:.6f}",
                flush=True,
            )
            del a, b
        predictions.write_parquet(directory / f"{scenario}-predictions.parquet")
        del reference, query
    r = scores["random"]["E001_transaction"]
    t = scores["chronological"]["E001_transaction"]
    h = scores["chronological"]["E002_prior_count"]
    history_val = history.filter(pl.Series(masks["chronological"]))
    report.update({
        "status": "DEVELOPMENT_BASELINES_COMPLETE",
        "versions": {
            name: version(name) for name in ("numpy", "polars", "scikit-learn", "lightgbm")
        },
        "implementation_sha256": digest(Path(__file__)),
        "model": model,
        "models": scores,
        "chronological_minus_random_auc_descriptive": t["roc_auc"] - r["roc_auc"],
        "prior_count_minus_chronological_base_auc_matched": h["roc_auc"] - t["roc_auc"],
        "chronological_prior_count_nonmissing": len(history_val) - history_val.null_count(),
        "chronological_prior_count_positive": int((history_val > 0).sum()),
        "prediction_sha256": {
            name: digest(directory / f"{name}-predictions.parquet") for name in masks
        },
    })
    (directory / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), "utf-8")
    print(f"Saved first-round report: {directory / 'report.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--unpack", type=Path, metavar="OFFICIAL_ZIP")
    mode.add_argument("--audit-only", action="store_true")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least one")
    if args.unpack is not None:
        unpack(args.unpack, args.data)
        return
    missing = [name for name in FILES if not (args.data / name).is_file()]
    if missing:
        parser.error(f"Missing official files under {args.data}: {', '.join(missing)}")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    directory = Path("artifacts/experiments") / f"first-baselines-{stamp}"
    directory.mkdir(parents=True, exist_ok=False)
    run(args.data, directory, args.threads, args.audit_only)


if __name__ == "__main__":
    main()
