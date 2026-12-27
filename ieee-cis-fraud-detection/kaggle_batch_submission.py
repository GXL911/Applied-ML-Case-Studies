"""Build the frozen E014 and E017 late-submission files from official inputs."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from baseline import (
    CATEGORIES,
    ID,
    TARGET,
    TIME,
    aligned_transactions,
    csv_scan,
    digest,
    encode,
    fit_scores,
    read_core,
)
from parallel_experiments import UID_KEYS
from proxy_behavior_experiment import FEATURES, entity_statistics, feature_labels
from rolling_validation import DAY, GAP, frozen_setup, read_json, save_json

ARMS = {"e014": UID_KEYS, "e017": (*UID_KEYS, "ProductCD")}
LOCAL_STUDY = Path("reports/proxy_train_context_results.json")


def read_test_features(data: Path, spine: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    raw = csv_scan(data / "test_transaction.csv")
    schema = raw.collect_schema()
    if columns != [c for c in schema if c not in (ID, TIME)]:
        raise ValueError("Test transaction feature schema differs from training")
    expr = [pl.col(c) if c in CATEGORIES else
            pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c) for c in columns]
    matrix = raw.select(ID, *expr).sort(ID).collect()
    if not matrix[ID].equals(spine[ID]):
        raise ValueError("Features do not match the test transaction spine")
    return matrix.drop(ID)


def make_submission(template: pl.DataFrame, test_ids: pl.Series, predictions: np.ndarray) -> pl.DataFrame:
    if (template.columns != [ID, TARGET] or template.height != len(test_ids)
            or len(predictions) != len(test_ids) or template[ID].null_count()
            or template[ID].n_unique() != template.height or test_ids.null_count()
            or test_ids.n_unique() != len(test_ids)):
        raise ValueError("Expected one prediction for each unique template ID")
    if not np.isfinite(predictions).all() or np.any((predictions < 0) | (predictions > 1)):
        raise ValueError("Expected finite probabilities in [0, 1]")
    result = template.select(ID).join(pl.DataFrame({ID: test_ids, TARGET: predictions}),
                                     on=ID, validate="1:1", how="left", maintain_order="left")
    if not result[ID].equals(template[ID]) or result[TARGET].null_count():
        raise ValueError("Prediction IDs do not exactly match the official template")
    return result


def make_arm(
    out: Path, arm: str, fit: np.ndarray, query: np.ndarray, y: np.ndarray, fields: list[str],
    categories: list[int], config: dict, manifest_sha: str, template: pl.DataFrame, test_ids: pl.Series,
) -> dict:
    path = out / f"{arm}.csv"
    model = out / f"{arm}.txt"
    receipt = out / f"{arm}.json"
    if receipt.exists():
        old = read_json(receipt)
        if (old["manifest_sha256"] != manifest_sha or old["csv_sha256"] != digest(path)
                or old["model_sha256"] != digest(model)):
            raise ValueError(f"The checkpoint changed for {arm}")
        return old
    p = fit_scores(fit, query, y, fields, categories, config, model)
    output = make_submission(template, test_ids, p)
    if output[TARGET].n_unique() < 2:
        raise ValueError("Degenerate predictions cannot be submitted")
    temp = path.with_suffix(".tmp")
    output.write_csv(temp)
    replay = pl.read_csv(temp, schema_overrides={ID: pl.Int64, TARGET: pl.Float64})
    if not replay.equals(output):
        raise ValueError(f"CSV round-trip differs for {arm}")
    temp.replace(path)
    result = {"manifest_sha256": manifest_sha, "csv": path.as_posix(), "csv_sha256": digest(path),
              "model_sha256": digest(model), "rows": replay.height, "columns": replay.columns,
              "minimum": float(p.min()), "maximum": float(p.max()), "distinct_scores": int(replay[TARGET].n_unique())}
    save_json(receipt, result)
    print(f"Validated {path} ({result['rows']:,} rows)", flush=True)
    return result


def build(data: Path, out: Path) -> None:
    previous, files = frozen_setup(data)
    local = read_json(LOCAL_STUDY)
    if local["status"] != "PROXY_TRAIN_CONTEXT_COMPLETE" or local["manifest"]["model"] != previous["model"]:
        raise ValueError("Expected the frozen full-batch candidate definitions")
    train = read_core(data, labelled=True)
    test = read_core(data, labelled=False)
    gap = int(test[TIME].min() - train[TIME].max())
    if gap != GAP or train[ID].is_in(test[ID].implode()).any():
        raise ValueError("The official train and test time or ID boundary changed")
    template = pl.read_csv(data / "sample_submission.csv", schema_overrides={ID: pl.Int64, TARGET: pl.Float64})
    base = aligned_transactions(data, train)
    if base.width != 391:
        raise ValueError("The official E001 fields differ")
    base = pl.concat([base, read_test_features(data, test, base.columns)], how="vertical", rechunk=False)
    stream = pl.concat([part.select(ID, TIME, "card1", "addr1") for part in (train, test)], how="vertical")
    stream = stream.hstack(base.select("D1", "TransactionAmt", "C13", "ProductCD")).with_columns(
        (pl.col(TIME) / DAY - pl.col("D1").cast(pl.Float64)).floor().cast(pl.Int32).alias(UID_KEYS[-1]),
    )
    is_test = np.arange(base.height) >= train.height
    fields = [*base.columns, *FEATURES]
    X, V, cats, unknown = encode(base, is_test)
    del base
    config = {"driver_sha256": digest(Path(__file__)), "local_study_sha256": digest(LOCAL_STUDY),
              "data_files": files, "model": previous["model"], "versions": previous["versions"],
              "related_source_hashes": {n: digest(Path(n)) for n in (
                  "baseline.py", "proxy_behavior_experiment.py", "parallel_experiments.py",
                  "rolling_validation.py",
              )},
              "train_rows": train.height, "train_positives": int(train[TARGET].sum()),
              "test_rows": test.height, "train_to_test_gap_seconds": gap, "features": fields,
              "arms": {arm: list(keys) for arm, keys in ARMS.items()},
              "test_unseen_categories": unknown}
    path = out / "manifest.json"
    save_json(path, config)
    manifest_sha = digest(path)
    arms = {}
    for arm, keys in ARMS.items():
        batch = entity_statistics(stream, keys)
        if not batch[ID].equals(stream[ID]):
            raise ValueError("Proxy features changed the train/test order")
        extra = batch.select(feature_labels("batch")).to_numpy()
        arms[arm] = make_arm(
            out, arm, np.column_stack((X, extra[~is_test])), np.column_stack((V, extra[is_test])),
            train[TARGET].to_numpy(), fields, cats, previous["model"], manifest_sha, template, test[ID],
        )
    if arms["e014"]["csv_sha256"] == arms["e017"]["csv_sha256"]:
        raise ValueError("Two distinct candidates yielded identical submission files")
    save_json(out / "report.json", {"status": "READY_FOR_KAGGLE", "run_directory": out.as_posix(),
                                     "manifest": config, "manifest_sha256": manifest_sha, "arms": arms})
    print(f"Saved {out / 'report.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.resume:
        out = args.resume
        if not out.is_dir() or not out.name.startswith("kaggle-batch-"):
            parser.error("--resume expects an existing kaggle-batch directory")
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        out = Path("artifacts/experiments") / f"kaggle-batch-{stamp}"
        out.mkdir(parents=True, exist_ok=False)
    print(f"Kaggle batch run: {out}", flush=True)
    build(args.data, out)


if __name__ == "__main__":
    main()
