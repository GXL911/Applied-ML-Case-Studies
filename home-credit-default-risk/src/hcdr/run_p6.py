"""Refit the frozen Home Credit candidates and verify their Kaggle CSVs."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import version
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from hcdr.data_audit import sha256_file
from hcdr.relational_audit import scan
from hcdr.run_artifacts import publish_once
from hcdr.run_installment_recency import (
    ARMS,
    LATEST,
    ORDER_FIELDS,
    ORDERED,
    RECORD_LIMIT,
    WINDOW,
    installment_blocks,
    latest_records,
    ordered_features,
)
from hcdr.run_p3a import verify_reference
from hcdr.run_p4 import CONTROL, P3C_HASH, build_e015, reference
from hcdr.temporal_features import behavior_inputs

DATA = Path("data/raw/original")
AUDIT = Path("reports/audits")
FREEZE = Path("artifacts/validation")
EXPERIMENT = AUDIT / "installment_recency_20261128T092011144559Z.json"
ID = "SK_ID_CURR"
TARGET = "TARGET"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def submission_frame(ids: pl.Series, sample: pl.Series, scores: np.ndarray) -> pl.DataFrame:
    if (
        len(ids) != len(sample) or len(scores) != len(ids) or scores.ndim != 1
        or ids.null_count() or ids.n_unique() != len(ids)
        or sample.null_count() or sample.n_unique() != len(sample)
    ):
        raise ValueError("Invalid test population or score shape")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Invalid test probabilities")
    predictions = pl.DataFrame({ID: ids, TARGET: scores})
    result = pl.DataFrame({ID: sample}).join(predictions, on=ID, how="left", maintain_order="left")
    if not result[ID].equals(sample) or result[TARGET].null_count():
        raise ValueError("Test predictions do not align with the official submission IDs")
    return result


def frozen_inputs() -> tuple[dict, dict, dict]:
    p2 = verify_reference(DATA, Path("data/manifest.local.yaml"),
                          AUDIT / "p2_baseline_summary.json", FREEZE)
    p3c = reference(AUDIT / "p3c_temporal_summary.json", P3C_HASH)
    if p2["freeze"] != p3c["freeze"]:
        raise ValueError("Development folds differ between P2 and P3C")
    receipt = read_json(FREEZE / "p5_holdout_access.json")
    p5_path = AUDIT / f"p5_holdout_summary_{receipt['run_id']}.json"
    p5 = read_json(p5_path)
    if (
        p5["status"] != "LOCKED_HOLDOUT_EVALUATED" or p5["selected"] != CONTROL
        or p5["prepared_sha256"] != receipt["prepared_sha256"]
        or p5["protocol_sha256"] != receipt["protocol_sha256"]
    ):
        raise ValueError("Expected the recorded P5 decision retaining E015")
    trial = read_json(EXPERIMENT)
    library_hash = sha256_file(Path(lgb.basic._LIB._name))
    if (
        trial["status"] != "DEVELOPMENT_COMPARISON_COMPLETE"
        or trial["freeze"] != p3c["freeze"] or trial["model_config"] != p3c["model_config"]
        or trial["historical_p3c_report_sha256"] != P3C_HASH
        or set(trial["feature_count"]) != set(ARMS)
        or library_hash != trial["lightgbm_library_sha256"]
    ):
        raise ValueError("Installment experiment and full-fit inputs differ")
    for name, digest in trial["implementation_sha256"].items():
        if sha256_file(Path("src/hcdr") / name) != digest:
            raise ValueError(f"Feature source differs from the completed experiment: {name}")
    versions = {name: version("scikit-learn" if name == "sklearn" else name)
                for name in p3c["versions"]}
    if versions != trial["versions"]:
        raise ValueError("Package versions differ from the completed experiment")
    lineage = {
        "data_version": p2["freeze"]["data_version"],
        "p3c_report_sha256": P3C_HASH,
        "p5_report_sha256": sha256_file(p5_path),
        "installment_report_sha256": sha256_file(EXPERIMENT),
        "lightgbm_library_sha256": library_hash,
        "versions": versions,
        "model_config": p3c["model_config"],
    }
    return p2, trial, lineage


def prepare(run_dir: Path) -> tuple[dict, np.ndarray]:
    p2, trial, lineage = frozen_inputs()
    names = p2["features"]
    train = scan(DATA, "application_train.csv").sort(ID).collect(engine="streaming")
    test = scan(DATA, "application_test.csv").sort(ID).collect(engine="streaming")
    sample = scan(DATA, "sample_submission.csv").select(ID).collect()[ID]
    if (
        set(train.columns) != {ID, TARGET, *names} or set(test.columns) != {ID, *names}
        or any(train.schema[name] != test.schema[name] for name in [ID, *names])
    ):
        raise ValueError("Training and test application schemas differ")
    labels = train[TARGET].to_numpy()
    if labels.size != 307511 or set(labels) != {0, 1} or int(labels.sum()) != 24825:
        raise ValueError("Unexpected labelled population")
    if sample.len() != 48744:
        raise ValueError("Unexpected official sample size")
    submission_frame(test[ID], sample, np.zeros(test.height))
    frame = pl.concat([train.select(ID, *names), test.select(ID, *names)])
    print("Building E015 and installment features across all train and test applications",
          flush=True)
    design = build_e015(DATA, frame, names)
    spine = frame.select(ID)
    stream = next(records for name, _, _, records in behavior_inputs(DATA, spine)
                  if name == "INST")
    blocks = installment_blocks(stream, spine)
    ordered = ordered_features(latest_records(stream, RECORD_LIMIT), spine)
    extras = [blocks[WINDOW][0], blocks[LATEST][0], ordered]
    if any(not table[ID].equals(spine[ID]) for table in extras):
        raise ValueError("Installment features changed application alignment")
    more = [table.drop(ID) for table in extras]
    fields = design.fields + [name for table in more for name in table.columns]
    arm_fields = {
        CONTROL: design.fields,
        WINDOW: design.fields + more[0].columns,
        LATEST: design.fields + more[1].columns,
        ORDERED: design.fields + more[1].columns + list(ORDER_FIELDS),
    }
    if len(fields) != len(set(fields)) or (
        {arm: len(cols) for arm, cols in arm_fields.items()} != trial["feature_count"]
    ):
        raise ValueError("Full-fit feature counts differ from the matched experiment")
    tr = np.arange(train.height)
    te = np.arange(train.height, frame.height)
    xt, xv = design.encode(tr, te)
    for suffix, matrix, rows in (("train", xt, tr), ("test", xv, te)):
        inputs = np.column_stack((matrix, *(t[rows].to_numpy() for t in more)))
        np.save(run_dir / f"{suffix}_inputs.npy", inputs.astype(np.float32, copy=False))
    pl.DataFrame({"test_id": test[ID], "sample_id": sample}).write_parquet(run_dir / "ids.parquet")
    vocab = {
        design.fields[idx]: sorted({value for value in column[:train.height] if value is not None})
        for idx, column in zip(design.category_indices, design.raw_categories, strict=True)
    }
    metadata = {
        **lineage,
        "run_id": run_dir.name.removeprefix("P6-"),
        "training_rows": train.height,
        "positive": int(labels.sum()),
        "test_rows": test.height,
        "fields": fields,
        "arm_fields": arm_fields,
        "category_indices": design.category_indices,
        "training_category_vocabulary": vocab,
        "inference_artifact_sha256": {
            name: sha256_file(run_dir / name) for name in ("ids.parquet", "test_inputs.npy")
        },
    }
    publish_once(run_dir / "prepared.json", json.dumps(metadata, indent=2, allow_nan=False))
    return metadata, labels.astype(np.int8)


def arm_indices(metadata: dict, arm: str) -> list[int]:
    return [metadata["fields"].index(name) for name in metadata["arm_fields"][arm]]


def score_saved(run_dir: Path, metadata: dict, arm: str) -> pl.DataFrame:
    ids = pl.read_parquet(run_dir / "ids.parquet")
    booster = lgb.Booster(model_file=str(run_dir / f"{arm}.txt"))
    if booster.feature_name() != metadata["arm_fields"][arm]:
        raise ValueError("Saved booster feature ordering differs from the manifest")
    inputs = np.load(run_dir / "test_inputs.npy", mmap_mode="r")
    scores = booster.predict(inputs[:, arm_indices(metadata, arm)], num_threads=4)
    return submission_frame(ids["test_id"], ids["sample_id"], scores)


def fit_arm(arm: str, *, run_dir: Path, metadata: dict, labels: np.ndarray) -> None:
    print(f"Fitting {arm} on {labels.size:,} labelled applications", flush=True)
    train = np.load(run_dir / "train_inputs.npy", mmap_mode="r")
    indices = arm_indices(metadata, arm)
    learner = lgb.LGBMClassifier(**metadata["model_config"])
    learner.fit(train[:, indices], labels, feature_name=metadata["arm_fields"][arm],
                categorical_feature=metadata["category_indices"])
    learner.booster_.save_model(str(run_dir / f"{arm}.txt"))
    submission = score_saved(run_dir, metadata, arm)
    submission.write_csv(run_dir / f"{arm}.csv")
    print(f"Saved {arm} model and {submission.height:,} predictions", flush=True)


def verify(run_dir: Path, arms: tuple[str, ...] = ARMS) -> dict:
    metadata = read_json(run_dir / "prepared.json")
    for name, digest in metadata["inference_artifact_sha256"].items():
        if sha256_file(run_dir / name) != digest:
            raise ValueError(f"Inference artifact changed: {name}")
    result = {}
    for arm in arms:
        path = run_dir / f"{arm}.csv"
        replay = score_saved(run_dir, metadata, arm)
        observed = pl.read_csv(path, schema_overrides={TARGET: pl.Float64})
        if not observed.equals(replay) or observed.height != metadata["test_rows"]:
            raise ValueError(f"Submission did not reproduce from saved model: {arm}")
        result[arm] = {
            "rows": observed.height,
            "csv_sha256": sha256_file(path),
            "model_sha256": sha256_file(run_dir / f"{arm}.txt"),
        }
        print(f"Verified {arm}: {observed.height:,} IDs and exact CSV replay", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 4), default=1)
    parser.add_argument("--verify", type=Path, metavar="RUN_DIR")
    args = parser.parse_args()
    if args.verify is not None:
        verify(args.verify)
        return
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = Path("artifacts/experiments") / f"P6-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f"P6 run: {run_dir}", flush=True)
    metadata, labels = prepare(run_dir)
    fit = partial(fit_arm, run_dir=run_dir, metadata=metadata, labels=labels)
    if args.workers == 1:
        for arm in ARMS:
            fit(arm)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(fit, ARMS))
    result = verify(run_dir)
    publish_once(run_dir / "run.json", json.dumps({
        "status": "SUBMISSION_FILES_VERIFIED",
        "run_id": run_id,
        "selected_p5_candidate": CONTROL,
        "prepared_sha256": sha256_file(run_dir / "prepared.json"),
        "submission_files": result,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
