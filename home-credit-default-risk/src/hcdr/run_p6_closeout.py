"""Refit the four frozen closeout candidates and verify their submission files."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from hcdr.data_audit import sha256_file
from hcdr.relational_audit import scan
from hcdr.run_artifacts import publish_once
from hcdr.run_closeout_checks import ALT_FIELDS, E039, MODEL_FIELDS, POS_FIELDS, snapshot_summary
from hcdr.run_domain_sensitivity import CURRENT, FULL, FULL_MANIFEST_SHA
from hcdr.run_installment_recency import AUDIT, DATA, FREEZE, MANIFEST, RUNS
from hcdr.run_p3a import verify_reference
from hcdr.run_p4 import reference
from hcdr.run_p6 import ID, TARGET, fit_arm, read_json, verify
from hcdr.run_p6_approval import DEVELOPMENT, DEVELOPMENT_SHA
from hcdr.run_pos_obligations import pos_features

ARMS = tuple(MODEL_FIELDS)
EXTRA = (*POS_FIELDS[:4], *ALT_FIELDS)
DEVELOPMENT_REPORT = AUDIT / "closeout_checks_20261129T030512963012Z.json"
DEVELOPMENT_REPORT_SHA = "f1414599bc437148105f80a6731c4d2737d11e210aebef1a840f1a9c63bce8f8"
E039_DIR = RUNS / "P6-E039-20261128T193914186921Z"
E039_SCORE = AUDIT / "p6_e039_three_model_kaggle_scores_20261128T193914186921Z.json"
PREFIX = "P6-closeout-"


def check_prepared(directory: Path, metadata: dict) -> None:
    if (
        metadata["runner_sha256"] != sha256_file(Path(__file__))
        or metadata["development_report_sha256"] != DEVELOPMENT_REPORT_SHA
        or metadata["lightgbm_library_sha256"] != sha256_file(Path(lgb.basic._LIB._name))
        or sha256_file(directory / "train_inputs.npy") != metadata["train_inputs_sha256"]
        or sha256_file(directory / "labels.npy") != metadata["labels_sha256"]
    ):
        raise ValueError("Frozen closeout training files or runtime differ")
    for name, digest in metadata["inference_artifact_sha256"].items():
        if sha256_file(directory / name) != digest:
            raise ValueError(f"Frozen closeout inference file differs: {name}")


def prepare(directory: Path) -> dict:
    p2 = verify_reference(DATA, MANIFEST, AUDIT / "p2_baseline_summary.json", FREEZE)
    closeout = reference(DEVELOPMENT_REPORT, DEVELOPMENT_REPORT_SHA)
    control = reference(DEVELOPMENT, DEVELOPMENT_SHA)["inputs"]
    inputs = closeout["inputs"]
    library = sha256_file(Path(lgb.basic._LIB._name))
    if (
        closeout["status"] != "CLOSEOUT_DEVELOPMENT_CHECKS_COMPLETE"
        or inputs["freeze"] != p2["freeze"]
        or inputs["arm_fields"] != {arm: list(fields) for arm, fields in MODEL_FIELDS.items()}
        or inputs["implementation_sha256"] != sha256_file(
            Path("src/hcdr/run_closeout_checks.py")
        )
        or sha256_file(FULL / "prepared.json") != FULL_MANIFEST_SHA
        or library != control["lightgbm_library_sha256"]
    ):
        raise ValueError("Closeout candidates or historical CPU runtime differ")

    base = read_json(FULL / "prepared.json")
    if base["model_config"] != inputs["model_config"]:
        raise ValueError("Final fit does not match the frozen development configuration")
    verify(FULL, (CURRENT,))
    old_pos = read_json(E039_DIR / "prepared.json")
    scored = read_json(E039_SCORE)["submissions"][E039]
    if sha256_file(E039_DIR / "run.json") != scored["run_manifest_sha256"] or (
        read_json(E039_DIR / "run.json")["prepared_sha256"]
        != sha256_file(E039_DIR / "prepared.json")
    ):
        raise ValueError("E039 comparator manifest differs")
    if verify(E039_DIR, (E039,))[E039]["csv_sha256"] != scored["csv_sha256"]:
        raise ValueError("E039 comparator differs from the scored file")
    if old_pos["fields"] != [*base["fields"], *POS_FIELDS[:4]]:
        raise ValueError("Historical E039 feature order differs")

    train = scan(DATA, "application_train.csv").select(ID, TARGET).sort(ID).collect()
    test = scan(DATA, "application_test.csv").select(ID).sort(ID).collect()
    sample = scan(DATA, "sample_submission.csv").select(ID).collect()[ID]
    ids = pl.DataFrame({"test_id": test[ID], "sample_id": sample})
    labels = train[TARGET].to_numpy().astype(np.int8)
    if (
        not ids.equals(pl.read_parquet(FULL / "ids.parquet"))
        or (len(labels), int(labels.sum()), len(sample)) != (307511, 24825, 48744)
        or set(labels) != {0, 1}
    ):
        raise ValueError("Full labelled or official test population changed")

    print("Reconstructing the frozen POS features and month peaks", flush=True)
    spine = pl.concat([train.select(ID), test])
    latest = pos_features(DATA, spine).select(ID, *POS_FIELDS[:4])
    monthly = snapshot_summary(DATA, spine, pos=True).select(ID, *ALT_FIELDS)
    if not latest[ID].equals(spine[ID]) or not monthly[ID].equals(spine[ID]):
        raise ValueError("Full population POS feature order differs")
    extra = latest.hstack(monthly.drop(ID))
    frozen_path = Path(closeout["oof_path"]).with_name("features.parquet")
    if sha256_file(frozen_path) != inputs["features_sha256"]:
        raise ValueError("Closeout development feature snapshot differs")
    frozen = pl.read_parquet(frozen_path, columns=[ID, *EXTRA])
    reconstructed = frozen.select(ID).join(extra, on=ID, how="left", maintain_order="left")
    if not frozen.equals(reconstructed):
        raise ValueError("Candidate features failed exact development row reconstruction")

    matrix = extra.select(EXTRA).to_numpy()
    for split, start, stop in (("train", 0, train.height), ("test", train.height, spine.height)):
        name = f"{split}_inputs.npy"
        parent = FULL / name
        history = E039_DIR / name
        sha_field = (
            (base["train_inputs_sha256"], old_pos["train_inputs_sha256"]) if split == "train"
            else (
                base["inference_artifact_sha256"][name],
                old_pos["inference_artifact_sha256"][name],
            )
        )
        if (sha256_file(parent), sha256_file(history)) != sha_field:
            raise ValueError(f"Historical {split} inputs changed")
        original = np.load(parent, mmap_mode="r")
        comparable = np.load(history, mmap_mode="r")
        features = matrix[start:stop].astype(original.dtype)
        if not np.array_equal(matrix[start:stop], features, equal_nan=True):
            raise ValueError(f"Unexpected numeric precision loss in {split} feature storage")
        rebuilt = np.column_stack((original, features))
        if not np.array_equal(rebuilt[:, :len(old_pos["fields"])], comparable, equal_nan=True):
            raise ValueError(f"Historical E039 {split} matrix did not reconstruct")
        np.save(directory / name, rebuilt)
    ids.write_parquet(directory / "ids.parquet")
    np.save(directory / "labels.npy", labels)

    metadata = {
        "model_config": base["model_config"],
        "data_version": p2["freeze"]["data_version"],
        "training_rows": len(labels),
        "positive": int(labels.sum()),
        "test_rows": len(sample),
        "fields": [*base["fields"], *EXTRA],
        "arm_fields": {arm: [*base["fields"], *fields] for arm, fields in MODEL_FIELDS.items()},
        "category_indices": base["category_indices"],
        "e030_prepared_sha256": FULL_MANIFEST_SHA,
        "e039_run_sha256": scored["run_manifest_sha256"],
        "development_report_sha256": DEVELOPMENT_REPORT_SHA,
        "development_rows_reconstructed": frozen.height,
        "lightgbm_library_sha256": library,
        "runner_sha256": sha256_file(Path(__file__)),
        "inference_artifact_sha256": {
            name: sha256_file(directory / name) for name in ("ids.parquet", "test_inputs.npy")
        },
        "train_inputs_sha256": sha256_file(directory / "train_inputs.npy"),
        "labels_sha256": sha256_file(directory / "labels.npy"),
    }
    publish_once(directory / "prepared.json", json.dumps(metadata, indent=2, allow_nan=False))
    return metadata


def fit_unless_complete(arm: str, *, directory: Path, metadata: dict) -> None:
    if all((directory / f"{arm}.{ext}").exists() for ext in ("txt", "csv")):
        verify(directory, (arm,))
    else:
        fit_arm(arm, run_dir=directory, metadata=metadata, labels=np.load(directory / "labels.npy"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify", type=Path, metavar="RUN_DIR")
    group.add_argument("--resume", type=Path, metavar="RUN_DIR")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    if args.verify is not None:
        verify(args.verify, ARMS)
        return
    if args.resume is None:
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        directory = RUNS / f"{PREFIX}{run_id}"
        directory.mkdir(parents=True, exist_ok=False)
    else:
        directory = args.resume
        if not directory.is_dir() or not directory.name.startswith(PREFIX):
            parser.error("--resume requires a P6 closeout run directory")
        run_id = directory.name.removeprefix(PREFIX)

    print(f"Closeout full-fit run: {directory}", flush=True)
    path = directory / "prepared.json"
    metadata = read_json(path) if path.exists() else prepare(directory)
    check_prepared(directory, metadata)
    work = partial(fit_unless_complete, directory=directory, metadata=metadata)
    if args.workers == 1:
        for arm in ARMS:
            work(arm)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(work, ARMS))
    report = {
        "status": "SUBMISSION_FILES_VERIFIED",
        "run_id": run_id,
        "prepared_sha256": sha256_file(path),
        "submission_files": verify(directory, ARMS),
    }
    receipt = directory / "run.json"
    publish_once(receipt, json.dumps(report, indent=2, allow_nan=False))
    if read_json(receipt) != report:
        raise ValueError("Existing closeout submission receipt differs")
    print(f"All four submission files verified: {receipt}", flush=True)


if __name__ == "__main__":
    main()
