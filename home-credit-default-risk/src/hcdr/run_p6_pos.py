"""Prepare the frozen E039 remaining-installment candidate for external scoring."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from hcdr.data_audit import sha256_file
from hcdr.relational_audit import scan
from hcdr.run_artifacts import publish_once
from hcdr.run_domain_sensitivity import CURRENT, FULL, FULL_MANIFEST_SHA
from hcdr.run_installment_recency import AUDIT, DATA, FREEZE, MANIFEST, RUNS
from hcdr.run_p3a import verify_reference
from hcdr.run_p4 import reference
from hcdr.run_p6 import ID, TARGET, fit_arm, read_json, verify
from hcdr.run_p6_approval import DEVELOPMENT, DEVELOPMENT_SHA
from hcdr.run_pos_obligations import ARMS, FIELDS, SPEC, pos_features

ARM = ARMS[1]
REPORT = AUDIT / "pos_obligations_20261128T193511692950Z.json"


def prepare(directory: Path) -> tuple[dict, np.ndarray]:
    p2 = verify_reference(DATA, MANIFEST, AUDIT / "p2_baseline_summary.json", FREEZE)
    if sha256_file(FULL / "prepared.json") != FULL_MANIFEST_SHA:
        raise ValueError("E030 full-fit manifest changed")
    e030 = read_json(FULL / "prepared.json")
    verify(FULL, (CURRENT,))
    research = read_json(REPORT)
    inputs = research["inputs"]
    frozen_e030 = reference(DEVELOPMENT, DEVELOPMENT_SHA)["inputs"]
    names = list(FIELDS[: SPEC[ARM]])
    if (
        inputs["freeze"] != p2["freeze"]
        or inputs["arm_fields"][ARM] != names
        or e030["data_version"] != p2["freeze"]["data_version"]
        or inputs["model_config"] != e030["model_config"]
        or sha256_file(Path(lgb.basic._LIB._name)) != frozen_e030["lightgbm_library_sha256"]
        or sha256_file(Path("src/hcdr/run_pos_obligations.py")) != inputs["implementation_sha256"]
    ):
        raise ValueError("E039 full-fit specification differs from the development study")

    train = scan(DATA, "application_train.csv").select(ID, TARGET).sort(ID).collect()
    test = scan(DATA, "application_test.csv").select(ID).sort(ID).collect()
    sample = scan(DATA, "sample_submission.csv").select(ID).collect()[ID]
    ids = pl.DataFrame({"test_id": test[ID], "sample_id": sample})
    y = train[TARGET].to_numpy()
    if not ids.equals(pl.read_parquet(FULL / "ids.parquet")) or (
        len(y),
        int(y.sum()),
        len(sample),
    ) != (e030["training_rows"], e030["positive"], e030["test_rows"]):
        raise ValueError("E030 application population changed")
    spine = pl.concat([train.select(ID), test])
    features = pos_features(DATA, spine)
    if not features[ID].equals(spine[ID]):
        raise ValueError("POS feature order changed")
    dev_path = Path(research["oof_path"]).with_name("pos_features.parquet")
    if (
        sha256_file(Path(research["oof_path"])) != research["oof_sha256"]
        or sha256_file(dev_path) != inputs["pos_features_sha256"]
    ):
        raise ValueError("Development POS artifacts changed")
    frozen = pl.read_parquet(dev_path, columns=[ID, *names])
    applied = frozen.select(ID).join(
        features.select(ID, *names), on=ID, how="left", maintain_order="left"
    )
    if not applied.equals(frozen):
        raise ValueError("Full-fit POS feature reconstruction differs on development rows")
    matrix = features.select(names).to_numpy()
    hashes = {
        "train": e030["train_inputs_sha256"],
        "test": e030["inference_artifact_sha256"]["test_inputs.npy"],
    }
    for split, start, end in (("train", 0, train.height), ("test", train.height, spine.height)):
        filename = f"{split}_inputs.npy"
        path = FULL / filename
        if sha256_file(path) != hashes[split]:
            raise ValueError(f"E030 {split} inputs changed")
        original = np.load(path, mmap_mode="r")
        if original.shape != (end - start, len(e030["fields"])):
            raise ValueError(f"Unexpected E030 {split} matrix")
        np.save(directory / filename, np.column_stack((original, matrix[start:end])))
    ids.write_parquet(directory / "ids.parquet")
    fields = [*e030["fields"], *names]
    prepared = {
        "model_config": e030["model_config"],
        "data_version": e030["data_version"],
        "training_rows": train.height,
        "positive": int(y.sum()),
        "test_rows": test.height,
        "fields": fields,
        "arm_fields": {ARM: fields},
        "category_indices": e030["category_indices"],
        "e030_manifest_sha256": FULL_MANIFEST_SHA,
        "e030_matrix_sha256": hashes,
        "development_report_sha256": sha256_file(REPORT),
        "runner_sha256": sha256_file(Path(__file__)),
        "inference_artifact_sha256": {
            name: sha256_file(directory / name) for name in ("ids.parquet", "test_inputs.npy")
        },
        "train_inputs_sha256": sha256_file(directory / "train_inputs.npy"),
    }
    publish_once(directory / "prepared.json", json.dumps(prepared, indent=2, allow_nan=False))
    return prepared, y.astype(np.int8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path, metavar="RUN_DIR")
    args = parser.parse_args()
    if args.verify is not None:
        verify(args.verify, (ARM,))
        return
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    directory = RUNS / f"P6-E039-{stamp}"
    directory.mkdir(parents=True, exist_ok=False)
    print(f"E039 run: {directory}", flush=True)
    metadata, labels = prepare(directory)
    fit_arm(ARM, run_dir=directory, metadata=metadata, labels=labels)
    result = verify(directory, (ARM,))
    publish_once(
        directory / "run.json",
        json.dumps(
            {
                "status": "SUBMISSION_FILES_VERIFIED",
                "run_id": stamp,
                "prepared_sha256": sha256_file(directory / "prepared.json"),
                "submission_files": result,
            },
            indent=2,
            allow_nan=False,
        ),
    )


if __name__ == "__main__":
    main()
