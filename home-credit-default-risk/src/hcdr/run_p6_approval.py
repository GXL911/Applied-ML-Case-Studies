"""Refit the E030 latest-approval candidate and replay its Kaggle CSV."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from hcdr.adversarial_validation import fold_encode
from hcdr.data_audit import sha256_file
from hcdr.relational_audit import scan
from hcdr.run_artifacts import publish_once
from hcdr.run_p3a import verify_reference
from hcdr.run_p4 import reference
from hcdr.run_p6 import AUDIT, DATA, FREEZE, ID, TARGET, fit_arm, read_json, verify
from hcdr.run_p6_active import ARM as CONTROL
from hcdr.run_p6_active import ROOT
from hcdr.run_previous_approval import ARMS, FIELDS, PRODUCT, latest_approval

ARM = ARMS[3]
NEW_FIELDS = list(FIELDS[:3])
BASELINE = ROOT / "P6-E021-20261128T120854912502Z"
BASELINE_SHA = "7f26ce2acffac1309e47b511862b7ef6f7ffb5dff465a8394da4f6c3374c0469"
DEVELOPMENT = AUDIT / "previous_approval_20261128T174700778925Z.json"
DEVELOPMENT_SHA = "7bdec3131db976ad7a113b3b8fe28bccbd509d168cc7facdd8d56be56765eef3"


def prepare(directory: Path) -> tuple[dict, np.ndarray]:
    p2 = verify_reference(
        DATA, Path("data/manifest.local.yaml"), AUDIT / "p2_baseline_summary.json", FREEZE
    )
    development = reference(DEVELOPMENT, DEVELOPMENT_SHA)
    source = development["inputs"]
    if sha256_file(BASELINE / "prepared.json") != BASELINE_SHA:
        raise ValueError("E021 full-fit manifest changed")
    base = read_json(BASELINE / "prepared.json")
    versions = {
        name: version("scikit-learn" if name == "sklearn" else name) for name in source["versions"]
    }
    if (
        p2["freeze"] != source["freeze"]
        or source["arms"][ARM] != NEW_FIELDS
        or base["model_config"] != source["model_config"]
        or base["data_version"] != p2["freeze"]["data_version"]
        or versions != source["versions"]
        or versions != base["versions"]
        or sha256_file(Path(lgb.basic._LIB._name)) != source["lightgbm_library_sha256"]
    ):
        raise ValueError("E030 development and full-fit inputs differ")
    for name, digest in source["implementation_sha256"].items():
        if name.endswith(".py") and sha256_file(Path("src/hcdr") / name) != digest:
            raise ValueError(f"E030 research code changed: {name}")
    verify(BASELINE, (CONTROL,))

    train = scan(DATA, "application_train.csv").select(ID, TARGET).sort(ID).collect()
    test = scan(DATA, "application_test.csv").select(ID).sort(ID).collect()
    sample = scan(DATA, "sample_submission.csv").select(ID).collect()[ID]
    ids = pl.DataFrame({"test_id": test[ID], "sample_id": sample})
    y = train[TARGET].to_numpy()
    if not ids.equals(pl.read_parquet(BASELINE / "ids.parquet")) or (
        len(y),
        int(y.sum()),
        len(sample),
    ) != (base["training_rows"], base["positive"], base["test_rows"]):
        raise ValueError("Full-fit population differs from E021")
    approval = latest_approval(DATA, pl.concat([train.select(ID), test]))
    previous_path = Path(development["oof_path"]).with_name("latest_approval.parquet")
    if sha256_file(previous_path) != source["approval_sha256"]:
        raise ValueError("Frozen development approval features changed")
    previous = pl.read_parquet(previous_path, columns=[ID, *NEW_FIELDS])
    current = previous.select(ID).join(
        approval.select(ID, *NEW_FIELDS), on=ID, how="left", maintain_order="left"
    )
    if not previous.equals(current):
        raise ValueError("Full-fit approval fields differ on development applications")

    tr = np.arange(train.height)
    te = np.arange(train.height, approval.height)
    products = approval[PRODUCT].to_list()
    product_tr, product_te = fold_encode(products, tr, te)
    product_tr[product_tr < 0], product_te[product_te < 0] = np.nan, np.nan
    raw = approval.select(NEW_FIELDS[0], NEW_FIELDS[2]).to_numpy()
    baseline_hashes = {
        "train": base["train_inputs_sha256"],
        "test": base["inference_artifact_sha256"]["test_inputs.npy"],
    }
    for split, rows, encoded in (("train", tr, product_tr), ("test", te, product_te)):
        filename = f"{split}_inputs.npy"
        path = BASELINE / filename
        if sha256_file(path) != baseline_hashes[split]:
            raise ValueError(f"E021 {split} matrix changed")
        old = np.load(path, mmap_mode="r")
        if old.shape != (rows.size, len(base["fields"])):
            raise ValueError(f"E021 {split} input shape changed")
        np.save(directory / filename, np.column_stack((old, raw[rows, 0], encoded, raw[rows, 1])))
    ids.write_parquet(directory / "ids.parquet")
    fields = [*base["fields"], *NEW_FIELDS]
    metadata = {
        "run_id": directory.name.removeprefix("P6-E030-"),
        "data_version": base["data_version"],
        "development_report_sha256": DEVELOPMENT_SHA,
        "E021_manifest_sha256": BASELINE_SHA,
        "E021_matrix_sha256": baseline_hashes,
        "model_config": base["model_config"],
        "versions": versions,
        "training_rows": train.height,
        "positive": int(y.sum()),
        "test_rows": test.height,
        "fields": fields,
        "arm_fields": {ARM: fields},
        "category_indices": [*base["category_indices"], len(base["fields"]) + 1],
        "inference_artifact_sha256": {
            name: sha256_file(directory / name) for name in ("ids.parquet", "test_inputs.npy")
        },
        "train_inputs_sha256": sha256_file(directory / "train_inputs.npy"),
        "runner_sha256": sha256_file(Path(__file__)),
    }
    publish_once(directory / "prepared.json", json.dumps(metadata, indent=2, allow_nan=False))
    return metadata, y.astype(np.int8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path, metavar="RUN_DIR")
    args = parser.parse_args()
    if args.verify:
        verify(args.verify, (ARM,))
        return
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    directory = ROOT / f"P6-E030-{stamp}"
    directory.mkdir(parents=True, exist_ok=False)
    print(f"E030 run: {directory}", flush=True)
    metadata, labels = prepare(directory)
    fit_arm(ARM, run_dir=directory, metadata=metadata, labels=labels)
    result = verify(directory, (ARM,))
    payload = {
        "status": "SUBMISSION_FILES_VERIFIED",
        "run_id": stamp,
        "prepared_sha256": sha256_file(directory / "prepared.json"),
        "submission_files": result,
    }
    publish_once(directory / "run.json", json.dumps(payload, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
