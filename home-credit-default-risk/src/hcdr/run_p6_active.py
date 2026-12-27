"""Refit the frozen E021 active-loan candidate and replay its Kaggle CSV."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from hcdr.data_audit import sha256_file
from hcdr.relational_audit import scan
from hcdr.run_artifacts import publish_once
from hcdr.run_bottlenecks import ACTIVE_ARMS, ACTIVE_FIELDS, active_loan_features
from hcdr.run_p4 import CONTROL, build_e015
from hcdr.run_p6 import (
    AUDIT,
    DATA,
    ID,
    TARGET,
    arm_indices,
    fit_arm,
    frozen_inputs,
    read_json,
    submission_frame,
    verify,
)

ARM = ACTIVE_ARMS[1]
ROOT = Path("artifacts/experiments")
BASELINE = ROOT / "P6-20261128T093200839202Z"
BASELINE_PREPARED_SHA = "f582d9ef1496844380d6f779bb2627047b0669e40285cf1634b257b52841d9a6"
DEVELOPMENT = AUDIT / "bottlenecks_20261128T113618435038Z.json"
DEVELOPMENT_SHA = "74acf63353e0625a1ca20fa002b2633e114cca71219012a0be9c4a0865f31d21"
ROUNDED_MEANS = {"CARD_AMT_BALANCE_MEAN", "CARD_AMT_TOTAL_RECEIVABLE_MEAN"}


def prepare(run_dir: Path) -> tuple[dict, np.ndarray]:
    p2, _, lineage = frozen_inputs()
    if sha256_file(DEVELOPMENT) != DEVELOPMENT_SHA:
        raise ValueError("E021 development report changed")
    if sha256_file(BASELINE / "prepared.json") != BASELINE_PREPARED_SHA:
        raise ValueError("E015 submission manifest changed")
    development = read_json(DEVELOPMENT)
    base = read_json(BASELINE / "prepared.json")
    verify(BASELINE, (CONTROL,))
    inputs = development["inputs"]
    expected_spec = {"add": list(ACTIVE_FIELDS), "drop": [], "config": base["model_config"]}
    if (
        development["status"] != "DEVELOPMENT_COMPARISONS_COMPLETE"
        or inputs["freeze"] != p2["freeze"]
        or inputs["versions"] != lineage["versions"]
        or inputs["lightgbm_library_sha256"] != lineage["lightgbm_library_sha256"]
        or inputs["arms"][ARM] != expected_spec
        or any(base[key] != value for key, value in lineage.items())
    ):
        raise ValueError("Full-fit specification differs from the frozen E021 experiment")
    for path, digest in inputs["implementation_sha256"].items():
        if path.endswith(".py") and sha256_file(Path("src/hcdr") / path) != digest:
            raise ValueError(f"E021 experiment implementation changed: {path}")

    names = p2["features"]
    train = scan(DATA, "application_train.csv").sort(ID).collect(engine="streaming")
    test = scan(DATA, "application_test.csv").sort(ID).collect(engine="streaming")
    sample = scan(DATA, "sample_submission.csv").select(ID).collect()[ID]
    labels = train[TARGET].to_numpy()
    if (train.height, int(labels.sum()), test.height) != (
        base["training_rows"],
        base["positive"],
        base["test_rows"],
    ) or set(labels) != {0, 1}:
        raise ValueError("Full-fit application population differs from E015")
    submission_frame(test[ID], sample, np.zeros(test.height))
    frame = pl.concat([train.select(ID, *names), test.select(ID, *names)])
    print("Rebuilding the E015 inputs and adding the two E021 features", flush=True)
    design = build_e015(DATA, frame, names)
    if (
        design.fields != base["arm_fields"][CONTROL]
        or design.category_indices != base["category_indices"]
    ):
        raise ValueError("Rebuilt E015 feature order or category indices differ")
    active = active_loan_features(DATA, frame.select(ID))
    prior_oof = Path(development["oof_path"])
    if sha256_file(prior_oof) != development["oof_sha256"]:
        raise ValueError("E021 development OOF changed")
    prior_active_path = prior_oof.with_name("active_features.parquet")
    if sha256_file(prior_active_path) != inputs["active_features_sha256"]:
        raise ValueError("E021 development features changed")
    prior_active = pl.read_parquet(prior_active_path)
    replay_active = prior_active.select(ID).join(active, on=ID, how="left", maintain_order="left")
    if not prior_active.equals(replay_active):
        raise ValueError("Full-fit E021 features differ on development applications")

    tr, te = np.arange(train.height), np.arange(train.height, frame.height)
    xt, xv = design.encode(tr, te)
    extra = active.select(ACTIVE_FIELDS).to_numpy()
    indices = arm_indices(base, CONTROL)
    baseline_matrix_sha256 = {}
    rebuild_rounding_differences = {}
    for suffix, matrix, rows in (("train", xt, tr), ("test", xv, te)):
        old_path = BASELINE / f"{suffix}_inputs.npy"
        old = np.load(old_path, mmap_mode="r")[:, indices]
        rounded = {}
        for j, name in enumerate(design.fields):
            saved, rebuilt = old[:, j], matrix[:, j]
            if np.array_equal(saved, rebuilt, equal_nan=True):
                continue
            different = (saved != rebuilt) & ~(np.isnan(saved) & np.isnan(rebuilt))
            near = (rebuilt == np.nextafter(saved, np.float32(-np.inf))) | (
                rebuilt == np.nextafter(saved, np.float32(np.inf))
            )
            if name not in ROUNDED_MEANS or not near[different].all():
                raise ValueError(f"Rebuilt {suffix} E015 input differs at {name}")
            rounded[name] = int(different.sum())
        baseline_matrix_sha256[suffix] = sha256_file(old_path)
        rebuild_rounding_differences[suffix] = rounded
        np.save(run_dir / f"{suffix}_inputs.npy", np.column_stack((old, extra[rows])))
    pl.DataFrame({"test_id": test[ID], "sample_id": sample}).write_parquet(run_dir / "ids.parquet")
    fields = design.fields + list(ACTIVE_FIELDS)
    metadata = {
        **lineage,
        "run_id": run_dir.name.removeprefix("P6-E021-"),
        "development_report_sha256": DEVELOPMENT_SHA,
        "baseline_manifest_sha256": BASELINE_PREPARED_SHA,
        "baseline_matrix_sha256": baseline_matrix_sha256,
        "rebuild_one_float32_step_differences": rebuild_rounding_differences,
        "training_rows": train.height,
        "positive": int(labels.sum()),
        "test_rows": test.height,
        "fields": fields,
        "arm_fields": {ARM: fields},
        "category_indices": design.category_indices,
        "active_loan_coverage": {
            "train": int(np.isfinite(extra[tr, 0]).sum()),
            "test": int(np.isfinite(extra[te, 0]).sum()),
        },
        "inference_artifact_sha256": {
            name: sha256_file(run_dir / name) for name in ("ids.parquet", "test_inputs.npy")
        },
        "train_inputs_sha256": sha256_file(run_dir / "train_inputs.npy"),
        "runner_sha256": sha256_file(Path(__file__)),
    }
    publish_once(run_dir / "prepared.json", json.dumps(metadata, indent=2, allow_nan=False))
    return metadata, labels.astype(np.int8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path, metavar="RUN_DIR")
    args = parser.parse_args()
    if args.verify is not None:
        verify(args.verify, (ARM,))
        return
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = ROOT / f"P6-E021-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f"E021 run: {run_dir}", flush=True)
    metadata, labels = prepare(run_dir)
    fit_arm(ARM, run_dir=run_dir, metadata=metadata, labels=labels)
    result = verify(run_dir, (ARM,))
    publish_once(
        run_dir / "run.json",
        json.dumps(
            {
                "status": "SUBMISSION_FILES_VERIFIED",
                "run_id": run_id,
                "prepared_sha256": sha256_file(run_dir / "prepared.json"),
                "submission_files": result,
            },
            indent=2,
            allow_nan=False,
        ),
    )


if __name__ == "__main__":
    main()
