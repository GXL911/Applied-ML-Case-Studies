"""Fit the frozen E018 CatBoost and prepare the fixed three-model CSV."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier

from hcdr.data_audit import sha256_file
from hcdr.run_artifacts import publish_once
from hcdr.run_domain_sensitivity import BLEND, FULL
from hcdr.run_installment_recency import FREEZE, MANIFEST, ORDERED
from hcdr.run_p3a import verify_reference
from hcdr.run_p4 import CONTROL as E015
from hcdr.run_p4 import reference
from hcdr.run_p6 import (
    AUDIT,
    DATA,
    ID,
    TARGET,
    arm_indices,
    read_json,
    scan,
    submission_frame,
    verify,
)
from hcdr.run_p6_active import BASELINE as ORIGINAL
from hcdr.run_p6_active import BASELINE_PREPARED_SHA, ROOT
from hcdr.run_p6_approval import ARM as E030
from hcdr.run_p6_approval import BASELINE_SHA as ACTIVE_PREPARED_SHA

CAT = "E018_catboost_gpu"
THREE = "E030_K5_ORDER_E018_fixed_blend"
P4_SHA = "8ca3421f7708f38b71c633bc923b50f9661eae80b49b24d29f82af948f46e83d"
STUDY = AUDIT / "third_model_blend_20261128T191357316618Z.json"
STUDY_SHA = "928164c315cbd589f91d7d5311e8021b0da41fbd0eb4c7d1fe7f4e739568bfc6"
WEIGHTS = {E030: 0.375, ORDERED: 0.375, CAT: 0.25}


def catboost_inputs(base: dict, split: str, applications: pl.DataFrame) -> pd.DataFrame:
    row_count = base["training_rows"] if split == "train" else base["test_rows"]
    matrix = np.load(ORIGINAL / f"{split}_inputs.npy", mmap_mode="r")
    if matrix.shape != (row_count, len(base["fields"])) or len(applications) != row_count:
        raise ValueError(f"E015 {split} inputs have changed")
    result = pd.DataFrame(matrix[:, arm_indices(base, E015)])
    for i in base["category_indices"]:
        col = applications[base["arm_fields"][E015][i]].to_list()
        result[i] = ["M:" if value is None else f"V:{value}" for value in col]
    return result


def run(directory: Path) -> None:
    if sha256_file(STUDY) != STUDY_SHA or read_json(STUDY)["weights"] != WEIGHTS:
        raise ValueError("Fixed development comparison changed")
    p4 = reference(AUDIT / "p4_gpu_summary.json", P4_SHA)
    p2 = verify_reference(DATA, MANIFEST, AUDIT / "p2_baseline_summary.json", FREEZE)
    if (
        p2["freeze"] != p4["freeze"]
        or version("catboost") != p4["gpu_preflight"]["catboost"]["version"]
    ):
        raise ValueError("Data or CatBoost version differs from E018")
    if sha256_file(ORIGINAL / "prepared.json") != BASELINE_PREPARED_SHA:
        raise ValueError("E015 preparation manifest changed")
    original = read_json(ORIGINAL / "prepared.json")
    verify(ORIGINAL, (ORDERED,))
    verify(FULL, (E030,))
    active_run = ROOT / "P6-E021-20261128T120854912502Z"
    if sha256_file(active_run / "prepared.json") != ACTIVE_PREPARED_SHA:
        raise ValueError("Verified E015 training matrix manifest changed")
    active_meta = read_json(active_run / "prepared.json")
    if (
        sha256_file(ORIGINAL / "train_inputs.npy") != active_meta["baseline_matrix_sha256"]["train"]
        or p4["freeze"]["data_version"] != original["data_version"]
    ):
        raise ValueError("Archived E015 training matrix changed")

    category_names = [original["fields"][i] for i in original["category_indices"]]
    train = (
        scan(DATA, "application_train.csv").select(ID, TARGET, *category_names).sort(ID).collect()
    )
    test = scan(DATA, "application_test.csv").select(ID, *category_names).sort(ID).collect()
    ids = pl.read_parquet(ORIGINAL / "ids.parquet")
    sample = scan(DATA, "sample_submission.csv").select(ID).collect()[ID]
    if not test[ID].equals(ids["test_id"]) or not sample.equals(ids["sample_id"]):
        raise ValueError("Official test IDs differ")
    x = catboost_inputs(original, "train", train)
    y = train[TARGET].to_numpy()
    if len(y) != original["training_rows"] or int(y.sum()) != original["positive"]:
        raise ValueError("Training population differs")
    config = p4["model_configs"]["catboost"]
    print(f"Refitting E018 CatBoost on {len(y):,} labeled applications", flush=True)
    model = CatBoostClassifier(**config)
    model.fit(x, y, cat_features=original["category_indices"])
    del x
    model_path = directory / f"{CAT}.cbm"
    model.save_model(str(model_path))
    x_test = catboost_inputs(original, "test", test)
    replay = CatBoostClassifier().load_model(str(model_path))
    cat_scores = model.predict_proba(x_test)[:, 1]
    if not np.array_equal(replay.predict_proba(x_test)[:, 1], cat_scores):
        raise ValueError("Saved CatBoost predictions differ from the fitted model")
    parent = submission_frame(ids["test_id"], sample, cat_scores)
    cat_path = directory / f"{CAT}.csv"
    publish_once(cat_path, parent.write_csv())
    if not pl.read_csv(cat_path).equals(parent):
        raise ValueError("CatBoost CSV replay failed")

    source = ROOT / "domain-blend-20261128T185439446210Z"
    prior_path = source / f"{BLEND}.csv"
    prior = pl.read_csv(prior_path)
    manifest = read_json(source / "prepared.json")
    if not prior[ID].equals(sample) or sha256_file(prior_path) != manifest["output_sha256"]:
        raise ValueError("Best Private submission artifact changed")
    scores = 0.75 * prior[TARGET].to_numpy() + 0.25 * parent[TARGET].to_numpy()
    blended = submission_frame(sample, sample, scores)
    csv = directory / f"{THREE}.csv"
    publish_once(csv, blended.write_csv())
    if not pl.read_csv(csv).equals(blended):
        raise ValueError("Fixed blend CSV replay failed")
    outcome = {
        "status": "SUBMISSION_FILE_VERIFIED",
        "rows": len(blended),
        "weights": WEIGHTS,
        "output": str(csv),
        "output_sha256": sha256_file(csv),
        "existing_blend_sha256": sha256_file(prior_path),
        "catboost_model_sha256": sha256_file(model_path),
        "catboost_csv_sha256": sha256_file(cat_path),
        "catboost_version": version("catboost"),
        "catboost_config": config,
        "catboost_trees": int(replay.tree_count_),
        "study_sha256": STUDY_SHA,
        "p4_report_sha256": P4_SHA,
        "runner_sha256": sha256_file(Path(__file__)),
    }
    publish_once(directory / "prepared.json", json.dumps(outcome, indent=2, allow_nan=False))
    print(f"Verified three-model submission CSV with {len(blended):,} official IDs", flush=True)


def main() -> None:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    directory = ROOT / f"P6-three-model-{stamp}"
    directory.mkdir(parents=True, exist_ok=False)
    print(f"Three-model run: {directory}", flush=True)
    run(directory)


if __name__ == "__main__":
    main()
