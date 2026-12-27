"""Replay the nine scored submissions from the original local artifacts."""

from pathlib import Path

import numpy as np
import polars as pl
from catboost import CatBoostClassifier
from verify_p7_replay import MANIFEST, replay

from hcdr.data_audit import sha256_file
from hcdr.run_p6 import AUDIT, DATA, ID, TARGET, read_json, scan, submission_frame, verify
from hcdr.run_p6_pos import ARM
from hcdr.run_p6_third_model import CAT, ORIGINAL, ROOT, THREE, WEIGHTS, catboost_inputs

FOLLOWUP = AUDIT / "p6_e039_three_model_kaggle_scores_20261128T193914186921Z.json"


def verify_followup(earlier: dict) -> None:
    scores = read_json(FOLLOWUP)["submissions"]
    service = ROOT / "P6-E039-20261128T193914186921Z"
    local = read_json(service / "run.json")
    single = verify(service, (ARM,))[ARM]
    remote_single = scores[ARM]
    if (
        single != local["submission_files"][ARM]
        or single["csv_sha256"] != remote_single["csv_sha256"]
        or sha256_file(service / "prepared.json") != local["prepared_sha256"]
        or sha256_file(service / "run.json") != remote_single["run_manifest_sha256"]
    ):
        raise ValueError("E039 saved model, input manifest and score receipt disagree")

    directory = ROOT / "P6-three-model-20261128T191916145780Z"
    meta = read_json(directory / "prepared.json")
    remote_blend = scores[THREE]
    if (
        meta["weights"] != WEIGHTS
        or sha256_file(directory / "prepared.json") != remote_blend["run_manifest_sha256"]
        or sha256_file(directory / f"{CAT}.cbm") != meta["catboost_model_sha256"]
    ):
        raise ValueError("Three-model submission manifest or model differs")
    base = read_json(ORIGINAL / "prepared.json")
    categories = [base["fields"][j] for j in base["category_indices"]]
    test = scan(DATA, "application_test.csv").select(ID, *categories).sort(ID).collect()
    sample = scan(DATA, "sample_submission.csv").select(ID).collect()[ID]
    saved = CatBoostClassifier().load_model(str(directory / f"{CAT}.cbm"))
    cat_scores = saved.predict_proba(catboost_inputs(base, "test", test))[:, 1]
    cat_csv = directory / f"{CAT}.csv"
    cat = pl.read_csv(cat_csv)
    if (
        not cat.equals(submission_frame(test[ID], sample, cat_scores))
        or sha256_file(cat_csv) != meta["catboost_csv_sha256"]
    ):
        raise ValueError("Saved CatBoost prediction differs")

    prior = earlier["scored"]["E030_K5_ORDER_equal_blend"]
    prior_path = Path(prior["run_directory"]) / "E030_K5_ORDER_equal_blend.csv"
    prior_scores = pl.read_csv(prior_path)
    blend = directory / f"{THREE}.csv"
    observed = pl.read_csv(blend)
    values = 0.75 * prior_scores[TARGET].to_numpy() + 0.25 * cat[TARGET].to_numpy()
    fingerprint = sha256_file(blend)
    if (
        not prior_scores[ID].equals(sample)
        or sha256_file(prior_path) != meta["existing_blend_sha256"]
        or not observed[ID].equals(sample)
        or not np.array_equal(observed[TARGET].to_numpy(), values)
        or not fingerprint == meta["output_sha256"] == remote_blend["csv_sha256"]
    ):
        raise ValueError("Scored three-model CSV differs from the fixed blend")
    print(f"Verified {THREE}: {observed.height:,} IDs and exact blend replay")


def main() -> None:
    earlier = replay()
    recorded = read_json(MANIFEST)
    if {**earlier, "recorded_git_head": recorded["recorded_git_head"]} != recorded:
        raise ValueError("Earlier replay differs from the recorded manifest")
    verify_followup(earlier)
    print(f"Verified {len(earlier['scored']) + 2} scored submissions")


if __name__ == "__main__":
    main()
