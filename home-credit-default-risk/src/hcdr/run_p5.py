"""P5/P6: one-shot locked-holdout adjudication and final submission pipeline.

Stages:
  prepare       Fit E015 (CPU LightGBM) and E018 (GPU CatBoost) on Development only;
                freeze Holdout IDs + probabilities. Does NOT read Holdout TARGET.
  adjudicate    Consume the local workspace Holdout lock, then read Holdout TARGET once.
  final-refit   P6 handoff: after the P5 decision is reviewed, refit the selected
                pipeline on all labelled rows and generate the official Test submission.

The implementation deliberately preserves the P4 E015/E018 model definitions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
import sklearn
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from hcdr.data_audit import sha256_file
from hcdr.relational_audit import scan
from hcdr.relational_features import BLOCKS, build_blocks
from hcdr.run_p2 import metrics as risk_metrics
from hcdr.run_p2 import numeric_arrays
from hcdr.run_p3a import ratio_features, verify_reference
from hcdr.run_p3c import WINDOWS
from hcdr.run_p4 import model_config as p4_model_config
from hcdr.run_p4_1 import delong_auc_difference
from hcdr.temporal_features import behavior_inputs, recent

P5_VERSION = "HCDR-P5-v1.0"
SEED = 2026
REFERENCE = "E015_recent"
CANDIDATE = "E018_catboost_gpu"
CANDIDATE_WEIGHT = 0.50
REFERENCE_WEIGHT = 0.50
P2_SHA256 = "ca36caf60e1d6573c5e7409a1ecb0ddbd2c3f3cf518a35ce2279abb4509bd3f9"
P3A_SHA256 = "9b83a3ec56f10e7ad113c62392b5218ae2e408174007cc29c440b55dfb739b55"
P3B_SHA256 = "d22c6b04b7244c450000710a039f9bb369e34077bb5f3fce3f540d99e0c80a23"
P3C_SHA256 = "3dd250dd634d49f9d859d6e72a2ca19b9baeecda58e93b960960f91e6e947f5d"
P4_FINAL_SHA256 = "eb3287a3dbc1a7aaa6696430e51cc827207adc24ffac38984c8077a829dd98ca"
P4_FINAL_REL = Path("reports/audits/p4_final_adjudication_20261127T103407977427Z.json")
P2_REL = Path("reports/audits/p2_baseline_summary.json")
P3A_REL = Path("reports/audits/p3a_application_summary.json")
P3B_REL = Path("reports/audits/p3b_relational_summary.json")
P3C_REL = Path("reports/audits/p3c_temporal_summary.json")
FREEZE_DIR = Path("artifacts/validation")
EXPERIMENT_DIR = Path("artifacts/experiments")
PREDICTION_NAME = "holdout_predictions.parquet"
ADJUDICATION_NAME = "adjudication.json"
SOURCE_HASH_PATHS = (
    "configs/data.yaml",
    "configs/validation.yaml",
    "configs/model_baseline.yaml",
    "src/hcdr/data_audit.py",
    "src/hcdr/relational_audit.py",
    "src/hcdr/relational_features.py",
    "src/hcdr/temporal_features.py",
    "src/hcdr/run_p2.py",
    "src/hcdr/run_p3a.py",
    "src/hcdr/run_p3c.py",
    "src/hcdr/run_p4.py",
    "src/hcdr/run_p4_1.py",
    "src/hcdr/run_p5.py",
)


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve(value: str) -> Path:
    return Path(value.replace("\\", "/"))


def _require_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(f"{label} SHA-256 mismatch: {path}")


def _source_hashes() -> dict[str, str]:
    return {relative: sha256_file(Path(relative)) for relative in SOURCE_HASH_PATHS}


def _verify_protocol_inputs(protocol: dict) -> None:
    hashes = protocol.get("input_code_and_config_hashes")
    if not isinstance(hashes, dict) or set(hashes) != set(SOURCE_HASH_PATHS):
        raise ValueError("P5 protocol does not contain the complete frozen code/config hash set")
    for relative, digest in hashes.items():
        _require_hash(Path(relative), digest, f"frozen P5 input {relative}")


def _verify_holdout_policy(protocol: dict) -> None:
    policy = protocol.get("holdout_policy", {})
    required = (
        "one_prediction_run",
        "one_adjudication_run",
        "no_holdout_tuning",
        "no_holdout_calibration",
        "no_alternative_blend_grid",
    )
    if any(policy.get(key) is not True for key in required):
        raise ValueError("P5 protocol does not preserve all one-shot Holdout restrictions")


def _verify_freeze(freeze_dir: Path, p2: dict) -> dict:
    meta = _read_json(freeze_dir / "freeze.json")
    if meta != p2["freeze"]:
        raise ValueError("freeze.json differs from the reviewed P2 freeze")
    for name, digest in meta["hashes"].items():
        _require_hash(freeze_dir / name, digest, f"frozen validation artifact {name}")
    assignments = pl.read_parquet(freeze_dir / "fold_assignments.parquet").sort("SK_ID_CURR")
    split = pl.read_parquet(freeze_dir / "split_manifest.parquet").sort("SK_ID_CURR")
    holdout = pl.read_parquet(freeze_dir / "locked_holdout_ids.parquet").sort("SK_ID_CURR")
    if assignments.columns != ["SK_ID_CURR", "fold"]:
        raise ValueError("Unexpected fold-assignment schema")
    if split.columns != ["SK_ID_CURR", "partition"]:
        raise ValueError("Unexpected split-manifest schema")
    if holdout.columns != ["SK_ID_CURR"]:
        raise ValueError("Unexpected locked-holdout schema")
    if assignments["SK_ID_CURR"].null_count() or not assignments["SK_ID_CURR"].is_unique().all():
        raise ValueError("Development IDs are null or duplicated")
    if holdout["SK_ID_CURR"].null_count() or not holdout["SK_ID_CURR"].is_unique().all():
        raise ValueError("Holdout IDs are null or duplicated")
    if split["SK_ID_CURR"].null_count() or not split["SK_ID_CURR"].is_unique().all():
        raise ValueError("Split-manifest IDs are null or duplicated")
    dev_from_split = split.filter(pl.col("partition") == "development").select("SK_ID_CURR")
    hold_from_split = split.filter(pl.col("partition") == "holdout").select("SK_ID_CURR")
    if not dev_from_split.equals(assignments.select("SK_ID_CURR")):
        raise ValueError("Development IDs differ between split and fold manifests")
    if not hold_from_split.equals(holdout):
        raise ValueError("Locked holdout IDs differ from split manifest")
    if set(split["partition"].unique().to_list()) != {"development", "holdout"}:
        raise ValueError("Unexpected partition labels")
    if assignments.height != 246008 or holdout.height != 61503 or split.height != 307511:
        raise ValueError("Frozen population counts changed")
    if sorted(assignments["fold"].unique().to_list()) != [0, 1, 2, 3, 4]:
        raise ValueError("Expected five development folds")
    if int(meta["development_positive"]) != 19860:
        raise ValueError("Frozen development positive count changed")
    return {
        "meta": meta,
        "assignments": assignments,
        "split": split,
        "holdout": holdout,
        "development": assignments.select("SK_ID_CURR"),
    }


def verify_lineage(data_dir: Path, manifest_path: Path) -> dict:
    """Verify reviewed P1-P4 lineage and return immutable source summaries."""
    p2_path = P2_REL
    p2 = verify_reference(data_dir, manifest_path, p2_path, FREEZE_DIR)
    _require_hash(p2_path, P2_SHA256, "P2 baseline report")
    p3a_path, p3b_path, p3c_path = P3A_REL, P3B_REL, P3C_REL
    _require_hash(p3a_path, P3A_SHA256, "P3A application report")
    _require_hash(p3b_path, P3B_SHA256, "P3B relational report")
    _require_hash(p3c_path, P3C_SHA256, "P3C temporal report")
    p3a, p3b, p3c = (_read_json(p) for p in (p3a_path, p3b_path, p3c_path))
    if p3a.get("reference_sha256") != P2_SHA256:
        raise ValueError("P3A does not reference the reviewed P2 report")
    if p3b.get("reference_sha256") != P3A_SHA256:
        raise ValueError("P3B does not reference the reviewed P3A report")
    if p3c.get("reference_sha256") != P3B_SHA256:
        raise ValueError("P3C does not reference the reviewed P3B report")
    if not all(r.get("freeze") == p2["freeze"] for r in (p3a, p3b, p3c)):
        raise ValueError("P2-P3 frozen validation lineage differs")
    if p3c.get("control") not in ("E011_all_history", "E011_gpu_control"):
        raise ValueError("Unexpected P3C control")
    e015 = [row for row in p3c["summary"] if row.get("experiment") == REFERENCE]
    if len(e015) != 1 or e015[0].get("features") != 289:
        raise ValueError("P3C E015 feature contract is missing or changed")
    core_versions = {
        "numpy": np.__version__,
        "polars": pl.__version__,
        "sklearn": sklearn.__version__,
        "lightgbm": lgb.__version__,
    }
    if core_versions != p3c.get("versions"):
        raise ValueError(
            f"Core environment differs from reviewed P3C/P4: {core_versions}"
        )

    _require_hash(P4_FINAL_REL, P4_FINAL_SHA256, "P4 final adjudication report")
    p4_final = _read_json(P4_FINAL_REL)
    if p4_final.get("status") != "P4_FINALIZATION_COMPLETE_PENDING_REVIEW":
        raise ValueError("P4 finalization is not complete")
    if p4_final.get("final_decision", {}).get("champion") != REFERENCE:
        raise ValueError("P4 Champion is not E015_recent")
    if p4_final.get("final_decision", {}).get("locked_holdout_opened") is not False:
        raise ValueError("P4 reports that the locked holdout has already been opened")
    if p4_final.get("final_decision", {}).get("ensemble_weights_selected") is not False:
        raise ValueError("P4 must not have selected final ensemble weights")
    inputs = p4_final["inputs"]
    for path_key, hash_key in (
        ("p4_1_json", "p4_1_sha256"),
        ("p4_2_json", "p4_2_sha256"),
        ("p4_3_json", "p4_3_sha256"),
    ):
        _require_hash(_resolve(inputs[path_key]), inputs[hash_key], path_key)
    p4_1 = _read_json(_resolve(inputs["p4_1_json"]))
    p4_2_report = _read_json(_resolve(inputs["p4_2_json"]))
    p4_3_report = _read_json(_resolve(inputs["p4_3_json"]))
    if p4_final.get("p4_2") != p4_2_report or p4_final.get("p4_3") != p4_3_report:
        raise ValueError("P4 Final nested evidence differs from its source reports")
    if p4_1.get("status") != "PAIRED_OOF_ADJUDICATION_COMPLETE_PENDING_REVIEW":
        raise ValueError("P4.1 paired adjudication is not complete")
    p4_1_inputs = p4_1["inputs"]
    artifact_pairs = (
        ("p3c_oof", "p3c_oof_sha256", "P3C OOF"),
        ("p4_catxgb_summary", "p4_catxgb_summary_sha256", "P4 CatBoost/XGBoost summary"),
        ("p4_catxgb_oof", "p4_catxgb_oof_sha256", "P4 CatBoost/XGBoost OOF"),
        ("p4_lgbm_summary", "p4_lgbm_summary_sha256", "P4 LightGBM summary"),
        ("p4_lgbm_oof", "p4_lgbm_oof_sha256", "P4 LightGBM OOF"),
    )
    for path_key, hash_key, label in artifact_pairs:
        _require_hash(_resolve(p4_1_inputs[path_key]), p4_1_inputs[hash_key], label)
    p4_catxgb = _read_json(_resolve(p4_1_inputs["p4_catxgb_summary"]))
    p4_lgbm = _read_json(_resolve(p4_1_inputs["p4_lgbm_summary"]))
    if (
        _resolve(p3c.get("oof_path", "")) != _resolve(p4_1_inputs["p3c_oof"])
        or p3c.get("oof_sha256") != p4_1_inputs["p3c_oof_sha256"]
    ):
        raise ValueError("P3C OOF path/hash differs from the P4.1 evidence ledger")
    for report, path_key, hash_key, label in (
        (p4_catxgb, "p4_catxgb_oof", "p4_catxgb_oof_sha256", "P4 CatBoost/XGBoost"),
        (p4_lgbm, "p4_lgbm_oof", "p4_lgbm_oof_sha256", "P4 LightGBM"),
    ):
        if (
            _resolve(report.get("oof_path", "")) != _resolve(p4_1_inputs[path_key])
            or report.get("oof_sha256") != p4_1_inputs[hash_key]
        ):
            raise ValueError(f"{label} OOF path/hash differs from the P4.1 evidence ledger")
    if version("catboost") != p4_catxgb.get("gpu_preflight", {}).get("catboost", {}).get("version"):
        raise ValueError("Installed CatBoost version differs from reviewed P4 GPU preflight")
    expected_catboost_cfg = p4_model_config("catboost", p3c["model_config"], -1, -1)
    if expected_catboost_cfg != p4_catxgb.get("model_configs", {}).get("catboost"):
        raise ValueError("P5 CatBoost config differs from the reviewed P4 E018 config")
    if p4_catxgb.get("versions") != core_versions or p4_lgbm.get("versions") != core_versions:
        raise ValueError("P4 model environment differs from the reviewed P3C core environment")
    if p4_catxgb.get("status") != "GPU_MODEL_EXPERIMENTS_COMPLETE_PENDING_REVIEW":
        raise ValueError("P4 CatBoost GPU run is not complete")
    if p4_lgbm.get("status") != "GPU_MODEL_EXPERIMENTS_COMPLETE_PENDING_REVIEW":
        raise ValueError("P4 LightGBM GPU run is not complete")
    p4_2, p4_3 = p4_final["p4_2"], p4_final["p4_3"]
    if p4_2.get("status") != "ERROR_COMPLEMENTARITY_DIAGNOSTICS_COMPLETE_PENDING_REVIEW":
        raise ValueError("P4.2 diagnostic run is not in its reviewed completion state")
    if p4_3.get("status") != "ENSEMBLE_FEASIBILITY_COMPLETE_PENDING_REVIEW":
        raise ValueError("P4.3 feasibility run is not complete")
    p4_2_integrity = p4_2.get("input_integrity", {})
    p4_3_integrity = p4_3.get("input_integrity", {})
    expected_oof_hashes = {
        "p3c_oof_sha256": p4_1_inputs["p3c_oof_sha256"],
        "p4_catxgb_oof_sha256": p4_1_inputs["p4_catxgb_oof_sha256"],
        "p4_lgbm_oof_sha256": p4_1_inputs["p4_lgbm_oof_sha256"],
    }
    if p4_2_integrity.get("p4_1_report_sha256") != inputs["p4_1_sha256"]:
        raise ValueError("P4.2 does not reference the reviewed P4.1 report")
    if p4_3_integrity.get("p4_1_report_sha256") != inputs["p4_1_sha256"]:
        raise ValueError("P4.3 does not reference the reviewed P4.1 report")
    if p4_3_integrity.get("p4_2_report_sha256") != inputs["p4_2_sha256"]:
        raise ValueError("P4.3 does not reference the reviewed P4.2 report")
    for key, digest in expected_oof_hashes.items():
        if p4_2_integrity.get(key) != digest or p4_3_integrity.get(key) != digest:
            raise ValueError(f"P4.2/P4.3 OOF lineage mismatch: {key}")
    if p4_2_integrity.get("application_train_sha256") != sha256_file(
        data_dir / "application_train.csv"
    ):
        raise ValueError("application_train.csv differs from the reviewed P4 data")
    frozen_fold_hash = p2["freeze"]["hashes"]["fold_assignments.parquet"]
    if (
        p4_2_integrity.get("fold_assignments_sha256") != frozen_fold_hash
        or p4_3_integrity.get("fold_assignments_sha256") != frozen_fold_hash
    ):
        raise ValueError("P4 fold assignments differ from the P2 freeze")
    if p4_3.get("decision", {}).get("holdout_opened") is not False:
        raise ValueError("P4.3 indicates the holdout was opened")
    shortlist = p4_3.get("p5_screen_candidates", [])
    if len(shortlist) != 9 or p4_3.get("decision", {}).get(
        "p5_ensemble_shortlist_count"
    ) != 9:
        raise ValueError("P4.3 does not contain the reviewed nine-candidate screening grid")
    selected = [
        row for row in shortlist
        if row.get("candidate") == CANDIDATE
        and row.get("candidate_weight") == CANDIDATE_WEIGHT
        and row.get("E015_weight") == REFERENCE_WEIGHT
    ]
    if len(selected) != 1:
        raise ValueError("The frozen 50:50 E015/E018 candidate is absent from P4.3")
    best_screened = max(
        shortlist, key=lambda row: row["delta_vs_E015"]["roc_auc"]
    )
    if best_screened != selected[0]:
        raise ValueError(
            "The frozen P5 candidate is not the top pooled-AUC row in the full P4.3 grid"
        )
    e018_grid = p4_3.get("blend_sensitivity", {}).get("candidate_blends", {}).get(
        CANDIDATE, []
    )
    if not e018_grid:
        raise ValueError("P4.3 E018 fixed-weight grid is missing")
    best_auc_row = max(e018_grid, key=lambda row: row["delta_vs_E015"]["roc_auc"])
    if best_auc_row.get("candidate_weight") != CANDIDATE_WEIGHT:
        raise ValueError("Frozen E018 blend weight is not the highest-AUC P4.3 grid row")
    if best_auc_row.get("p5_screen_pass") is not True:
        raise ValueError("Frozen E018 blend did not pass the P4.3 screening rule")
    fold_counts = selected[0].get("fold_improvement_counts", {})
    if any(
        fold_counts.get(metric) != 5
        for metric in ("roc_auc", "average_precision", "log_loss", "brier")
    ):
        raise ValueError("The selected P5 candidate did not improve all four metrics in 5/5 folds")
    selected_delta = selected[0].get("delta_vs_E015", {})
    if not (
        selected_delta.get("roc_auc", 0) > 0
        and selected_delta.get("average_precision", 0) > 0
        and selected_delta.get("log_loss", 0) < 0
        and selected_delta.get("brier", 0) < 0
    ):
        raise ValueError("The selected P5 candidate's pooled OOF deltas no longer pass P4")
    freeze = _verify_freeze(FREEZE_DIR, p2)
    return {
        "p2": p2,
        "p3a": p3a,
        "p3b": p3b,
        "p3c": p3c,
        "p4_final": p4_final,
        "freeze": freeze,
        "versions": core_versions,
        "catboost_version": version("catboost"),
        "application_train_sha256": sha256_file(data_dir / "application_train.csv"),
        "manifest_sha256": sha256_file(manifest_path),
    }


def _id_indices(all_ids: np.ndarray, wanted_ids: np.ndarray, label: str) -> np.ndarray:
    indices = np.searchsorted(all_ids, wanted_ids)
    if (indices >= all_ids.size).any() or not np.array_equal(all_ids[indices], wanted_ids):
        raise ValueError(f"{label} IDs are not an exact subset of the feature spine")
    return indices.astype(np.int64, copy=False)


def _feature_frame(
    data_dir: Path, feature_names: list[str], split: pl.DataFrame, include_test: bool,
) -> tuple[pl.DataFrame, int]:
    """Read application predictors only; TARGET is intentionally excluded."""
    train_lf = scan(data_dir, "application_train.csv")
    train_schema = train_lf.collect_schema()
    if set(train_schema.names()) - {"SK_ID_CURR", "TARGET"} != set(feature_names):
        raise ValueError("application_train predictor schema differs from P2")
    train = (
        train_lf.select(["SK_ID_CURR", *feature_names])
        .join(split.select("SK_ID_CURR").lazy(), on="SK_ID_CURR", how="inner")
        .sort("SK_ID_CURR")
        .collect(engine="streaming")
    )
    if train.height != 307511 or train["SK_ID_CURR"].n_unique() != train.height:
        raise ValueError("Labelled predictor spine differs from the frozen split")
    if not include_test:
        return train, train.height

    test_lf = scan(data_dir, "application_test.csv")
    if set(test_lf.collect_schema().names()) - {"SK_ID_CURR"} != set(feature_names):
        raise ValueError("application_test predictor schema differs from P2")
    cast_exprs = [
        pl.col(name).cast(train.schema[name], strict=False).alias(name)
        for name in feature_names
    ]
    test = test_lf.select(["SK_ID_CURR", *cast_exprs]).sort("SK_ID_CURR").collect(
        engine="streaming"
    )
    if test.height != 48744 or test["SK_ID_CURR"].n_unique() != test.height:
        raise ValueError("Official test predictor spine changed")
    combined = pl.concat([train, test], how="vertical").sort("SK_ID_CURR")
    if combined["SK_ID_CURR"].n_unique() != combined.height:
        raise ValueError("Train/test application IDs overlap or duplicate")
    return combined, train.height


def _verify_feature_profiles(
    matrices: dict[str, np.ndarray],
    profiles: list[dict],
    p3c: dict,
    dev_indices: np.ndarray,
) -> None:
    """Verify rebuilt Development block schema, coverage and missingness against P3C."""
    previous = {row["block"]: row for row in p3c["block_profiles"]}
    for profile in profiles:
        block = profile["block"]
        if block not in previous:
            raise ValueError(f"Unexpected P5 feature block: {block}")
        expected = previous[block]
        if profile["features"] != expected["features"]:
            raise ValueError(f"P5 feature schema changed: {block}")
        dev = matrices[block][dev_indices]
        observed = {
            "eligible_rows": int(np.sum(dev[:, 0], dtype=np.float64)),
            "covered_applications": int(np.sum(dev[:, -1] > 0)),
            "missing_counts": {
                name: int(np.isnan(dev[:, i]).sum())
                for i, name in enumerate(profile["features"])
            },
        }
        for key in ("eligible_rows", "covered_applications", "missing_counts"):
            if observed[key] != expected[key]:
                raise ValueError(f"P5 Development feature profile differs: {block}/{key}")


def encode_categories(
    raw_categories: list[list],
    fit_indices: np.ndarray,
) -> list[np.ndarray]:
    """Fit sorted categorical vocabularies on fit rows; unseen/null values become NaN."""
    encoded_columns = []
    for values in raw_categories:
        vocabulary = sorted({
            values[int(index)]
            for index in fit_indices
            if values[int(index)] is not None
        })
        mapping = {value: index for index, value in enumerate(vocabulary)}
        encoded = np.fromiter(
            (mapping.get(value, -1) for value in values),
            dtype=np.float32,
            count=len(values),
        )
        encoded[encoded < 0] = np.nan
        encoded_columns.append(encoded)
    return encoded_columns


def acquire_prediction_freeze(
    run_id: str,
    prediction_sha256: str,
    protocol_sha256: str,
    holdout_ids_sha256: str,
) -> Path:
    """Atomically register the only prediction set eligible for Holdout adjudication."""
    freeze_path = FREEZE_DIR / "p5_predictions_frozen.json"
    freeze_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol_version": P5_VERSION,
        "run_id": run_id,
        "prediction_sha256": prediction_sha256,
        "protocol_sha256": protocol_sha256,
        "holdout_ids_sha256": holdout_ids_sha256,
        "created_at": datetime.now(UTC).isoformat(),
        "scope": "workspace-wide for this local repository checkout; not cross-clone",
        "warning": "Do not replace; only this frozen prediction set may be adjudicated.",
    }
    try:
        with freeze_path.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)
    except FileExistsError as exc:
        existing = _read_json(freeze_path)
        raise FileExistsError(
            f"P5 predictions already frozen by run {existing.get('run_id')}; "
            "a second prediction run is prohibited."
        ) from exc
    return freeze_path


def verify_prediction_freeze(
    run_id: str,
    prediction_sha256: str,
    protocol_sha256: str,
    holdout_ids_sha256: str,
) -> Path:
    freeze_path = FREEZE_DIR / "p5_predictions_frozen.json"
    frozen = _read_json(freeze_path)
    expected = {
        "run_id": run_id,
        "prediction_sha256": prediction_sha256,
        "protocol_sha256": protocol_sha256,
        "holdout_ids_sha256": holdout_ids_sha256,
    }
    if any(frozen.get(key) != value for key, value in expected.items()):
        raise ValueError("P5 run does not match the single frozen Holdout prediction set")
    return freeze_path


def acquire_holdout_lock(run_id: str, prediction_sha256: str, protocol_sha256: str) -> Path:
    """Atomically consume the one-shot Holdout across all run IDs in this checkout."""
    if (FREEZE_DIR / "p5_holdout_access.json").exists():
        raise FileExistsError("Locked Holdout already consumed by the recorded local P5 run")
    lock_path = FREEZE_DIR / "p5_holdout_consumed.json"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol_version": P5_VERSION,
        "run_id": run_id,
        "prediction_sha256": prediction_sha256,
        "protocol_sha256": protocol_sha256,
        "created_at": datetime.now(UTC).isoformat(),
        "scope": "workspace-wide for this local repository checkout; not cross-clone",
        "warning": "Do not delete or reuse; the locked Holdout has been consumed.",
    }
    try:
        with lock_path.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)
    except FileExistsError as exc:
        existing = _read_json(lock_path)
        raise FileExistsError(
            f"Locked Holdout already consumed by P5 run {existing.get('run_id')}; "
            "a second adjudication is prohibited."
        ) from exc
    return lock_path


def build_feature_arrays(
    data_dir: Path,
    frame: pl.DataFrame,
    application_features: list[str],
    p3c: dict,
    fit_ids: np.ndarray,
    profile_ids: np.ndarray,
    target_ids: np.ndarray,
) -> dict:
    """Rebuild E015 features; fit_ids controls encodings, profile_ids audit P3C dev."""
    names = list(application_features)
    if not names:
        raise ValueError("P3C does not contain the P2 application feature list")
    if set(frame.columns) != {"SK_ID_CURR", *names}:
        raise ValueError("P5 application feature frame differs from P2 feature list")
    ids = frame["SK_ID_CURR"].to_numpy()
    if ids.size != frame.height or not np.all(ids[:-1] < ids[1:]):
        raise ValueError("Feature spine must be sorted and unique")
    fit_idx = _id_indices(ids, fit_ids, "Model-fit")
    profile_idx = _id_indices(ids, profile_ids, "P3C development-profile")
    target_idx = _id_indices(ids, target_ids, "Prediction")
    numeric = [name for name in names if frame.schema[name].is_numeric()]
    categorical = [name for name in names if name not in numeric]
    if not numeric or not categorical:
        raise ValueError("Unexpected numeric/categorical application partition")

    base = numeric_arrays(frame, numeric)
    raw_categories = [frame[name].to_list() for name in categorical]
    category_strings = [
        np.asarray(
            ["M:" if value is None else "V:" + str(value) for value in values],
            dtype=object,
        )
        for values in raw_categories
    ]
    ratios = ratio_features(base, numeric)

    spine = frame.select("SK_ID_CURR")
    tables, profiles = build_blocks(data_dir, spine)
    for name, entity, date, stream in behavior_inputs(data_dir, spine):
        widths = (90, 365) if name == "INST" else (3, 12)
        for width in widths:
            prefix = f"W_{name}_{width}"
            tables[prefix], profile = recent(stream, spine, prefix, entity, date, width)
            profiles.append(profile)

    blocks = BLOCKS + WINDOWS
    expected_e015 = next(
        row for row in p3c["summary"] if row["experiment"] == REFERENCE
    )
    if tuple(expected_e015["blocks"]) != blocks:
        raise ValueError("E015 relational block order changed")
    matrices: dict[str, np.ndarray] = {}
    for profile in profiles:
        block = profile["block"]
        if block not in blocks:
            continue
        table = tables.pop(block)
        if not table["SK_ID_CURR"].equals(spine["SK_ID_CURR"]):
            raise ValueError(f"Feature alignment changed: {block}")
        matrix = table.drop("SK_ID_CURR").to_numpy().astype(np.float32, copy=False)
        if np.isinf(matrix).any():
            raise ValueError(f"Infinite feature in {block}")
        matrices[block] = matrix
    if set(matrices) != set(blocks):
        raise ValueError("One or more E015 history blocks were not rebuilt")
    _verify_feature_profiles(matrices, profiles, p3c, profile_idx)

    fields = numeric + categorical + list(ratios) + [
        feature for block in blocks
        for feature in next(p for p in profiles if p["block"] == block)["features"]
    ]
    if len(fields) != 289 or len(set(fields)) != 289:
        raise ValueError(f"E015 feature schema changed: expected 289, found {len(fields)}")
    if expected_e015.get("features") != len(fields):
        raise ValueError("P3C E015 feature count differs from the rebuilt schema")

    # Fit category vocabularies on fit rows only. Unknown target values -> NaN.
    category_codes = encode_categories(raw_categories, fit_idx)

    cat_idx = list(range(len(numeric), len(numeric) + len(categorical)))

    def assemble(indices: np.ndarray) -> np.ndarray:
        parts = [
            base[indices],
            *[codes[indices, None] for codes in category_codes],
            *[values[indices, None] for values in ratios.values()],
            *[matrices[block][indices] for block in blocks],
        ]
        result = np.column_stack(parts).astype(np.float32, copy=False)
        if np.isinf(result).any():
            raise ValueError("Infinite value in assembled E015 matrix")
        return result

    return {
        "ids": ids,
        "fit_indices": fit_idx,
        "profile_indices": profile_idx,
        "target_indices": target_idx,
        "train_matrix": assemble(fit_idx),
        "target_matrix": assemble(target_idx),
        "train_categories": [values[fit_idx] for values in category_strings],
        "target_categories": [values[target_idx] for values in category_strings],
        "categorical_indices": cat_idx,
        "feature_names": fields,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "blocks": list(blocks),
        "profile_count": len(profiles),
    }


def _catboost_frame(matrix: np.ndarray, categories: list[np.ndarray],
                    cat_indices: list[int]):
    import pandas as pd

    frame = pd.DataFrame(matrix)
    for j, column_index in enumerate(cat_indices):
        frame[column_index] = categories[j]
    return frame


def _validate_predictions(values: np.ndarray, expected_rows: int, label: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size != expected_rows:
        raise ValueError(f"{label} prediction shape mismatch")
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError(f"{label} contains invalid probabilities")
    return values


def _gpu_preflight() -> dict:
    from catboost.utils import get_gpu_device_count

    count = int(get_gpu_device_count())
    if count < 1:
        raise RuntimeError("CatBoost GPU is unavailable; no CPU fallback is permitted")
    return {"catboost_gpu_device_count": count, "catboost_task_type": "GPU"}


def _fit_models(
    arrays: dict,
    y_train: np.ndarray,
    output_dir: Path,
    p3c: dict,
    include_catboost: bool = True,
) -> tuple[dict[str, np.ndarray], dict]:
    X_train, X_valid = arrays["train_matrix"], arrays["target_matrix"]
    cat_idx = arrays["categorical_indices"]
    if X_train.shape[1] != 289 or X_valid.shape[1] != 289:
        raise ValueError("E015/E018 must receive the frozen 289-column feature matrix")
    if len(y_train) != X_train.shape[0] or set(np.unique(y_train)) != {0, 1}:
        raise ValueError("Training labels are incompatible with Development matrix")

    predictions: dict[str, np.ndarray] = {}
    gpu_info = _gpu_preflight() if include_catboost else None
    metadata: dict[str, Any] = {"models": {}, "gpu_preflight": gpu_info}

    # E015 is intentionally CPU LightGBM: this exactly preserves the reviewed P3C
    # Champion backend/configuration. Replacing it with GPU E020 would change the
    # model definition after P4 and invalidate the selected OOF blend evidence.
    lightgbm_cfg = dict(p3c["model_config"])
    if any(key in lightgbm_cfg for key in ("device", "device_type", "gpu_platform_id")):
        raise ValueError("P3C E015 reference config unexpectedly requests a GPU backend")
    tick = time.perf_counter()
    print("[P5] Fitting E015_recent (reference LightGBM CPU)...", flush=True)
    lightgbm_model = lgb.LGBMClassifier(**lightgbm_cfg)
    lightgbm_model.fit(X_train, y_train, categorical_feature=cat_idx)
    if str(lightgbm_model.booster_.params.get("device_type", "cpu")).lower() != "cpu":
        raise RuntimeError("E015 reference backend changed; expected CPU LightGBM")
    p_ref = _validate_predictions(
        lightgbm_model.predict_proba(X_valid)[:, 1], X_valid.shape[0], REFERENCE
    )
    lightgbm_path = output_dir / "E015_recent_lightgbm_cpu.txt"
    lightgbm_model.booster_.save_model(str(lightgbm_path))
    metadata["models"][REFERENCE] = {
        "backend": "CPU",
        "config": lightgbm_cfg,
        "trees": int(lightgbm_model.n_estimators_),
        "seconds": time.perf_counter() - tick,
        "model_path": str(lightgbm_path),
        "model_sha256": sha256_file(lightgbm_path),
    }
    predictions[REFERENCE] = p_ref
    del lightgbm_model

    if include_catboost:
        catboost_cfg = p4_model_config("catboost", p3c["model_config"], -1, -1)
        X_train_cb = _catboost_frame(
            X_train, arrays["train_categories"], cat_idx
        )
        X_valid_cb = _catboost_frame(
            X_valid, arrays["target_categories"], cat_idx
        )
        from catboost import CatBoostClassifier

        tick = time.perf_counter()
        print("[P5] Fitting E018_catboost_gpu (RTX GPU)...", flush=True)
        catboost_model = CatBoostClassifier(**catboost_cfg)
        catboost_model.fit(X_train_cb, y_train, cat_features=cat_idx)
        task_type = str(catboost_model.get_all_params().get("task_type", "")).upper()
        if task_type != "GPU":
            raise RuntimeError(f"E018 did not train on GPU (task_type={task_type})")
        p_candidate = _validate_predictions(
            catboost_model.predict_proba(X_valid_cb)[:, 1], X_valid_cb.shape[0], CANDIDATE
        )
        catboost_path = output_dir / "E018_catboost_gpu.cbm"
        catboost_model.save_model(str(catboost_path))
        metadata["models"][CANDIDATE] = {
            "backend": "GPU",
            "config": catboost_cfg,
            "task_type": task_type,
            "trees": int(catboost_model.tree_count_),
            "seconds": time.perf_counter() - tick,
            "model_path": str(catboost_path),
            "model_sha256": sha256_file(catboost_path),
        }
        predictions[CANDIDATE] = p_candidate
        del catboost_model, X_train_cb, X_valid_cb

    return predictions, metadata


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def _protocol_payload(lineage: dict, feature_names: list[str], config_hashes: dict) -> dict:
    return {
        "protocol_version": P5_VERSION,
        "validation_version": lineage["p2"]["freeze"]["version"],
        "data_version": lineage["p2"]["freeze"]["data_version"],
        "environment": {
            **lineage["versions"],
            "catboost": lineage["catboost_version"],
        },
        "primary_reference": REFERENCE,
        "primary_candidate": CANDIDATE,
        "weights": {
            REFERENCE: REFERENCE_WEIGHT,
            CANDIDATE: CANDIDATE_WEIGHT,
        },
        "candidate_basis": (
            "P4.3 fixed-weight sensitivity: the E018 50% + E015 50% blend was the "
            "highest pooled-ROC-AUC row across all nine predeclared blends; all four "
            "pooled metrics improved and all four metrics improved in 5/5 folds. "
            "One candidate only is carried to the locked holdout. This selection is "
            "development-OOF model selection and is not an unbiased OOF estimate."
        ),
        "primary_metric": "roc_auc",
        "primary_test": "paired DeLong 95% CI for candidate blend minus E015",
        "secondary_metrics": ["average_precision", "log_loss", "brier"],
        "secondary_uncertainty": "paired stratified bootstrap percentile 95% intervals",
        "bootstrap": {"replicates": 1000, "seed": SEED, "strata": "TARGET class"},
        "decision_rule": (
            "Confirm the 50:50 blend only if its paired DeLong 95% CI lower bound "
            "for ROC-AUC improvement is strictly above zero. Otherwise retain E015. "
            "Do not tune weights, features, calibration or thresholds on Holdout."
        ),
        "holdout_policy": {
            "one_prediction_run": True,
            "one_adjudication_run": True,
            "no_holdout_tuning": True,
            "no_holdout_calibration": True,
            "no_alternative_blend_grid": True,
        },
        "feature_count": len(feature_names),
        "feature_schema_sha256": hashlib.sha256(
            json.dumps(feature_names, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "input_code_and_config_hashes": config_hashes,
        "holdout_target_read_before_predictions_frozen": False,
    }


def _run_prepare(data_dir: Path, manifest: Path, bootstrap_replicates: int) -> str:
    if bootstrap_replicates != 1000:
        raise ValueError("P5 protocol freezes bootstrap_replicates=1000")
    start = time.perf_counter()
    if (FREEZE_DIR / "p5_holdout_access.json").exists():
        raise RuntimeError("Locked Holdout already consumed by the recorded local P5 run")
    if (FREEZE_DIR / "p5_holdout_consumed.json").exists():
        lock = _read_json(FREEZE_DIR / "p5_holdout_consumed.json")
        raise RuntimeError(
            f"Locked Holdout already consumed by P5 run {lock.get('run_id')}; "
            "new P5 model experiments require a new validation protocol."
        )
    if (FREEZE_DIR / "p5_predictions_frozen.json").exists():
        frozen = _read_json(FREEZE_DIR / "p5_predictions_frozen.json")
        raise RuntimeError(
            f"P5 predictions already frozen by run {frozen.get('run_id')}; "
            "a second prediction run is prohibited."
        )
    lineage = verify_lineage(data_dir, manifest)
    split = lineage["freeze"]["split"]
    assignments = lineage["freeze"]["assignments"]
    holdout = lineage["freeze"]["holdout"]
    p2, p3c = lineage["p2"], lineage["p3c"]
    dev_ids = assignments["SK_ID_CURR"].to_numpy()
    hold_ids = holdout["SK_ID_CURR"].to_numpy()

    print("[P5] Loading application predictors only; TARGET excluded...", flush=True)
    frame, train_rows = _feature_frame(data_dir, p2["features"], split, include_test=False)
    arrays = build_feature_arrays(
        data_dir, frame, p2["features"], p3c, dev_ids, dev_ids, hold_ids
    )
    del frame
    target_frame = (
        scan(data_dir, "application_train.csv")
        .select("SK_ID_CURR", "TARGET")
        .join(assignments.lazy(), on="SK_ID_CURR", how="inner")
        .sort("SK_ID_CURR")
        .collect(engine="streaming")
    )
    if target_frame.height != len(dev_ids):
        raise ValueError("Development-only TARGET join changed row count")
    y_dev = target_frame["TARGET"].to_numpy().astype(np.int8, copy=False)
    if int(y_dev.sum()) != 19860:
        raise ValueError("Development-only positive count changed")
    if set(np.unique(y_dev)) != {0, 1}:
        raise ValueError("Development labels must contain both classes")
    del target_frame

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = EXPERIMENT_DIR / f"P5-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    protocol_path = run_dir / "protocol.json"
    config_hashes = _source_hashes()
    protocol = _protocol_payload(lineage, arrays["feature_names"], config_hashes)
    _write_json(protocol_path, protocol)
    try:
        hardware = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"], text=True,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        hardware = None

    result: dict[str, Any] = {
        "status": "BLOCKED",
        "run_id": run_id,
        "protocol_version": P5_VERSION,
        "protocol_path": str(protocol_path),
        "protocol_sha256": sha256_file(protocol_path),
        "validation_version": lineage["p2"]["freeze"]["version"],
        "data_version": lineage["p2"]["freeze"]["data_version"],
        "environment": {
            **lineage["versions"],
            "catboost": lineage["catboost_version"],
        },
        "application_train_sha256": lineage["application_train_sha256"],
        "manifest_sha256": lineage["manifest_sha256"],
        "freeze_hashes": lineage["p2"]["freeze"]["hashes"],
        "p4_final_sha256": P4_FINAL_SHA256,
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "hardware": hardware,
        "development_rows": int(len(dev_ids)),
        "development_positive": int(y_dev.sum()),
        "holdout_rows": int(len(hold_ids)),
        "all_labelled_predictor_rows": int(train_rows),
        "feature_count": len(arrays["feature_names"]),
        "feature_names": arrays["feature_names"],
        "feature_blocks": arrays["blocks"],
        "development_feature_profiles_reconciled": True,
        "models": {},
        "holdout_target_read": False,
        "holdout_evaluated": False,
        "test_predictions_generated": False,
        "elapsed_seconds_before_fit": time.perf_counter() - start,
    }
    try:
        predictions, fit_metadata = _fit_models(
            arrays, y_dev, run_dir, p3c, include_catboost=True
        )
        blend = (
            REFERENCE_WEIGHT * predictions[REFERENCE]
            + CANDIDATE_WEIGHT * predictions[CANDIDATE]
        )
        holdout_predictions = pl.DataFrame({
            "SK_ID_CURR": hold_ids,
            REFERENCE: predictions[REFERENCE],
            CANDIDATE: predictions[CANDIDATE],
            "ensemble_50_50": blend,
        })
        if holdout_predictions["SK_ID_CURR"].n_unique() != len(hold_ids):
            raise ValueError("Duplicate Holdout prediction IDs")
        prediction_path = run_dir / PREDICTION_NAME
        holdout_predictions.write_parquet(prediction_path)
        prediction_sha256 = sha256_file(prediction_path)
        prediction_freeze_path = acquire_prediction_freeze(
            run_id,
            prediction_sha256,
            result["protocol_sha256"],
            lineage["p2"]["freeze"]["hashes"]["locked_holdout_ids.parquet"],
        )
        result.update({
            "status": "HOLDOUT_PREDICTIONS_FROZEN_PENDING_ADJUDICATION",
            "models": fit_metadata["models"],
            "gpu_preflight": fit_metadata["gpu_preflight"],
            "holdout_predictions_path": str(prediction_path),
            "holdout_predictions_sha256": prediction_sha256,
            "prediction_freeze_path": str(prediction_freeze_path),
            "holdout_prediction_columns": holdout_predictions.columns,
            "holdout_ids_sha256": lineage["p2"]["freeze"]["hashes"][
                "locked_holdout_ids.parquet"
            ],
            "feature_schema_sha256": protocol["feature_schema_sha256"],
            "elapsed_seconds": time.perf_counter() - start,
            "holdout_target_read": False,
            "holdout_evaluated": False,
            "test_predictions_generated": False,
        })
    except Exception as exc:
        result["status"] = "FAILED"
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        _write_json(run_dir / "run.json", result)
        print(f"[P5] {result['status']}; run directory: {run_dir}", flush=True)
    return run_id


def primary_decision(delta_auc: float, ci_lower: float) -> str:
    """Pre-specified one-shot Holdout decision rule."""
    if delta_auc > 0 and ci_lower > 0:
        return "ENSEMBLE_CONFIRMED_PRIMARY"
    return "E015_RETAINED_NO_HOLDOUT_CONFIRMATION"


def _paired_bootstrap(
    y: np.ndarray,
    reference: np.ndarray,
    candidate: np.ndarray,
    replicates: int,
    seed: int,
) -> dict:
    if replicates < 100:
        raise ValueError("At least 100 bootstrap replicates are required")
    y = np.asarray(y, dtype=np.int8)
    reference = _validate_predictions(reference, y.size, "reference")
    candidate = _validate_predictions(candidate, y.size, "candidate")
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    if pos.size < 2 or neg.size < 2:
        raise ValueError("Both holdout classes need at least two rows")
    rng = np.random.default_rng(seed)
    metric_names = ("roc_auc", "average_precision", "log_loss", "brier")
    deltas = {name: np.empty(replicates, dtype=np.float64) for name in metric_names}
    for b in range(replicates):
        sample = np.concatenate([
            rng.choice(pos, size=pos.size, replace=True),
            rng.choice(neg, size=neg.size, replace=True),
        ])
        ys = y[sample]
        p0, p1 = reference[sample], candidate[sample]
        deltas["roc_auc"][b] = roc_auc_score(ys, p1) - roc_auc_score(ys, p0)
        deltas["average_precision"][b] = (
            average_precision_score(ys, p1) - average_precision_score(ys, p0)
        )
        deltas["log_loss"][b] = (
            log_loss(ys, p1, labels=[0, 1]) - log_loss(ys, p0, labels=[0, 1])
        )
        deltas["brier"][b] = (
            brier_score_loss(ys, p1) - brier_score_loss(ys, p0)
        )
    return {
        "replicates": replicates,
        "seed": seed,
        "resampling": "paired; stratified by TARGET class; same sampled rows for both models",
        "deltas_candidate_minus_reference": {
            name: {
                "ci_95_percentile": [
                    float(np.quantile(values, 0.025)),
                    float(np.quantile(values, 0.975)),
                ],
                "probability_delta_positive": float(np.mean(values > 0)),
                "median": float(np.median(values)),
            }
            for name, values in deltas.items()
        },
    }


def _run_adjudicate(
    run_id: str, data_dir: Path, manifest: Path, bootstrap_replicates: int,
) -> Path:
    run_dir = EXPERIMENT_DIR / f"P5-{run_id}"
    run_path = run_dir / "run.json"
    run = _read_json(run_path)
    if run.get("run_id") != run_id:
        raise ValueError("P5 run ID does not match its artifact directory")
    if run.get("status") != "HOLDOUT_PREDICTIONS_FROZEN_PENDING_ADJUDICATION":
        raise ValueError("P5 run is not in the frozen-predictions state")
    adjudication_path = run_dir / ADJUDICATION_NAME
    if adjudication_path.exists():
        raise FileExistsError(
            "Holdout adjudication already exists. The locked holdout must not be evaluated twice."
        )
    lineage = verify_lineage(data_dir, manifest)
    if run.get("application_train_sha256") != lineage["application_train_sha256"]:
        raise ValueError("application_train.csv changed after Holdout predictions were frozen")
    if run.get("manifest_sha256") != lineage["manifest_sha256"]:
        raise ValueError("Data manifest changed after Holdout predictions were frozen")
    protocol_path = _resolve(run["protocol_path"])
    if protocol_path != run_dir / "protocol.json":
        raise ValueError("P5 protocol path is outside the selected run directory")
    _require_hash(protocol_path, run["protocol_sha256"], "P5 protocol")
    protocol = _read_json(protocol_path)
    _verify_protocol_inputs(protocol)
    _verify_holdout_policy(protocol)
    if (
        protocol.get("protocol_version") != P5_VERSION
        or protocol.get("primary_reference") != REFERENCE
        or protocol.get("primary_candidate") != CANDIDATE
        or protocol.get("weights") != {
            REFERENCE: REFERENCE_WEIGHT, CANDIDATE: CANDIDATE_WEIGHT
        }
        or protocol.get("feature_count") != 289
        or protocol.get("feature_schema_sha256") != run.get("feature_schema_sha256")
        or protocol.get("holdout_policy", {}).get("one_adjudication_run") is not True
        or protocol.get("bootstrap", {}).get("replicates") != bootstrap_replicates
        or protocol.get("bootstrap", {}).get("seed") != SEED
    ):
        raise ValueError("P5 frozen protocol does not match the adjudication implementation")
    prediction_path = _resolve(run["holdout_predictions_path"])
    if prediction_path != run_dir / PREDICTION_NAME:
        raise ValueError("Holdout prediction path is outside the selected run directory")
    _require_hash(prediction_path, run["holdout_predictions_sha256"], "Holdout predictions")
    predictions = pl.read_parquet(prediction_path).sort("SK_ID_CURR")
    holdout = lineage["freeze"]["holdout"]
    if run.get("holdout_ids_sha256") != lineage["p2"]["freeze"]["hashes"][
        "locked_holdout_ids.parquet"
    ]:
        raise ValueError("Frozen Holdout ID hash differs from the prediction run")
    if run.get("p4_final_sha256") != P4_FINAL_SHA256:
        raise ValueError("P4 Final lineage hash differs from the prediction run")
    verify_prediction_freeze(
        run_id,
        run["holdout_predictions_sha256"],
        run["protocol_sha256"],
        run["holdout_ids_sha256"],
    )
    if predictions.columns != ["SK_ID_CURR", REFERENCE, CANDIDATE, "ensemble_50_50"]:
        raise ValueError("Unexpected Holdout prediction schema")
    if not predictions["SK_ID_CURR"].equals(holdout["SK_ID_CURR"]):
        raise ValueError("Holdout prediction IDs differ from frozen Holdout IDs")
    if predictions.height != 61503:
        raise ValueError("Holdout prediction row count changed")

    # Atomically consume the Holdout before the first and only TARGET read.
    acquire_holdout_lock(
        run_id, run["holdout_predictions_sha256"], run["protocol_sha256"]
    )
    labels = (
        scan(data_dir, "application_train.csv")
        .select("SK_ID_CURR", "TARGET")
        .join(holdout.lazy(), on="SK_ID_CURR", how="inner")
        .sort("SK_ID_CURR")
        .collect(engine="streaming")
    )
    if labels.height != predictions.height or not labels["SK_ID_CURR"].equals(
        predictions["SK_ID_CURR"]
    ):
        raise ValueError("Holdout TARGET join is not one-to-one with frozen predictions")
    y = labels["TARGET"].to_numpy().astype(np.int8, copy=False)
    if int(y.sum()) != 4965 or set(np.unique(y)) != {0, 1}:
        raise ValueError("Locked Holdout class counts differ from the frozen split")
    p_ref = _validate_predictions(predictions[REFERENCE].to_numpy(), len(y), REFERENCE)
    p_cb = _validate_predictions(predictions[CANDIDATE].to_numpy(), len(y), CANDIDATE)
    p_blend = _validate_predictions(
        predictions["ensemble_50_50"].to_numpy(), len(y), "ensemble_50_50"
    )
    expected_blend = REFERENCE_WEIGHT * p_ref + CANDIDATE_WEIGHT * p_cb
    if not np.allclose(p_blend, expected_blend, rtol=0, atol=1e-12):
        raise ValueError("Frozen 50:50 blend does not reconcile with component predictions")

    ref_metrics = risk_metrics(y, p_ref)
    blend_metrics = risk_metrics(y, p_blend)
    delta_metrics = {key: blend_metrics[key] - ref_metrics[key] for key in ref_metrics}
    delong = delong_auc_difference(y, p_ref, p_blend)
    delong["method"] = "paired DeLong; asymptotic; locked Holdout; one pre-specified comparison"
    bootstrap = _paired_bootstrap(
        y, p_ref, p_blend, bootstrap_replicates, SEED
    )
    decision = primary_decision(delta_metrics["roc_auc"], delong["ci_95"][0])
    confirmed = decision == "ENSEMBLE_CONFIRMED_PRIMARY"
    result = {
        "status": "HOLDOUT_ADJUDICATION_COMPLETE",
        "run_id": run_id,
        "protocol_version": P5_VERSION,
        "population": {
            "rows": int(y.size),
            "positive": int(y.sum()),
            "negative": int(y.size - y.sum()),
        },
        "reference": REFERENCE,
        "candidate": CANDIDATE,
        "weights": {REFERENCE: REFERENCE_WEIGHT, CANDIDATE: CANDIDATE_WEIGHT},
        "metrics": {
            REFERENCE: ref_metrics,
            "ensemble_50_50": blend_metrics,
            "delta_ensemble_minus_reference": delta_metrics,
        },
        "primary_test": {
            "metric": "roc_auc",
            "paired_delong": delong,
            "decision_rule": (
                "Ensemble confirmed only when delta AUC > 0 and paired DeLong "
                "95% CI lower bound > 0."
            ),
            "confirmed": confirmed,
        },
        "secondary_uncertainty": bootstrap,
        "secondary_interpretation": {
            "log_loss_improved_point_estimate": delta_metrics["log_loss"] < 0,
            "brier_improved_point_estimate": delta_metrics["brier"] < 0,
            "note": "Secondary metrics are reported, not used to retune the primary candidate.",
        },
        "decision": decision,
        "holdout_opened": True,
        "holdout_target_read": True,
        "holdout_evaluated": True,
        "holdout_reuse_prohibited": True,
        "prediction_sha256": run["holdout_predictions_sha256"],
        "protocol_sha256": run["protocol_sha256"],
        "application_train_sha256": lineage["application_train_sha256"],
        "freeze_hashes": lineage["p2"]["freeze"]["hashes"],
        "bootstrap_replicates": bootstrap_replicates,
        "created_at": datetime.now(UTC).isoformat(),
    }
    _write_json(adjudication_path, result)
    print(f"[P5] Holdout adjudication complete: {decision}", flush=True)
    print(f"[P5] Aggregate report: {adjudication_path}", flush=True)
    return adjudication_path


def _run_final_refit(
    run_id: str, data_dir: Path, manifest: Path,
) -> Path:
    run_dir = EXPERIMENT_DIR / f"P5-{run_id}"
    adjudication_path = run_dir / ADJUDICATION_NAME
    adjudication = _read_json(adjudication_path)
    run = _read_json(run_dir / "run.json")
    if run.get("status") != "HOLDOUT_PREDICTIONS_FROZEN_PENDING_ADJUDICATION":
        raise ValueError("The original P5 prediction run is not frozen")
    if run.get("run_id") != run_id:
        raise ValueError("P5 run ID does not match its artifact directory")
    protocol_path = _resolve(run["protocol_path"])
    prediction_path = _resolve(run["holdout_predictions_path"])
    if protocol_path != run_dir / "protocol.json" or prediction_path != run_dir / PREDICTION_NAME:
        raise ValueError("Frozen P5 artifacts are outside the selected run directory")
    _require_hash(protocol_path, run["protocol_sha256"], "P5 protocol")
    _require_hash(prediction_path, run["holdout_predictions_sha256"], "frozen Holdout predictions")
    protocol = _read_json(protocol_path)
    _verify_protocol_inputs(protocol)
    _verify_holdout_policy(protocol)
    if (
        protocol.get("protocol_version") != P5_VERSION
        or protocol.get("primary_reference") != REFERENCE
        or protocol.get("primary_candidate") != CANDIDATE
        or protocol.get("weights") != {
            REFERENCE: REFERENCE_WEIGHT, CANDIDATE: CANDIDATE_WEIGHT
        }
        or protocol.get("feature_count") != 289
        or protocol.get("feature_schema_sha256") != run.get("feature_schema_sha256")
    ):
        raise ValueError("Frozen P5 protocol does not match the final-refit implementation")
    if (
        adjudication.get("run_id") != run_id
        or adjudication.get("prediction_sha256") != run.get("holdout_predictions_sha256")
        or adjudication.get("protocol_sha256") != run.get("protocol_sha256")
    ):
        raise ValueError("Adjudication does not match the frozen P5 run")
    if adjudication.get("status") != "HOLDOUT_ADJUDICATION_COMPLETE":
        raise ValueError("A completed Holdout adjudication is required before final refit")
    if adjudication.get("holdout_reuse_prohibited") is not True:
        raise ValueError("Holdout-use restriction is missing")
    if adjudication.get("holdout_opened") is not True:
        raise ValueError("Holdout-opened status is missing")
    expected_decision = primary_decision(
        adjudication["metrics"]["delta_ensemble_minus_reference"]["roc_auc"],
        adjudication["primary_test"]["paired_delong"]["ci_95"][0],
    )
    if adjudication.get("decision") != expected_decision:
        raise ValueError("Recorded decision does not follow the frozen P5 primary rule")
    verify_prediction_freeze(
        run_id,
        run["holdout_predictions_sha256"],
        run["protocol_sha256"],
        run["holdout_ids_sha256"],
    )
    lock_path = FREEZE_DIR / "p5_holdout_consumed.json"
    lock = _read_json(lock_path)
    if (
        lock.get("run_id") != run_id
        or lock.get("prediction_sha256") != run.get("holdout_predictions_sha256")
        or lock.get("protocol_sha256") != run.get("protocol_sha256")
    ):
        raise ValueError("Global Holdout lock does not match this frozen P5 run")
    output_path = run_dir / "final_refit.json"
    if output_path.exists():
        raise FileExistsError("Final refit already exists; do not overwrite a frozen submission")
    lineage = verify_lineage(data_dir, manifest)
    p2, p3c = lineage["p2"], lineage["p3c"]
    if adjudication.get("application_train_sha256") != lineage["application_train_sha256"]:
        raise ValueError("Training data changed after Holdout adjudication")
    if adjudication.get("freeze_hashes") != p2["freeze"]["hashes"]:
        raise ValueError("Validation freeze changed after Holdout adjudication")

    decision = adjudication["decision"]
    use_ensemble = decision == "ENSEMBLE_CONFIRMED_PRIMARY"
    if decision not in ("ENSEMBLE_CONFIRMED_PRIMARY", "E015_RETAINED_NO_HOLDOUT_CONFIRMATION"):
        raise ValueError(f"Unexpected P5 adjudication decision: {decision}")

    print("[P5] Loading full labelled train and official test predictors...", flush=True)
    split = lineage["freeze"]["split"]
    frame, train_rows = _feature_frame(
        data_dir, p2["features"], split, include_test=True
    )
    train_ids = (
        scan(data_dir, "application_train.csv")
        .select("SK_ID_CURR")
        .sort("SK_ID_CURR")
        .collect(engine="streaming")["SK_ID_CURR"]
        .to_numpy()
    )
    test_ids = (
        scan(data_dir, "application_test.csv")
        .select("SK_ID_CURR")
        .sort("SK_ID_CURR")
        .collect(engine="streaming")["SK_ID_CURR"]
        .to_numpy()
    )
    if train_rows != 307511 or test_ids.size != 48744:
        raise ValueError("Final train/test population changed")
    targets = (
        scan(data_dir, "application_train.csv")
        .select("SK_ID_CURR", "TARGET")
        .sort("SK_ID_CURR")
        .collect(engine="streaming")
    )
    if targets.height != train_ids.size or int(targets["TARGET"].sum()) != 24825:
        raise ValueError("Full labelled target population changed")
    y_train = targets["TARGET"].to_numpy().astype(np.int8, copy=False)
    if not np.array_equal(targets["SK_ID_CURR"].to_numpy(), train_ids):
        raise ValueError("Full train TARGET alignment changed")
    dev_ids = lineage["freeze"]["assignments"]["SK_ID_CURR"].to_numpy()
    arrays = build_feature_arrays(
        data_dir, frame, p2["features"], p3c, train_ids, dev_ids, test_ids
    )
    del frame, targets
    X_train, X_test = arrays["train_matrix"], arrays["target_matrix"]
    if X_train.shape[0] != 307511 or X_test.shape[0] != 48744:
        raise ValueError("Final feature matrix population changed")

    run_output = run_dir / "final_models"
    run_output.mkdir(parents=True, exist_ok=False)
    predictions, model_metadata = _fit_models(
        arrays, y_train, run_output, p3c, include_catboost=use_ensemble
    )
    if use_ensemble:
        test_prediction = (
            REFERENCE_WEIGHT * predictions[REFERENCE]
            + CANDIDATE_WEIGHT * predictions[CANDIDATE]
        )
        model_choice = "E015_recent + E018_catboost_gpu (50:50)"
    else:
        test_prediction = predictions[REFERENCE]
        model_choice = REFERENCE

    test_prediction = _validate_predictions(test_prediction, len(test_ids), "official test")
    sample = scan(data_dir, "sample_submission.csv").collect(engine="streaming")
    if sample.columns != ["SK_ID_CURR", "TARGET"]:
        raise ValueError("Unexpected sample_submission schema")
    if sample.height != len(test_ids) or sample["SK_ID_CURR"].n_unique() != sample.height:
        raise ValueError("sample_submission population changed")
    mapping = dict(zip(test_ids.tolist(), test_prediction.tolist(), strict=True))
    sample_ids = sample["SK_ID_CURR"].to_list()
    if set(sample_ids) != set(mapping):
        raise ValueError("Official test IDs do not match sample_submission")
    submission_values = np.fromiter(
        (mapping[identifier] for identifier in sample_ids),
        dtype=np.float64,
        count=len(sample_ids),
    )
    submission = pl.DataFrame({
        "SK_ID_CURR": sample["SK_ID_CURR"],
        "TARGET": submission_values,
    })
    submission_path = run_dir / "submission.csv"
    submission.write_csv(submission_path)
    result = {
        "status": "FINAL_REFIT_AND_TEST_SUBMISSION_COMPLETE",
        "run_id": run_id,
        "decision": decision,
        "selected_model": model_choice,
        "use_ensemble": use_ensemble,
        "weights": (
            {REFERENCE: REFERENCE_WEIGHT, CANDIDATE: CANDIDATE_WEIGHT}
            if use_ensemble else {REFERENCE: 1.0}
        ),
        "training_rows": int(len(y_train)),
        "training_positive": int(y_train.sum()),
        "environment": {
            **lineage["versions"],
            "catboost": lineage["catboost_version"],
        },
        "test_rows": int(len(test_ids)),
        "feature_count": int(X_train.shape[1]),
        "models": model_metadata["models"],
        "gpu_preflight": model_metadata["gpu_preflight"],
        "submission_path": str(submission_path),
        "submission_sha256": sha256_file(submission_path),
        "sample_submission_order_preserved": True,
        "application_train_sha256": lineage["application_train_sha256"],
        "manifest_sha256": lineage["manifest_sha256"],
        "p4_final_sha256": P4_FINAL_SHA256,
        "holdout_adjudication_sha256": sha256_file(adjudication_path),
        "holdout_reused_for_tuning": False,
        "created_at": datetime.now(UTC).isoformat(),
    }
    _write_json(output_path, result)
    print(f"[P5] Final submission: {submission_path}", flush=True)
    print(f"[P5] Submission SHA-256: {result['submission_sha256']}", flush=True)
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("prepare", "adjudicate", "final-refit"), default="prepare"
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.local.yaml"))
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument(
        "--approve-final-refit",
        action="store_true",
        help="Required explicit approval after reviewing the one-shot Holdout report.",
    )
    args = parser.parse_args()
    if args.bootstrap_replicates < 100:
        parser.error("--bootstrap-replicates must be at least 100")
    if args.stage == "prepare":
        if args.run_id is not None:
            parser.error("--run-id is generated automatically for --stage prepare")
        run_id = _run_prepare(args.data_dir, args.manifest, args.bootstrap_replicates)
        print(f"Run ID: {run_id}")
        return 0
    if not args.run_id:
        parser.error("--run-id is required for adjudicate and final-refit")
    if args.stage == "adjudicate":
        _run_adjudicate(
            args.run_id, args.data_dir, args.manifest, args.bootstrap_replicates
        )
        return 0
    if not args.approve_final_refit:
        parser.error(
            "--approve-final-refit is required after the Holdout adjudication has been reviewed"
        )
    _run_final_refit(args.run_id, args.data_dir, args.manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
