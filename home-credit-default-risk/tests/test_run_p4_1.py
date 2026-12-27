import numpy as np
import pytest

from hcdr.run_p2 import metrics
from hcdr.run_p4_1 import (
    HISTORICAL_FOLD_DTYPES,
    check_fold_metrics,
    delong_auc_difference,
    historical_fold_metric_rows,
    holm_adjust,
    paired_bootstrap_auc_deltas,
    paired_loss_summary,
    resolve_artifact_path,
    validate_probabilities,
)


def make_oof(seed=2026):
    rng = np.random.default_rng(seed)
    folds = np.repeat(np.arange(5), 80)
    y = np.tile(np.r_[np.zeros(40, dtype=np.int8), np.ones(40, dtype=np.int8)], 5)
    reference = np.clip(0.25 + 0.5 * y + rng.normal(0, 0.22, y.size), 0.001, 0.999)
    candidate = np.clip(reference + 0.06 * (y - 0.5), 0.001, 0.999)
    return y, folds, reference, candidate


def test_delong_identical_predictions_have_zero_difference():
    y, _, reference, _ = make_oof()
    result = delong_auc_difference(y, reference, reference.copy())
    assert result["delta_auc"] == 0.0
    assert result["standard_error"] == 0.0
    assert result["p_value_two_sided"] == 1.0
    assert result["ci_95"] == [0.0, 0.0]


def test_delong_is_paired_and_respects_candidate_direction():
    y, _, reference, candidate = make_oof()
    result = delong_auc_difference(y, reference, candidate)
    assert result["delta_auc"] > 0
    assert result["ci_95"][1] >= result["delta_auc"]
    assert result["standard_error"] >= 0


def test_holm_adjustment_is_monotone_in_sorted_p_values():
    adjusted = holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted == {"a": pytest.approx(0.03), "c": pytest.approx(0.06),
                        "b": pytest.approx(0.06)}


def test_fold_class_stratified_bootstrap_is_reproducible():
    y, folds, reference, candidate = make_oof()
    candidates = {"candidate": candidate}
    first = paired_bootstrap_auc_deltas(
        y, folds, reference, candidates, replicates=100, seed=7,
    )
    second = paired_bootstrap_auc_deltas(
        y, folds, reference, candidates, replicates=100, seed=7,
    )
    assert first == second
    assert first["candidate"]["replicates"] == 100
    assert len(first["candidate"]["ci_95_percentile"]) == 2


def test_paired_log_loss_delta_is_negative_when_candidate_is_better():
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    reference = np.array([0.4, 0.6, 0.4, 0.6])
    candidate = np.array([0.1, 0.2, 0.8, 0.9])
    result = paired_loss_summary(y, reference, candidate, "log_loss")
    assert result["delta_candidate_minus_reference"] < 0
    assert result["fraction_rows_candidate_better"] == 1.0


def test_probability_validation_rejects_nonfinite_or_out_of_range_values():
    with pytest.raises(ValueError, match="finite"):
        validate_probabilities(np.array([0.2, np.nan]), "test")
    with pytest.raises(ValueError, match="outside"):
        validate_probabilities(np.array([0.2, 1.1]), "test")



def test_fold_metric_reconciliation_checks_all_five_folds():
    metrics = {
        "roc_auc": 0.7,
        "average_precision": 0.2,
        "log_loss": 0.3,
        "brier": 0.1,
    }
    report = {
        "fold_results": [
            {"experiment": "E018", "fold": fold, **metrics}
            for fold in range(5)
        ]
    }
    observed = [
        {"fold": fold, "candidate": metrics.copy()}
        for fold in range(5)
    ]
    check_fold_metrics(report, "E018", observed)
    observed[2]["candidate"]["roc_auc"] = 0.71
    with pytest.raises(ValueError, match="fold 2 roc_auc mismatch"):
        check_fold_metrics(report, "E018", observed)


def test_windows_oof_path_is_normalized_for_cross_platform_reading():
    path = resolve_artifact_path(r"artifacts\experiments\P4-run\oof.parquet")
    assert path.as_posix() == "artifacts/experiments/P4-run/oof.parquet"

def test_historical_fold_metric_replay_uses_model_specific_prediction_dtype():
    y, folds, _, candidate = make_oof()

    assert HISTORICAL_FOLD_DTYPES == {
        "E018_catboost_gpu": "float64",
        "E019_xgboost_gpu": "float32",
        "E020_lightgbm_gpu": "float64",
    }

    for experiment, dtype_name in HISTORICAL_FOLD_DTYPES.items():
        observed = historical_fold_metric_rows(
            y, folds, candidate, experiment,
        )
        expected_report = {
            "fold_results": [
                {
                    "experiment": experiment,
                    "fold": row["fold"],
                    **row["candidate"],
                }
                for row in observed
            ]
        }
        check_fold_metrics(expected_report, experiment, observed)

        dtype = np.dtype(dtype_name)
        for row in observed:
            mask = folds == row["fold"]
            expected = metrics(y[mask], candidate[mask].astype(dtype))
            assert row["candidate"] == expected

    # The XGBoost historical float32 replay must remain distinct from canonical float64.
    first = historical_fold_metric_rows(
        y, folds, candidate, "E019_xgboost_gpu",
    )[0]
    mask = folds == first["fold"]
    canonical_float64 = metrics(y[mask], candidate[mask].astype(np.float64))
    assert first["candidate"]["log_loss"] != canonical_float64["log_loss"]


def test_historical_fold_metric_replay_rejects_unregistered_model():
    y, folds, _, candidate = make_oof()
    with pytest.raises(ValueError, match="No frozen historical prediction dtype"):
        historical_fold_metric_rows(y, folds, candidate, "unknown_model")

