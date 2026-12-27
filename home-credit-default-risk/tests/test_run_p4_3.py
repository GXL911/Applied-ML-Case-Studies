import numpy as np
import pytest

from hcdr.run_p4_3 import fixed_weight_sensitivity, p5_screen_pass


def _fixture():
    y = np.tile(np.array([0, 1], dtype=np.int8), 50)
    folds = np.repeat(np.arange(5, dtype=np.int8), 20)
    baseline = np.linspace(0.2, 0.8, y.size)
    better = np.where(y == 1, 0.80, 0.20).astype(float)
    worse = np.where(y == 1, 0.20, 0.80).astype(float)
    return y, folds, {
        "E015_recent": baseline,
        "E018_catboost_gpu": better,
        "E019_xgboost_gpu": worse,
        "E020_lightgbm_gpu": baseline.copy(),
    }


def test_zero_candidate_weight_reproduces_reference_metrics():
    y, folds, predictions = _fixture()
    result = fixed_weight_sensitivity(y, folds, predictions, weights=(0.0,))
    for rows in result["candidate_blends"].values():
        assert all(value == 0.0 for value in rows[0]["delta_vs_E015"].values())


def test_unit_candidate_weight_reproduces_candidate_metrics():
    y, folds, predictions = _fixture()
    result = fixed_weight_sensitivity(y, folds, predictions, weights=(1.0,))
    e018 = result["candidate_blends"]["E018_catboost_gpu"][0]
    assert e018["delta_vs_E015"]["roc_auc"] > 0
    assert e018["delta_vs_E015"]["log_loss"] < 0


def test_fixed_blends_report_all_folds_and_improvement_counts():
    y, folds, predictions = _fixture()
    result = fixed_weight_sensitivity(y, folds, predictions, weights=(0.1, 0.25))
    rows = result["candidate_blends"]["E018_catboost_gpu"]
    assert len(rows) == 2
    assert len(rows[0]["fold_results"]) == 5
    assert rows[0]["fold_improvement_counts"]["roc_auc"] == 5
    assert rows[0]["fold_improvement_counts"]["log_loss"] == 5


def test_identical_candidate_has_no_blend_effect():
    y, folds, predictions = _fixture()
    result = fixed_weight_sensitivity(y, folds, predictions, weights=(0.1, 0.5))
    for row in result["candidate_blends"]["E020_lightgbm_gpu"]:
        assert all(value == 0.0 for value in row["delta_vs_E015"].values())


def test_invalid_weights_are_rejected():
    y, folds, predictions = _fixture()
    with pytest.raises(ValueError):
        fixed_weight_sensitivity(y, folds, predictions, weights=(-0.1,))
    with pytest.raises(ValueError):
        fixed_weight_sensitivity(y, folds, predictions, weights=(0.1, 0.1))


def test_invalid_prediction_probability_is_rejected():
    y, folds, predictions = _fixture()
    predictions["E018_catboost_gpu"][0] = 1.2
    with pytest.raises(ValueError):
        fixed_weight_sensitivity(y, folds, predictions)


def test_p5_screen_requires_both_losses_and_fold_majority():
    blend = {
        "delta_vs_E015": {"log_loss": -0.001, "brier": -0.001},
        "fold_improvement_counts": {"roc_auc": 3, "log_loss": 3},
    }
    assert p5_screen_pass(blend)
    blend["fold_improvement_counts"]["roc_auc"] = 2
    assert not p5_screen_pass(blend)
    blend["fold_improvement_counts"]["roc_auc"] = 3
    blend["delta_vs_E015"]["brier"] = 0.001
    assert not p5_screen_pass(blend)
