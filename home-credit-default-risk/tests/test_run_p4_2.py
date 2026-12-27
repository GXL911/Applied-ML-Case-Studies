import numpy as np
import polars as pl

from hcdr.run_p4_2 import (
    _add_quantile_groups,
    build_subgroups,
    calibration_diagnostics,
    high_loss_tail_diagnostics,
    paired_loss_diagnostics,
    probability_similarity,
    subgroup_metrics,
    top_k_overlap,
)


def test_top_k_overlap_is_one_for_identical_predictions():
    prediction = np.linspace(0.0, 1.0, 100)
    result = top_k_overlap(prediction, prediction)
    assert [row["jaccard"] for row in result] == [1.0, 1.0, 1.0]
    assert all(row["overlap"] == row["k"] for row in result)


def test_top_k_overlap_is_zero_for_reversed_rankings():
    reference = np.arange(100, dtype=float)
    candidate = -reference
    result = top_k_overlap(reference, candidate, fractions=(0.1,))
    assert result[0]["jaccard"] == 0.0
    assert result[0]["overlap"] == 0


def test_top_k_overlap_preserves_stable_tie_breaking():
    reference = np.array([0.9, 0.9, 0.8, 0.7])
    candidate = np.array([0.9, 0.8, 0.9, 0.7])
    result = top_k_overlap(reference, candidate, fractions=(0.5,))
    assert result[0]["k"] == 2
    assert result[0]["overlap"] == 1
    assert result[0]["reference_only"] == 1
    assert result[0]["candidate_only"] == 1
    assert result[0]["jaccard"] == 1 / 3


def test_high_loss_tail_preserves_stable_tie_breaking():
    reference = np.array([5.0, 5.0, 4.0, 3.0])
    candidate = np.array([4.0, 5.0, 5.0, 3.0])
    result = high_loss_tail_diagnostics(reference, candidate, fractions=(0.5,))
    row = result[0]
    assert row["tail_overlap"] == 1
    assert row["tail_jaccard"] == 1 / 3
    assert row["reference_tail_rows_improved"] == 1
    assert row["reference_tail_rescue_fraction"] == 0.5
    assert row["reference_tail_mean_loss_reference"] == 5.0
    assert row["reference_tail_mean_loss_candidate"] == 4.5
    assert row["candidate_new_tail_rows"] == 1


def test_probability_similarity_reports_class_conditional_rows():
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    reference = np.array([0.1, 0.2, 0.7, 0.8])
    candidate = np.array([0.2, 0.3, 0.6, 0.9])
    result = probability_similarity(y, reference, candidate)
    assert result["class_conditional"]["0"]["rows"] == 2
    assert result["class_conditional"]["1"]["rows"] == 2
    assert result["mean_absolute_probability_difference"] > 0


def test_paired_loss_diagnostics_uses_candidate_minus_reference_sign():
    reference = np.array([0.4, 0.6, 0.4, 0.6])
    candidate = np.array([0.1, 0.2, 0.3, 0.4])
    result = paired_loss_diagnostics(reference, candidate)
    assert result["delta_candidate_minus_reference"] < 0
    assert result["candidate_better_fraction"] == 1.0
    assert result["candidate_worse_fraction"] == 0.0


def test_high_loss_tail_reports_rescued_and_new_tail_rows():
    reference = np.array([0.9, 0.8, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.0])
    candidate = np.array([0.1, 0.2, 0.9, 0.8, 0.3, 0.4, 0.5, 0.6, 0.7, 0.0])
    result = high_loss_tail_diagnostics(reference, candidate, fractions=(0.2,))
    assert result[0]["reference_tail_rows_improved"] == 2
    assert result[0]["candidate_new_tail_rows"] == 2


def test_calibration_diagnostics_has_ten_equal_frequency_bins():
    y = np.tile(np.array([0, 1], dtype=np.int8), 50)
    prediction = np.linspace(0.01, 0.99, 100)
    result = calibration_diagnostics(y, prediction, bins=10)
    assert len(result["bins"]) == 10
    assert sum(row["rows"] for row in result["bins"]) == 100
    assert 0 <= result["expected_calibration_error"] <= 1


def test_quantile_groups_are_disjoint_and_cover_finite_values():
    values = np.array([1, 2, 3, 4, 5, 6, 7, 8, np.nan, 10], dtype=float)
    groups = {}
    _add_quantile_groups(groups, "x", values, bins=3)
    assert len(groups) == 3
    masks = list(groups.values())
    assert sum(int(mask.sum()) for mask in masks) == 9
    assert not np.any(masks[0] & masks[1])
    assert not np.any(masks[1] & masks[2])


def test_build_subgroups_includes_risk_and_history_flags():
    n = 100
    features = pl.DataFrame({
        "EXT_SOURCE_1": np.linspace(0.01, 0.99, n),
        "EXT_SOURCE_2": np.linspace(0.02, 0.98, n),
        "EXT_SOURCE_3": np.linspace(0.03, 0.97, n),
        "AMT_INCOME_TOTAL": np.linspace(10000, 100000, n),
        "DAYS_BIRTH": -np.linspace(8000, 20000, n),
        "NAME_CONTRACT_TYPE": ["Cash loans"] * 70 + ["Revolving loans"] * 30,
        "NAME_INCOME_TYPE": ["Working"] * 80 + ["Pensioner"] * 20,
    })
    history = pl.DataFrame({
        "has_bureau": [1] * 60 + [0] * 40,
        "has_previous": [1] * 50 + [0] * 50,
        "has_pos": [1] * 40 + [0] * 60,
        "has_card": [1] * 30 + [0] * 70,
        "has_installments": [1] * 20 + [0] * 80,
    })
    groups = build_subgroups(features, history, np.linspace(0.01, 0.99, n))
    assert "E015_risk_decile_01" in groups
    assert "has_bureau_yes" in groups
    assert "EXT_SOURCE_1_observed" in groups
    assert groups["E015_risk_decile_01"].sum() == 10


def test_subgroup_metrics_reports_candidates_and_reference_deltas():
    y = np.tile(np.array([0, 1], dtype=np.int8), 1000)
    reference = np.where(y == 1, 0.7, 0.3)
    candidate = np.clip(reference + np.where(y == 1, 0.02, -0.02), 0, 1)
    predictions = {
        "E015_recent": reference,
        "E018_catboost_gpu": candidate,
        "E019_xgboost_gpu": candidate,
        "E020_lightgbm_gpu": candidate,
    }
    included, excluded = subgroup_metrics(
        y, predictions, {"all": np.ones(y.size, dtype=bool)}, 1000, 100,
    )
    assert not excluded
    assert included[0]["group"] == "all"
    assert set(included[0]["candidates"]) == {
        "E018_catboost_gpu", "E019_xgboost_gpu", "E020_lightgbm_gpu",
    }


def test_subgroup_metrics_excludes_low_support_without_fitting():
    y = np.array([0] * 95 + [1] * 5, dtype=np.int8)
    predictions = {
        "E015_recent": np.full(100, 0.1),
        "E018_catboost_gpu": np.full(100, 0.2),
        "E019_xgboost_gpu": np.full(100, 0.2),
        "E020_lightgbm_gpu": np.full(100, 0.2),
    }
    included, excluded = subgroup_metrics(
        y, predictions, {"small": np.ones(100, dtype=bool)}, 50, 20,
    )
    assert not included
    assert excluded[0]["reason"] == "INSUFFICIENT_SUPPORT"
