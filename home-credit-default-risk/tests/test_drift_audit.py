import numpy as np
import pytest

from hcdr.drift_audit import categorical_tv, empirical_ks, numeric_profile


def test_empirical_ks_ties_and_separation():
    assert empirical_ks(np.array([0, 0, 1]), np.array([0, 0, 1])) == 0
    assert empirical_ks(np.array([0, 0]), np.array([1, 1])) == 1
    assert empirical_ks(np.array([0, 1]), np.array([0, 0])) == 0.5


def test_numeric_profile_excludes_nonfinite():
    result = numeric_profile(np.array([0, np.nan, np.inf]), np.array([1, 2]))
    assert result["train_observed_rows"] == 1
    assert result["numeric_ks"] == 1
    assert result["train_max"] == 0


def test_categorical_tv_and_exclusive_support():
    result = categorical_tv(["a", "a", "b", None], ["a", "c"])
    assert result["categorical_tv"] == pytest.approx(0.5)
    assert result["train_only_levels"] == 1
    assert result["test_only_levels"] == 1
    assert result["test_only_mass_pct"] == 50


def test_empty_observed_distribution():
    assert empirical_ks(np.array([np.nan]), np.array([1])) is None
    assert categorical_tv([None], ["a"])["categorical_tv"] is None
