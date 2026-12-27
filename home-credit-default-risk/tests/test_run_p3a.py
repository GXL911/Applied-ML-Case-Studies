import numpy as np

from hcdr.run_p3a import QUERY_FIELDS, ratio_features, safe_ratio, score_features


def test_safe_ratio_rejects_invalid_denominators_and_numerators():
    a = np.array([4, 0, 1, -1, 2, np.inf, 2], dtype=float)
    b = np.array([2, 3, 0, 1, -1, 2, np.nan], dtype=float)
    result = safe_ratio(a, b)
    assert result[:2].tolist() == [2, 0]
    assert np.isnan(result[2:]).all()


def test_safe_ratio_overflow_is_missing():
    result = safe_ratio(np.array([1e30]), np.array([1e-30]))
    assert np.isnan(result[0])


def test_external_scores_handle_empty_and_partial_observations():
    names = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
    x = np.array([[np.nan, np.nan, np.nan], [0.2, np.nan, 0.6], [0.4, np.nan, np.nan]])
    f = score_features(x, names)
    assert f["APP_EXT_COUNT"].tolist() == [0, 2, 1]
    assert np.isnan(f["APP_EXT_MEAN"][0])
    assert np.allclose(f["APP_EXT_MEAN"][1:], [0.4, 0.4])
    assert np.allclose(f["APP_EXT_RANGE"][1:], [0.4, 0])


def test_ratios_preserve_missing_employment_and_zero_income():
    names = [
        "AMT_CREDIT", "AMT_INCOME_TOTAL", "AMT_ANNUITY", "AMT_GOODS_PRICE",
        "CNT_FAM_MEMBERS", "CNT_CHILDREN", "DAYS_EMPLOYED", "DAYS_BIRTH",
    ]
    x = np.array([[100, 50, 10, 80, 2, 1, -100, -1000],
                  [100, 0, 0, 80, 0, 1, np.nan, -1000]])
    f = ratio_features(x, names)
    assert len(f) == 8
    assert np.allclose(f["APP_CREDIT_INCOME"][0], 2)
    assert np.allclose(f["APP_EMPLOYED_AGE"][0], 0.1)
    for name in ("APP_CREDIT_INCOME", "APP_CREDIT_ANNUITY", "APP_EMPLOYED_AGE"):
        assert np.isnan(f[name][1])


def test_query_ablation_scope():
    assert len(set(QUERY_FIELDS)) == 6
    assert all(name.startswith("AMT_REQ_CREDIT_BUREAU_") for name in QUERY_FIELDS)
