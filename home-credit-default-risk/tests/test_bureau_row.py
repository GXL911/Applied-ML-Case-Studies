import numpy as np
import polars as pl
import pytest

from hcdr.run_bureau_row import (
    ID,
    LOAN,
    aggregate_scores,
    equal_owner_weights,
    loan_rows,
    row_indices,
)


def test_bureau_rows_keep_the_audited_asof_filters_and_owner_population(tmp_path):
    pl.DataFrame(
        {
            ID: [1, 1, 2, 2, 9],
            LOAN: [10, 11, 12, 13, 14],
            "DAYS_CREDIT": [-1, 0, -1, -2, -1],
            "DAYS_CREDIT_UPDATE": [-1, -1, 0, -1, -1],
            "CREDIT_ACTIVE": ["Active"] * 5,
            "AMT_CREDIT_SUM": [100] * 5,
            "AMT_CREDIT_SUM_DEBT": [20] * 5,
            "AMT_CREDIT_SUM_OVERDUE": [0] * 5,
            "CREDIT_DAY_OVERDUE": [0] * 5,
        }
    ).write_csv(tmp_path / "bureau.csv")
    result = loan_rows(tmp_path, pl.DataFrame({ID: [2, 1, 3]}))
    assert result[LOAN].to_list() == [10, 13]


def test_partition_excludes_all_rows_in_held_out_applicant_folds():
    owner = np.array([0, 0, 1, 2, 2, 3])
    folds = np.array([0, 2, 1, 2])
    tr, val = row_indices(owner, folds, (0, 1))
    assert tr.tolist() == [2, 5]
    assert val.tolist() == [0, 1, 3, 4]
    weights = equal_owner_weights(np.array([0, 0, 0, 1]), 2)
    assert weights[:3].sum() == pytest.approx(weights[3])
    assert weights.mean() == pytest.approx(1)


def test_loan_summary_keeps_missing_owners_and_aggregates_at_owner_grain():
    mean, highest = aggregate_scores(np.array([0, 0, 2]), np.array([0.1, 0.5, 0.8]), 4)
    np.testing.assert_allclose(mean, [0.3, np.nan, 0.8, np.nan])
    np.testing.assert_allclose(highest, [0.5, np.nan, 0.8, np.nan])
