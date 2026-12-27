import numpy as np
import polars as pl
import pytest

from hcdr.run_p6 import ID, submission_frame


def test_submission_uses_sample_order_not_prediction_order():
    predicted_ids = pl.Series(ID, [11, 21, 31])
    sample_ids = pl.Series(ID, [31, 11, 21])
    result = submission_frame(predicted_ids, sample_ids, np.array([0.1, 0.2, 0.3]))
    assert result.columns == [ID, "TARGET"]
    assert result.rows() == [(31, 0.3), (11, 0.1), (21, 0.2)]


@pytest.mark.parametrize("sample_ids", [[11, 11], [11, 999]])
def test_submission_rejects_duplicate_or_missing_required_ids(sample_ids):
    with pytest.raises(ValueError):
        submission_frame(pl.Series(ID, [11, 21]), pl.Series(ID, sample_ids), np.array([0.1, 0.2]))


def test_submission_rejects_out_of_range_probability():
    ids = pl.Series(ID, [11, 21])
    with pytest.raises(ValueError, match="probabilities"):
        submission_frame(ids, ids, np.array([0.2, 1.01]))
