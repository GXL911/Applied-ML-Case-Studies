import numpy as np
import polars as pl

from baseline import ID, TIME
from proxy_behavior_experiment import entity_statistics, feature_labels
from refine_proxy_validation import capped_statistics
from rolling_validation import DAY


def test_cap_is_inclusive_excludes_ties_and_preserves_all_earlier_events():
    stream = pl.DataFrame({
        ID: [1, 2, 3, 4, 5, 6, 7, 8, 9],
        TIME: [35, 50, 49, 35, 36, 60, 10, 31, 99],
        "key": ["a", "a", "a", "a", "a", "a", "a", "b", None],
        "TransactionAmt": [20.0, 80.0, 30.0, 40.0, 50.0, 60.0, 10.0, 10.0, 20.0],
        "C13": [2.0, 5.0, 2.0, 3.0, 4.0, 3.0, 1.0, None, None],
    })
    capped = capped_statistics(stream, ("key",), 14)
    assert capped[ID].equals(stream[ID])
    output = capped.select(feature_labels("batch")).to_numpy()
    np.testing.assert_allclose(output[0], [3, 25 / DAY, 30, np.std([10, 30, 50]), 3])
    np.testing.assert_allclose(output[0], output[3])
    np.testing.assert_allclose(output[7], [0, np.nan, np.nan, np.nan, np.nan])
    assert np.isnan(output[8]).all()
    uncapped = entity_statistics(stream, ("key",)).select(feature_labels("batch")).to_numpy()
    wide_cap = capped_statistics(stream, ("key",), 100).select(feature_labels("batch")).to_numpy()
    np.testing.assert_allclose(uncapped, wide_cap)
    strict = entity_statistics(stream, ("key",)).select(feature_labels("past")).to_numpy()
    zero_cap = capped_statistics(stream, ("key",), 0).select(feature_labels("batch")).to_numpy()
    np.testing.assert_allclose(strict, zero_cap)
