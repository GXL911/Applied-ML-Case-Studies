import numpy as np
import polars as pl

from baseline import TIME
from parallel_experiments import (
    HALF_LIFE,
    PRODUCT_RECENT,
    anchored_counts,
    product_weights,
    recency_weights,
)
from rolling_validation import DAY


def test_weight_normalization_and_recent_product_support():
    w = recency_weights(np.array([0, HALF_LIFE, 2 * HALF_LIFE]))
    assert np.isclose(w.mean(), 1)
    np.testing.assert_allclose(w / w[-1], [0.25, 0.5, 1])

    dates = np.array([0, 0, 0, PRODUCT_RECENT, 2 * PRODUCT_RECENT, 2 * PRODUCT_RECENT])
    products = np.array(["C", "S", "S", "W", "W", "C"])
    weights, counts = product_weights(dates, products)
    assert counts == {"C": {"full": 2, "recent": 1}, "S": {"full": 2, "recent": 0},
                      "W": {"full": 2, "recent": 1}}
    assert np.isclose(weights.mean(), 1)
    np.testing.assert_allclose(weights / weights[0], [1, 1 / 3, 1 / 3, 1, 1, 1])


def test_anchored_key_shares_past_only_when_clock_and_address_match():
    frame = pl.DataFrame({
        TIME: [5 * DAY, 4 * DAY, 4 * DAY, 5 * DAY, 6 * DAY, 6 * DAY, 7 * DAY],
        "card1": ["a"] * 7,
        "addr1": ["US"] * 5 + ["CA", "US"],
        "D1": [3, 2, 2, None, 2, 4, 5],
    })
    assert anchored_counts(frame).to_list() == [2, 0, 0, None, 0, 0, 3]
