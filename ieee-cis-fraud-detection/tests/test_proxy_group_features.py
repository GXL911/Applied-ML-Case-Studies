import numpy as np
import polars as pl

from baseline import ID, TIME
from proxy_group_features import amount_reference, consistency


def test_reference_features_use_other_seconds_and_the_intended_keys():
    stream = pl.DataFrame({
        ID: [1, 2, 3, 4, 5], TIME: [10, 20, 20, 30, 40],
        "card1": ["a"] * 5, "addr1": ["b", "b", "b", "b", None],
        "anchor_day": [1] * 5, "ProductCD": ["W", "W", "H", "W", "W"],
        "TransactionAmt": [20.0, 40.0, 100.0, 80.0, 1000.0],
        "C13": [0.0] * 5, "C14": [1.0, 2.0, 4.0, 6.0, 1.0],
        "V314": [5.0, 6.0, 6.0, 7.0, 8.0],
        "V307": [1.0, 1.0, 1.0, 2.0, 3.0],
    })
    a, b = amount_reference(stream), consistency(stream)
    assert a[ID].equals(stream[ID]) and b[ID].equals(stream[ID])
    first = a.drop(ID).to_numpy()[0]
    wide_delta = 20 - np.mean([40, 100, 80])
    np.testing.assert_allclose(first, [wide_delta, wide_delta / np.std([40, 100, 80]), -40, -2], rtol=2e-6)
    np.testing.assert_allclose(a.drop(ID).to_numpy()[1], [-10, -1 / 3, -10, -1 / 3], rtol=2e-6)
    np.testing.assert_allclose(b.drop(ID).to_numpy()[0], [np.std([2, 4, 6]), 2, 2], rtol=2e-6)
    np.testing.assert_allclose(b.drop(ID).to_numpy()[1], [2.5, 2, 2], rtol=2e-6)
    assert np.isnan(a.drop(ID).to_numpy()[4]).all()
    assert np.isnan(b.drop(ID).to_numpy()[4]).all()


def test_amount_z_is_missing_when_all_peer_amounts_are_identical():
    n = 30
    stream = pl.DataFrame({
        ID: list(range(1, n + 1)), TIME: list(range(n)), "card1": ["a"] * n,
        "addr1": ["b"] * n, "anchor_day": [1] * n, "ProductCD": ["W"] * n,
        "TransactionAmt": pl.Series([400.0] + [48.13] * (n - 1), dtype=pl.Float32),
        "C13": [0] * n,
    })
    result = amount_reference(stream).drop(ID).to_numpy()[0]
    np.testing.assert_allclose(result, [351.87, np.nan, 351.87, np.nan], rtol=2e-6)
