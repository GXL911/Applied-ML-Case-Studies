import numpy as np
import polars as pl

from baseline import ID, TIME
from proxy_behavior_experiment import (
    entity_statistics,
    feature_labels,
    paired_day_intervals,
)
from rolling_diagnostics import day_bootstrap


def test_features_respect_unordered_input_ties_and_complete_keys():
    events = pl.DataFrame({
        ID: [4, 2, 3, 1, 5, 6],
        TIME: [30, 20, 20, 10, 40, 15],
        "key": ["a", "a", "a", "a", "a", None],
        "TransactionAmt": [40.0, 20.0, 30.0, 10.0, None, 100.0],
        "C13": [2.0, 2.0, 3.0, 1.0, None, 9.0],
    })
    out = entity_statistics(events, ("key",))
    assert out[ID].equals(events[ID])
    past = out.select(feature_labels("past")).to_numpy()
    batch = out.select(feature_labels("batch")).to_numpy()
    np.testing.assert_allclose(past[0], [3, 10 / 86400, 20, np.std([10, 20, 30]), 3])
    np.testing.assert_allclose(past[1], [1, 10 / 86400, 10, np.nan, 1])
    np.testing.assert_allclose(past[1], past[2])
    np.testing.assert_allclose(batch[1], [3, 10 / 86400, 25, 15, 2])
    np.testing.assert_allclose(batch[1], batch[2])
    np.testing.assert_allclose(past[3], [0, np.nan, np.nan, np.nan, np.nan])
    np.testing.assert_allclose(batch[3], [4, np.nan, 30, np.std([20, 30, 40]), 2])
    np.testing.assert_allclose(batch[4], past[4])
    assert np.isnan(past[-1]).all() and np.isnan(batch[-1]).all()


def test_paired_bootstrap_matches_existing_pair_and_neutral_interaction():
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    days = np.array([0, 0, 4, 4, 10, 10, 24, 24])
    base = np.array([0.1, 0.8, 0.4, 0.2, 0.6, 0.5, 0.3, 0.7])
    changed = np.array([0.1, 0.8, 0.2, 0.4, 0.5, 0.9, 0.3, 0.6])
    intervals = paired_day_intervals(y, {
        "e001": base, "e011": changed, "e012": changed, "e013": base, "e014": base,
    }, days)
    np.testing.assert_allclose(intervals["e011_minus_e001"], day_bootstrap(y, base, changed, days))
    np.testing.assert_allclose(intervals["interaction"], [0, 0], atol=1e-12)
