import numpy as np
import polars as pl

from amount_history_experiment import AMOUNT, KEYS, LOOKBACK, historical_amount
from baseline import TIME
from drift_diagnostics import pair_partition, window_shift


def test_pair_ordering_ties_and_window_composition():
    labels = np.array([1, 0, 0, 1, 0])
    groups = np.array(["A", "A", "A", "B", "B"])
    recent = np.array([0.8, 0.5, 0.7, 0.9, 1.0])
    gap = np.array([0.4, 0.4, 0.1, 0.9, 1.0])
    before = pair_partition(labels, recent, gap, groups)["cells"]
    assert (before[0]["positive"], before[0]["negative"]) == ("A", "A")
    assert before[0]["gap_auc"] == 0.75
    assert np.isclose(sum(c["contribution"] for c in before), -0.5 / 6)
    kept = groups == "A"
    after = pair_partition(labels[kept], recent[kept], gap[kept], groups[kept])["cells"]
    shift = window_shift(before, after, "delta")
    assert np.isclose(shift["total"], -1 / 6)
    assert np.isclose(shift["mix"], -1 / 6)
    assert shift["conditional"] == shift["changed_support"] == 0


def test_history_uses_its_product_excludes_ties_and_respects_both_bounds():
    events = pl.DataFrame({
        KEYS[0]: ["k"] * 9 + [None, "q"],
        KEYS[1]: ["p"] * 11,
        KEYS[2]: ["a"] * 11,
        KEYS[3]: ["W"] * 8 + ["C", "W", "W"],
        TIME: [LOOKBACK, -1, 0, 1, 2, LOOKBACK, LOOKBACK + 2, 2, 1, LOOKBACK, LOOKBACK],
        AMOUNT: [100.0, 300.0, 20.0, 30.0, 40.0, 200.0, 400.0, -1.0, 900.0, 1.0, 1.0],
    })
    got = historical_amount(events).to_numpy()
    assert np.isclose(got[0], np.log(101) - np.log(31))
    assert np.isclose(got[5], np.log(201) - np.log(31))
    assert np.isclose(got[6], np.log(401) - np.log(101))
    assert np.isnan(got[[1, 2, 3, 7, 8, 9, 10]]).all()
    assert np.isclose(got[4], np.log(41) - np.log(31))
