import numpy as np
import polars as pl
import pytest

from baseline import ID
from e040_short_peer_experiment import ARMS, SECONDS, pair_changes, shorten


def test_shortening_preserves_absence_and_exact_boundary():
    gaps = [180, 3600, 3601, 86400, 86401, 7 * 86400, None]
    result = shorten(pl.DataFrame({ID: list(range(len(gaps))), SECONDS: gaps}))
    assert result[ARMS["e047"]].to_list() == [1, 1, 0, 0, 0, 0, None]
    assert result[ARMS["e048"]].to_list() == pytest.approx(
        [np.log1p(180), np.log1p(3600)] + [np.log1p(3601)] * 4 + [None],
    )
    assert result[ARMS["e049"]].to_list() == pytest.approx(
        [np.log1p(t) for t in gaps[:5]] + [np.log1p(86401), None],
    )
    assert result[ARMS["e048"]][1] < result[ARMS["e048"]][2]
    assert result[ARMS["e049"]][3] < result[ARMS["e049"]][4]


def test_pair_changes_use_total_pairs_and_separate_negative_cohorts():
    y = np.array([1, 0, 0, 0, 0, 1])
    w = np.array([True, True, True, True, False, False])
    groups = {"w_new_later_only": np.array([True, True, False, False, False, False]),
              "w_seen": np.array([False, False, True, False, False, False])}
    evaluation = pair_changes(y, {"e040": np.arange(6), "e047": np.array([10, 1, 2, 3, 4, 5])}, w, groups)
    d = evaluation["deltas_vs_e040"]["e047"]
    assert d["target_positive_vs"] == dict.fromkeys(evaluation["bucket_order"], 0.125)
    assert d["remaining_positive"] == 0
    assert d["pair_delta_total"] == 0.5
