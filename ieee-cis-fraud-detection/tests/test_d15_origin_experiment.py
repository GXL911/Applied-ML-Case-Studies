import numpy as np
import polars as pl
import pytest

from baseline import ID, TIME
from d15_origin_experiment import AGREEMENT, ORIGIN, d15_features
from parallel_experiments import UID_KEYS
from rolling_validation import DAY


def test_d15_agreement_counts_only_valid_different_second_peers_and_includes_boundary():
    frame = pl.DataFrame({
        ID: [3, 2, 1, 4, 5, 6, 7, 8, 9, 10],
        TIME: [11 * DAY, 10 * DAY, 10 * DAY, 12 * DAY + 1, 13 * DAY, 14 * DAY,
               15 * DAY, 16 * DAY, 16 * DAY, 17 * DAY],
        "card1": [1] * 7 + [2, 2, None],
        "addr1": [10] * 10,
        UID_KEYS[-1]: [0] * 10,
        "D15": [5., 0., 5., 6., 10., -1., np.inf, 5., 6., 16.],
    })
    result = d15_features(frame)
    assert result[ID].equals(frame[ID])
    assert result[ORIGIN].to_list() == pytest.approx([6., 10., 5., 6. + 1 / DAY, 3., None, None, 11., 10., 1.])
    assert result[AGREEMENT].to_list() == pytest.approx([.5, 0., 1 / 3, .25, 0., None, None, None, None, None])


def test_d15_agreement_handles_no_valid_keyed_rows():
    frame = pl.DataFrame({ID: [8], TIME: [DAY], "card1": [1], "addr1": [4],
                          UID_KEYS[-1]: [0], "D15": [np.nan]})
    result = d15_features(frame)
    assert result[ORIGIN].to_list() == [None]
    assert result[AGREEMENT].to_list() == [None]
