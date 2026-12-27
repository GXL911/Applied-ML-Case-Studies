import numpy as np
import polars as pl
import pytest

from baseline import ID, TIME
from e040_peer_timing_experiment import HAS_CHAIN, NEXT_GAP, peer_features
from parallel_experiments import UID_KEYS
from rolling_validation import DAY


def test_peer_timing_excludes_same_seconds_and_future_link_can_supply_chain_support():
    stream = pl.DataFrame({
        ID: [3, 1, 2, 4, 5, 6, 7],
        TIME: [8 * DAY + 10, 3 * DAY + 10, 3 * DAY + 10, 13 * DAY + 10,
               3 * DAY + 10, 5 * DAY, 5 * DAY],
        "card1": [1, 1, 1, 1, None, 2, 2], "addr1": [7] * 7, UID_KEYS[-1]: [0] * 7,
        "D3": [5., None, None, 5., 0., None, None],
    })
    out = peer_features(stream)
    assert out[ID].equals(stream[ID])
    assert out[NEXT_GAP].to_list() == pytest.approx([np.log1p(5 * DAY)] * 3 + [None] * 4)
    assert out[HAS_CHAIN].to_list() == [1., 0., 0., 1., None, 0., 0.]


def test_peer_features_with_all_keys_missing():
    stream = pl.DataFrame({ID: [9], TIME: [1], "card1": [None], "addr1": [7],
                           UID_KEYS[-1]: [0], "D3": [None]})
    assert peer_features(stream).row(0) == (9, None, None)
