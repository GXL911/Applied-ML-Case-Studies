import numpy as np
import polars as pl
import pytest

from baseline import ID, TIME
from d3_chain_experiment import CANDIDATES, CHAIN, PARENT, chain_features, d3_links
from parallel_experiments import UID_KEYS
from proxy_behavior_experiment import feature_labels
from rolling_validation import DAY


def test_d3_links_exclude_same_second_and_ambiguous_candidates_and_keep_incoming_links():
    stream = pl.DataFrame({
        ID: [30, 10, 20, 40, 41, 50, 60, 70, 88],
        TIME: [8 * DAY + 50, 10, 4 * DAY + 100, 10 * DAY + 20, 10 * DAY + 20,
               13 * DAY, 20 * DAY, 22 * DAY, 4 * DAY + 5],
        "card1": [1] * 7 + [None, 2],
        "addr1": [3] * 9,
        UID_KEYS[-1]: [0] * 9,
        "D3": [4., None, 4., 1., 0., 3., np.inf, 18., 4.],
        "TransactionAmt": [30., 10., 20., 40., 41., 50., 60., 70., 88.],
        "C13": [3., 1., 2., 1., 4., 5., 6., 7., 8.],
    })
    links = d3_links(stream)
    assert links[ID].equals(stream[ID])
    assert links[CANDIDATES].to_list() == [1, None, 1, 1, 0, 2, None, None, 0]
    assert links[PARENT].to_list() == [20, None, 10, 30, None, None, None, None, None]
    assert links[CHAIN].to_list() == [10, 10, 10, 10, 41, 50, 60, None, 88]
    fields = chain_features(stream, links)
    count, previous, amount, _, distinct = feature_labels("batch")
    assert fields[count].to_list() == [3., 3., 3., 3., 0., 0., 0., None, 0.]
    assert fields[previous][1] is None
    assert fields[previous][0] == pytest.approx((4 * DAY - 50) / DAY)
    assert fields[amount][2] == pytest.approx(80. / 3)
    assert fields[distinct][2] == 2


def test_d3_links_accept_empty_complete_key_set():
    stream = pl.DataFrame({ID: [1], TIME: [0], "card1": [None], "addr1": [3],
                           UID_KEYS[-1]: [0], "D3": [0.]})
    assert d3_links(stream).row(0) == (1, None, None, None)
