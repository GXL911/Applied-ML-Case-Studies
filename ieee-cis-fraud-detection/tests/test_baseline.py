import numpy as np
import polars as pl

from baseline import PAST_PROXY, TIME, encode, prior_counts, proxy_groups, validation_masks


def test_chronological_boundary_keeps_ties_together_and_random_size_matches():
    time = np.array([1, 2, 3, 4, 5, 6, 7, 8, 8, 9])
    y = np.array([0, 1] * 5)
    masks, cutoff = validation_masks(time, y)

    assert cutoff == 8
    assert masks["chronological"].tolist() == [False] * 7 + [True] * 3
    assert masks["random"].sum() == masks["chronological"].sum()
    assert time[~masks["chronological"]].max() < time[masks["chronological"]].min()


def test_prior_counts_exclude_future_same_second_and_incomplete_keys():
    rows = pl.DataFrame({
        TIME: [30, 20, 10, 20, 20, 40],
        "card1": ["A", "A", "A", "A", "B", "A"],
        "card2": ["x", "x", "x", "x", "x", None],
        "addr1": ["Z"] * 6,
    })

    assert prior_counts(rows, PAST_PROXY).to_list() == [3, 1, 0, 1, 0, None]


def test_proxy_seen_requires_complete_reference_key_and_keeps_query_order():
    reference = pl.DataFrame({"card1": ["a", "a", "a"], "card2": ["x", None, "x"]})
    query = pl.DataFrame({"card1": ["a", "a", "a"], "card2": [None, "new", "x"]})

    groups = proxy_groups(reference, query, ("card1", "card2"))

    assert groups["incomplete"].tolist() == [True, False, False]
    assert groups["unseen_complete"].tolist() == [False, True, False]
    assert groups["seen"].tolist() == [False, False, True]


def test_category_dictionary_is_fitted_on_reference_rows():
    rows = pl.DataFrame({"TxnAmount": [1.0, 2.0, 3.0, 4.0], "ProductCD": ["W", "C", "C", "R"]})
    ref, val, indices, unknown = encode(rows, np.array([False, False, True, True]))

    assert indices == [1]
    assert ref[:, 1].tolist() == [1, 0]
    assert val[0, 1] == 0
    assert np.isnan(val[1, 1])
    assert unknown == {"ProductCD": 1}
