import numpy as np

from rolling_diagnostics import pair_tables
from rolling_validation import WINDOW, partition, time_windows


def test_rolling_windows_are_adjacent_fixed_length_and_include_last_transaction():
    windows = time_windows(np.array([0, 4 * WINDOW]))

    assert [stop - start for start, stop in windows] == [WINDOW] * 3
    assert windows[0][1] == windows[1][0]
    assert windows[1][1] == windows[2][0]
    assert windows[-1][1] == 4 * WINDOW + 1


def test_equal_count_recent_comparison_uses_deterministic_ties_and_same_validation():
    time = np.array([0, 1, 2, 3, 5, 5, 7, 8, 9, 10, 10, 11, 15])
    ids = np.array([0, 1, 2, 3, 501, 500, 6, 7, 8, 9, 10, 11, 12])
    masks = partition(time, ids, start=10, stop=15, gap=7)

    assert ids[masks["validation"]].tolist() == [9, 10, 11]
    assert ids[masks["gap30"]].tolist() == [0, 1, 2, 3]
    assert ids[masks["matched_recent"]].tolist() == [501, 6, 7, 8]
    assert masks["full_no_gap"].sum() == 9
    assert not (masks["full_no_gap"] & masks["validation"]).any()


def test_pair_decomposition_gives_half_credit_to_ties():
    pairs, credit = pair_tables(
        np.array([1, 0, 1, 0]), np.array([0.6, 0.6, 0.8, 0.5]),
        np.array([0, 1, 1, 0]), size=2,
    )

    np.testing.assert_array_equal(pairs, [[1, 1], [1, 1]])
    np.testing.assert_array_equal(credit, [[1, 0.5], [1, 1]])
