import numpy as np
import polars as pl
import pytest

from baseline import ID, TIME
from card1_frequency_experiment import BATCH, HISTORICAL, frequency_features
from kaggle_e029_submission import unsupported_w
from parallel_experiments import UID_KEYS
from proxy_behavior_experiment import entity_statistics
from rolling_validation import DAY


def test_frequency_excludes_self_preserves_unseen_and_missing():
    tx = pl.DataFrame({ID: [8, 1, 3, 2, 9, 5, 4, 7],
                       "card1": ["1", "1", "2", "1", "3", "3", None, None]})
    is_test = np.array([False, False, False, True, True, True, True, False])
    out = frequency_features(tx, is_test)
    assert out[ID].equals(tx[ID])
    assert out[HISTORICAL].to_list() == pytest.approx(
        [np.log(2), np.log(2), 0., np.log(3), 0., 0., None, None],
    )
    assert out[BATCH].to_list() == pytest.approx(
        [np.log(3), np.log(3), 0., np.log(3), np.log(2), np.log(2), None, None],
    )


def test_e029_mask_selects_only_unsupported_w_in_unseen_coarse_groups():
    stream = pl.DataFrame({
        ID: list(range(9)), TIME: [0, 3 * DAY, 20 * DAY, 3 * DAY, 7 * DAY, 12 * DAY, 8 * DAY, 8 * DAY, 9 * DAY],
        "card1": [9, 1, 1, 2, 2, 9, 3, 3, 1], "addr1": [4] * 9, UID_KEYS[-1]: [1] * 9,
        "D3": [None, None, None, None, 4., None, None, None, None],
        "ProductCD": ["W", "W", "W", "W", "W", "W", "W", "W", "C"],
        "TransactionAmt": [10.] * 9, "C13": [1.] * 9,
    })
    coarse = entity_statistics(stream, UID_KEYS)
    mask = unsupported_w(stream, np.arange(9) != 0, coarse)
    assert mask.tolist() == [True, True, False, False, False, False, False, False]
