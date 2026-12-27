import numpy as np
from sklearn.metrics import average_precision_score

from long_proxy_batch import ap_order, weighted_ap


def test_weighted_ap_keeps_ties_together_and_ignores_unselected_days():
    y = np.array([0, 1, 0, 1, 0, 1, 0], dtype=np.int8)
    score = np.array([0.1, 0.6, 0.6, 0.9, 0.8, 0.3, 0.1])
    days = np.array([0, 0, 1, 2, 2, 1, 3])
    order, ties = ap_order(score)
    for drawn in (np.array([1, 1, 1, 1]), np.array([2, 2, 0, 0]), np.array([0, 0, 3, 1])):
        weights = drawn[days]
        expected = average_precision_score(y, score, sample_weight=weights)
        assert np.isclose(weighted_ap(y[order], weights[order], ties), expected, atol=1e-14)
