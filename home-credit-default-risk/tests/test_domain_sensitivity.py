import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from hcdr.run_domain_sensitivity import pair_table, scenario_weights


def test_weighted_pair_counts_include_both_cells_and_ties():
    y = np.array([1, 0, 1, 0, 1, 0])
    prediction = np.array([0.7, 0.6, 0.5, 0.7, 0.9, 0.8])
    cell = np.array([0, 0, 0, 1, 1, 1])
    w = scenario_weights(np.array([3, 3]), np.array([1, 3]))
    counts, correct = pair_table(y, prediction, cell, 2)
    assert correct[0, 1] == 0.5
    pair_weight = np.outer(w, w)
    weighted = (correct * pair_weight).sum() / (counts * pair_weight).sum()
    assert weighted == pytest.approx(roc_auc_score(y, prediction, sample_weight=w[cell]))
