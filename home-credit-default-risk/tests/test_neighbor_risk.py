import numpy as np
import pytest

from hcdr.run_neighbor_risk import neighbor_features, nested_neighbors


def test_neighbors_use_same_score_availability_and_disjoint_references():
    n = np.nan
    x = np.array(
        [
            [0.1, n, n, 10],
            [0.8, n, n, 20],
            [0.5, 0.5, n, 15],
            [0.4, n, n, 15],
            [0.4, 0.4, n, 15],
            [n, n, n, 20],
        ]
    )
    y = np.array([0, 1, 1, 1, 1, 1])
    result = neighbor_features(x, y, np.array([0, 1, 2]), np.array([3, 4, 5]), k=2)
    assert result[0, 1] == pytest.approx(0.5)
    assert np.isfinite(result[0, 0])
    assert np.isnan(result[1:]).all()
    with pytest.raises(ValueError, match="overlap"):
        neighbor_features(x, y, np.array([0, 1]), np.array([0]), k=2)


def test_nested_features_exclude_outer_labels_and_the_inner_query_fold():
    x = np.column_stack([np.arange(12, dtype=float)] * 4) + 1
    folds = np.repeat(np.arange(3), 4)
    y = np.tile([0, 1], 6)
    base = nested_neighbors(x, y, folds, outer=0, k=2)
    changed = y.copy()
    changed[folds == 0] ^= 1
    assert np.array_equal(base, nested_neighbors(x, changed, folds, outer=0, k=2))
    changed[folds == 1] ^= 1
    check = nested_neighbors(x, changed, folds, outer=0, k=2)
    assert np.array_equal(base[folds == 1], check[folds == 1])
