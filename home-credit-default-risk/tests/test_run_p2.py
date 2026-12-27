import numpy as np
import polars as pl
import pytest

from hcdr.run_p2 import logistic_design, metrics, numeric_arrays, split_assignments


def test_split_is_complete_and_stratified():
    ids = np.arange(100)
    y = np.tile([0, 0, 0, 0, 1], 20)
    dev, folds = split_assignments(ids, y)
    assert len(dev) == 80
    assert (folds == -1).sum() == 20
    assert set(folds[dev]) == set(range(5))
    assert y[dev].sum() == 16
    assert len(np.unique(dev)) == len(dev)


def test_split_is_invariant_to_input_order():
    ids = np.arange(100)
    y = np.tile([0, 0, 0, 0, 1], 20)
    _, first = split_assignments(ids, y)
    order = np.random.default_rng(12).permutation(len(ids))
    _, second = split_assignments(ids[order], y[order])
    assert np.array_equal(first[order], second)


def test_duplicate_ids_rejected():
    with pytest.raises(ValueError, match="Invalid labelled"):
        split_assignments(np.array([1, 1]), np.array([0, 1]))


def test_employment_sentinel_and_nonfinite():
    frame = pl.DataFrame({"DAYS_EMPLOYED": [-12, 365243], "x": [1.0, float("inf")]})
    values = numeric_arrays(frame, ["DAYS_EMPLOYED", "x"])
    assert values[0].tolist() == [-12, 1]
    assert np.isnan(values[1]).all()


def test_logistic_preprocessing_ignores_validation_categories():
    a = np.array([[1.0], [3.0], [np.nan]])
    b = np.array([[1000.0]])
    ca = np.array([["a"], ["b"], ["a"]])
    cb = np.array([["new"]])
    xt, xv = logistic_design(a, b, ca, cb)
    assert xt.shape[1] == xv.shape[1] == 4
    assert xv.toarray()[0, -2:].tolist() == [0, 0]
    assert abs(xt.toarray()[:, 0].mean()) < 1e-6


def test_metrics_reject_incomplete_oof():
    with pytest.raises(ValueError, match="Invalid probability"):
        metrics(np.array([0, 1]), np.array([0.1, np.nan]))
