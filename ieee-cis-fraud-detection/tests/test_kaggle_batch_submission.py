import numpy as np
import polars as pl
import pytest

from baseline import ID, TARGET
from kaggle_batch_submission import make_submission


def test_submission_uses_template_order_and_rejects_missing_ids():
    template = pl.DataFrame({ID: [2, 1], TARGET: [0.0, 0.0]})
    scores = np.array([0.2, 0.1])
    output = make_submission(template, pl.Series(ID, [1, 2]), scores)
    assert output[ID].to_list() == [2, 1]
    assert output[TARGET].to_list() == [0.1, 0.2]
    with pytest.raises(ValueError, match="exactly match"):
        make_submission(template, pl.Series(ID, [1, 3]), scores)
    with pytest.raises(ValueError, match="finite probabilities"):
        make_submission(template, pl.Series(ID, [1, 2]), np.array([np.nan, 0.1]))
