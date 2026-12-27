from collections import Counter

import numpy as np
import polars as pl
import pytest

from hcdr import run_installment_recency as experiment
from hcdr.run_installment_recency import (
    DATE,
    DUE,
    KEY,
    LATEST,
    LOAN,
    ORDERED,
    WINDOW,
    installment_blocks,
    latest_records,
    ordered_features,
    publish_parquet,
    read_checkpoint,
)


def test_latest_preserves_raw_row_multiplicity_and_resolves_boundary_ties():
    stream = pl.DataFrame({
        KEY: [1] * 7,
        DATE: [-1, -1, -2, -3, -4, -4, -10],
        DUE: [-2, -2, -4, -4, -8, -5, -15],
        LOAN: [1, 1, 2, 2, 3, 4, 5],
        "SIGNAL": [1, 1, 2, 1, 4, 1, 5],
    })
    selection = Counter(latest_records(stream.lazy(), 5).collect().rows())
    assert selection == Counter(latest_records(stream.reverse().lazy(), 5).collect().rows())
    assert selection[(1, -1, -2, 1, 1)] == 2
    assert selection[(1, -4, -5, 4, 1)] == 1
    assert (1, -4, -8, 3, 4) not in selection


def test_same_statistics_for_window_and_latest_with_distinct_selection():
    stream = pl.DataFrame({
        KEY: [1, 1, 1, 2],
        DATE: [-10, -30, -31, -60],
        DUE: [-15, -30, -33, -63],
        LOAN: [11, 11, 12, 22],
        "SIGNAL": [5.0, 0.0, 2.0, 3.0],
    })
    spine = pl.DataFrame({KEY: [3, 1, 2]})
    blocks = installment_blocks(stream.lazy(), spine)
    window, _ = blocks[WINDOW]
    latest, _ = blocks[LATEST]
    assert window[KEY].equals(spine[KEY])
    assert latest[KEY].equals(spine[KEY])
    assert window[f"{WINDOW}_ROWS"].to_list() == [0, 2, 0]
    assert latest[f"{LATEST}_ROWS"].to_list() == [0, 3, 1]
    assert window[f"{WINDOW}_SIGNAL_MEAN"].to_list() == [None, 2.5, None]
    assert latest[f"{LATEST}_POS_RATE"].to_list() == [None, 2 / 3, 1.0]


def test_order_features_distinguish_reversed_behavior_and_skip_same_day_split():
    stream = pl.DataFrame({
        KEY: [1] * 4 + [2] * 4 + [3] * 3,
        DATE: [-20, -40, -60, -80] * 2 + [-30, -35, -35],
        DUE: [-27, -47, -60, -80, -20, -40, -67, -87, -30, -35, -40],
        LOAN: [10] * 11,
        "SIGNAL": [7, 7, 0, 0, 0, 0, 7, 7, 0, 0, 5],
    })
    spine = pl.DataFrame({KEY: [4, 2, 1, 3]})
    latest, _ = installment_blocks(stream.lazy(), spine)[LATEST]
    assert latest.drop(KEY).row(1) == latest.drop(KEY).row(2)
    result = ordered_features(latest_records(stream.lazy(), 5), spine)
    assert result.rows() == [(4, None, None), (2, -7.0, -1.0), (1, 7.0, 1.0), (3, None, None)]


def test_checkpoint_is_immutable_and_checks_fold_snapshot_and_order(tmp_path):
    ids = pl.Series(KEY, [12, 20])
    path = tmp_path / "fold.parquet"
    probabilities = pl.DataFrame({KEY: ids, "prediction": [0.25, 0.75]})
    metadata = {"experiment": ORDERED, "fold": 2, "features_sha256": "example"}
    assert publish_parquet(path, probabilities, metadata)
    assert not publish_parquet(path, probabilities.reverse(), metadata)
    scores, observed = read_checkpoint(path, ids, ORDERED, 2, "example")
    assert scores.tolist() == [0.25, 0.75] and observed == metadata
    with pytest.raises(ValueError, match="checkpoint|Checkpoint"):
        read_checkpoint(path, ids.reverse(), ORDERED, 2, "example")
    with pytest.raises(ValueError, match="checkpoint|Checkpoint"):
        read_checkpoint(path, ids, ORDERED, 2, "another snapshot")


def test_fold_resume_fits_only_missing_arms(tmp_path, monkeypatch):
    path = tmp_path / "features.parquet"
    pl.DataFrame({
        KEY: [1, 2, 3, 4],
        "fold": [0, 0, 1, 1],
        "raw": np.array([1, 2, 3, 4], dtype=np.float32),
        "existing": np.array([0, 1, 0, 1], dtype=np.float32),
    }).write_parquet(path)
    metadata = {
        "base_fields": ["raw", "existing"],
        "numeric_end": 1,
        "categorical_end": 1,
        "arm_fields": {arm: [] for arm in experiment.ARMS},
        "signature": {"model_config": {}},
    }
    count = 0

    def interrupted_fit(*_):
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError("stopped after one arm")
        return np.array([0.1, 0.9]), {"trees": 1}

    monkeypatch.setattr(experiment, "fit_predict", interrupted_fit)
    options = {"path": path, "feature_hash": "snapshot", "metadata": metadata,
               "y": np.array([0, 1, 0, 1])}
    with pytest.raises(RuntimeError, match="stopped after one arm"):
        experiment.fit_fold(0, **options)
    assert len(list(tmp_path.glob("fold-*.parquet"))) == 1
    experiment.fit_fold(0, **options)
    assert count == 5 and len(list(tmp_path.glob("fold-*.parquet"))) == 4
