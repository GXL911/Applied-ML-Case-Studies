from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


DATA = Path(__file__).parent / "data"
ITEM_KEYS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
HIERARCHY = [
    ["total"], ["state_id"], ["store_id"], ["cat_id"], ["dept_id"],
    ["state_id", "cat_id"], ["state_id", "dept_id"], ["store_id", "cat_id"],
    ["store_id", "dept_id"], ["item_id"], ["state_id", "item_id"], ["item_id", "store_id"],
]


def load_inputs():
    historical_days = [f"d_{day}" for day in range(1, 1942)]
    evaluation_days = [f"d_{day}" for day in range(1942, 1970)]
    with ZipFile(DATA / "m5.zip") as bundle:
        with bundle.open("sales_train_evaluation.csv") as source:
            train = pd.read_csv(source, dtype=dict.fromkeys(historical_days, np.int32))
        with bundle.open("sales_test_evaluation.csv") as source:
            test = pd.read_csv(source)
        with bundle.open("weights_evaluation.csv") as source:
            weights = pd.read_csv(source).set_index(["Level_id", "Agg_Level_1", "Agg_Level_2"])
    panel = train.loc[:, ITEM_KEYS].assign(total="Total")
    key = ["item_id", "store_id"]
    test = test.set_index(key)
    panel_index = pd.MultiIndex.from_frame(panel[key])
    assert panel_index.is_unique and test.index.is_unique
    assert len(panel_index) == len(test) == 30_490
    actual = test.reindex(panel_index)[evaluation_days].to_numpy(dtype=np.float64)

    with ZipFile(DATA / "winner.zip") as bundle:
        with bundle.open("0001 YJ_STU.csv") as source:
            winner = pd.read_csv(source).set_index("id")
    assert winner.index.is_unique
    submission_ids = panel["item_id"] + "_" + panel["store_id"] + "_evaluation"
    published_prediction = winner.reindex(submission_ids)[[f"F{step}" for step in range(1, 29)]].to_numpy()
    assert np.isfinite(actual).all() and np.isfinite(published_prediction).all()
    history = train[historical_days].to_numpy(dtype=np.int32)
    same_weekday = np.tile(history[:, -7:], (1, 4))
    return panel, history, actual, published_prediction, same_weekday, weights


def score():
    panel, history, actual, champion, same_weekday, weights = load_inputs()
    records = []
    for level, columns in enumerate(HIERARCHY, start=1):
        codes, groups = pd.MultiIndex.from_frame(panel[columns]).factorize(sort=True)
        keys = pd.MultiIndex.from_tuples([
            (f"Level{level}", group[0], group[1] if len(group) == 2 else "X")
            for group in groups
        ], names=weights.index.names)
        level_weights = weights.reindex(keys)["weight"].to_numpy()
        assert np.isfinite(level_weights).all() and np.isclose(level_weights.sum(), 1.0)
        aggregation = csr_matrix(
            (np.ones(len(codes), dtype=np.int32), (codes, np.arange(len(codes)))),
            shape=(len(groups), len(codes)),
        )
        past = aggregation @ history
        first_sale = (past > 0).argmax(axis=1)
        transitions = np.diff(past, axis=1)
        squared_change = np.einsum("ij,ij->i", transitions, transitions, dtype=np.float64)
        # The jump from leading zeroes to the first sale is outside the scale window.
        first_value = past[np.arange(len(groups)), first_sale].astype(np.float64)
        squared_change -= np.where(first_sale > 0, first_value ** 2, 0.0)
        del past, transitions
        eligible = level_weights > 0
        assert (squared_change[eligible] > 0).all()
        scale = squared_change[eligible] / (history.shape[1] - first_sale[eligible] - 1)
        grouped_truth = (aggregation @ actual)[eligible]
        scores = []
        for forecast in (same_weekday, champion):
            error = grouped_truth - (aggregation @ forecast)[eligible]
            rmsse = np.sqrt(np.mean(error ** 2, axis=1) / scale)
            scores.append(level_weights[eligible] @ rmsse)
        records.append((len(groups), *scores))

    result = pd.DataFrame(records, columns=["series", "same_weekday", "champion"])
    result.index = np.arange(1, len(result) + 1)
    assert result.series.sum() == 42_840
    totals = result.loc[:, ["same_weekday", "champion"]].mean()
    assert abs(totals["champion"] - 0.52043) < 1e-5, totals
    # The organizers report the seasonal-naive reference to three decimals.
    assert round(totals["same_weekday"], 3) == 0.847, totals
    print(result.to_string(float_format=lambda value: f"{value:.7f}"))
    print(totals.to_string(float_format=lambda value: f"{value:.7f}"))


if __name__ == "__main__":
    score()
