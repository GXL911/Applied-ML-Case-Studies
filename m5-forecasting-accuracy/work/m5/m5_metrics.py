"""M5 aggregation and WRMSSE using information available at each forecast origin."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


ITEM_KEYS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
HIERARCHY = [
    ("Total", ["total"]),
    ("State", ["state_id"]),
    ("Store", ["store_id"]),
    ("Category", ["cat_id"]),
    ("Department", ["dept_id"]),
    ("State × category", ["state_id", "cat_id"]),
    ("State × department", ["state_id", "dept_id"]),
    ("Store × category", ["store_id", "cat_id"]),
    ("Store × department", ["store_id", "dept_id"]),
    ("Item", ["item_id"]),
    ("State × item", ["state_id", "item_id"]),
    ("Store × item", ["item_id", "store_id"]),
]
WEIGHT_KEYS = ["Level_id", "Agg_Level_1", "Agg_Level_2"]


class M5Metrics:
    def __init__(self, panel):
        self.levels = []
        panel = panel.assign(total="Total")
        for label, columns in HIERARCHY:
            codes, groups = pd.MultiIndex.from_frame(panel[columns]).factorize(sort=True)
            aggregation = csr_matrix(
                (np.ones(len(codes), dtype=np.int32), (codes, np.arange(len(codes)))),
                shape=(len(groups), len(codes)),
            )
            self.levels.append((label, groups, aggregation))
        assert sum(len(groups) for _, groups, _ in self.levels) == 42_840

    def prepare(self, history, price_history, official_weights=None):
        """Use time × series arrays and the last 28 days of observed revenue."""
        recent_units = history[-28:]
        if np.any((recent_units > 0) & ~np.isfinite(price_history)):
            raise ValueError("A positive sale has no matching price in the weight window")
        revenue = np.sum(recent_units * np.nan_to_num(price_history), axis=0)
        assert np.isfinite(revenue).all() and revenue.sum() > 0
        expected_levels = (
            official_weights.set_index(WEIGHT_KEYS)["weight"]
            if official_weights is not None else None
        )
        prepared = []
        max_weight_error = 0.0
        for level, (label, groups, aggregation) in enumerate(self.levels, start=1):
            weight = (aggregation @ revenue) / revenue.sum()
            if expected_levels is not None:
                keys = pd.MultiIndex.from_tuples(
                    [(f"Level{level}", group[0], group[1] if len(group) == 2 else "X")
                     for group in groups],
                    names=WEIGHT_KEYS,
                )
                expected = expected_levels.reindex(keys).to_numpy()
                assert np.isfinite(expected).all()
                max_weight_error = max(max_weight_error, np.abs(weight - expected).max())

            past = (aggregation @ history.T).T
            first_sale = (past > 0).argmax(axis=0)
            changes = np.diff(past, axis=0)
            sum_squared = np.einsum("ij,ij->j", changes, changes, dtype=np.float64)
            first_quantity = past[first_sale, np.arange(len(groups))].astype(np.float64)
            # Exclude the transition from leading zeroes to the first observed sale.
            sum_squared -= np.where(first_sale > 0, first_quantity ** 2, 0.0)
            active = weight > 0
            scale_count = len(history) - first_sale[active] - 1
            assert (scale_count > 0).all() and (sum_squared[active] > 0).all()
            multiplier = weight[active] / np.sqrt(sum_squared[active] / scale_count)
            prepared.append((label, aggregation[active], multiplier))
        if expected_levels is not None and max_weight_error > 1e-8:
            raise ValueError(f"Maximum error against archived weights: {max_weight_error}")
        return prepared, float(max_weight_error)

    @staticmethod
    def evaluate(prepared, truth, prediction):
        if truth.shape != prediction.shape or not np.isfinite(prediction).all():
            raise ValueError("Forecast shape or values do not match the scoring contract")
        errors = (truth - prediction).T
        by_level = {}
        for label, active_aggregation, multiplier in prepared:
            aggregated_error = active_aggregation @ errors
            rmse = np.sqrt(np.mean(aggregated_error ** 2, axis=1))
            by_level[label] = float(multiplier @ rmse)
        return {"wrmsse": float(np.mean(list(by_level.values()))), "by_level": by_level}
