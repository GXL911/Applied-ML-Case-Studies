"""Synthetic unit tests and independent reference scorer for M5 WRMSSE."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

M5_SRC = Path(__file__).resolve().parents[1] / "work" / "m5"
if str(M5_SRC) not in sys.path:
    sys.path.insert(0, str(M5_SRC))

from m5_metrics import HIERARCHY, M5Metrics, OFFICIAL_TOTAL_SERIES  # noqa: E402


def _make_micro_panel() -> pd.DataFrame:
    """8-series balanced hierarchy spanning 2 states, 2 stores, 2 categories, 2 depts, 2 items."""
    rows = []
    for state, store in (("CA", "CA_1"), ("TX", "TX_1")):
        for cat, dept in (("FOODS", "FOODS_1"), ("HOBBIES", "HOBBIES_1")):
            for item_idx in (1, 2):
                rows.append({
                    "item_id": f"{dept}_00{item_idx}",
                    "dept_id": dept,
                    "cat_id": cat,
                    "store_id": store,
                    "state_id": state,
                })
    return pd.DataFrame(rows)


def _reference_wrmsse(
    panel: pd.DataFrame,
    history: np.ndarray,
    price_history: np.ndarray,
    truth: np.ndarray,
    prediction: np.ndarray,
) -> dict:
    """Simple, transparent, unoptimized WRMSSE reference implementation."""
    recent_units = history[-28:]
    bottom_rev = np.sum(recent_units * np.nan_to_num(price_history), axis=0)
    total_rev = float(np.sum(bottom_rev))

    df = panel.assign(total="Total")
    by_level: dict[str, float] = {}
    for label, cols in HIERARCHY:
        level_score = 0.0
        by_arg = cols[0] if len(cols) == 1 else cols
        for _, idxs in df.groupby(by_arg, sort=True).groups.items():
            idx_arr = np.asarray(list(idxs), dtype=int)
            rev = float(np.sum(bottom_rev[idx_arr]))
            if rev <= 0.0:
                continue
            weight = rev / total_rev
            hist_series = np.sum(history[:, idx_arr], axis=1)
            first_pos = int(np.argmax(hist_series > 0))
            active_hist = hist_series[first_pos:]
            diffs = np.diff(active_hist)
            scale = float(np.mean(diffs ** 2))
            truth_series = np.sum(truth[:, idx_arr], axis=1)
            pred_series = np.sum(prediction[:, idx_arr], axis=1)
            mse = float(np.mean((truth_series - pred_series) ** 2))
            level_score += weight * math.sqrt(mse / scale)
        by_level[label] = level_score
    return {"wrmsse": float(np.mean(list(by_level.values()))), "by_level": by_level}


def test_12_level_hierarchy_and_reference_scorer_parity():
    panel = _make_micro_panel()
    rng = np.random.default_rng(2026)
    history = rng.integers(0, 6, size=(40, len(panel))).astype(np.float64)
    # Force leading zeros on half the series to exercise active-start logic.
    history[:10, 0] = 0.0
    history[:15, 3] = 0.0
    prices = rng.uniform(1.5, 5.0, size=(28, len(panel)))
    truth = rng.integers(0, 5, size=(7, len(panel))).astype(np.float64)
    pred = np.clip(truth + rng.normal(0.0, 0.8, size=truth.shape), 0.0, None)

    metrics = M5Metrics(panel, expected_total_series=None)
    assert len(metrics.levels) == 12
    prepared, max_err = metrics.prepare(history, prices)
    assert max_err == 0.0

    fast = metrics.evaluate(prepared, truth, pred)
    ref = _reference_wrmsse(panel, history, prices, truth, pred)
    assert math.isclose(fast["wrmsse"], ref["wrmsse"], rel_tol=1e-12, abs_tol=1e-12)
    for label, _ in HIERARCHY:
        assert math.isclose(fast["by_level"][label], ref["by_level"][label], rel_tol=1e-12, abs_tol=1e-12)


def test_hand_calculated_rmsse_excludes_leading_zero_transition():
    panel = pd.DataFrame([{
        "item_id": "FOODS_1_001",
        "dept_id": "FOODS_1",
        "cat_id": "FOODS",
        "store_id": "CA_1",
        "state_id": "CA",
    }])
    # Leading zeros before index 3; active diffs are [4-2, 2-4, 6-2] = [2, -2, 4] -> mean sq = (4+4+16)/3 = 8.0.
    history = np.array([[0], [0], [0], [2], [4], [2], [6]], dtype=np.float64)
    prices = np.full((7, 1), 2.5, dtype=np.float64)
    truth = np.array([[5], [3]], dtype=np.float64)
    pred = np.array([[3], [5]], dtype=np.float64)  # squared errors = [4, 4] -> MSE = 4.0

    metrics = M5Metrics(panel, expected_total_series=None)
    prepared, _ = metrics.prepare(history, prices)
    result = metrics.evaluate(prepared, truth, pred)

    expected_rmsse = math.sqrt(4.0 / 8.0)
    assert math.isclose(result["wrmsse"], expected_rmsse, rel_tol=1e-12, abs_tol=1e-12)
    assert all(math.isclose(v, expected_rmsse, rel_tol=1e-12) for v in result["by_level"].values())


def test_weights_depend_only_on_last_28_days_and_match_archived_weights():
    panel = _make_micro_panel().iloc[:2].reset_index(drop=True)
    history = np.zeros((35, 2), dtype=np.float64)
    # Huge sales BEFORE the last 28 days must NOT affect weights.
    history[:7, 0] = 1000.0
    history[7:, 0] = np.tile([1.0, 2.0], 14)  # sum = 42 units @ price 2.0 => rev 84
    history[7:, 1] = np.tile([2.0, 4.0], 14)  # sum = 84 units @ price 1.0 => rev 84
    prices = np.column_stack([np.full(28, 2.0), np.full(28, 1.0)])

    metrics = M5Metrics(panel, expected_total_series=None)
    prepared, _ = metrics.prepare(history, prices)
    # Equal last-28-day revenue -> equal weights (0.5 each) at bottom level.
    _, _, bottom_mult = prepared[-1]
    scale_0 = math.sqrt(np.mean(np.diff(history[:, 0]) ** 2))
    scale_1 = math.sqrt(np.mean(np.diff(history[7:, 1]) ** 2))
    np.testing.assert_allclose(bottom_mult, [0.5 / scale_0, 0.5 / scale_1], rtol=1e-12)


def test_missing_price_on_positive_sale_rejected_but_zero_sale_allowed():
    panel = _make_micro_panel().iloc[:2].reset_index(drop=True)
    history = np.array([[1, 0], [2, 0], [1, 3], [3, 1]], dtype=np.float64)
    bad_prices = np.array([[1.0, np.nan], [1.0, np.nan], [1.0, np.nan], [1.0, 2.0]])
    metrics = M5Metrics(panel, expected_total_series=None)
    with pytest.raises(ValueError, match="no matching price"):
        metrics.prepare(history, bad_prices)

    ok_prices = np.array([[1.0, np.nan], [1.0, np.nan], [1.0, 2.0], [1.0, 2.0]])
    prepared, _ = metrics.prepare(history, ok_prices)
    assert len(prepared) == 12


def test_zero_revenue_series_excluded_and_constant_active_series_rejected():
    panel = _make_micro_panel().iloc[:2].reset_index(drop=True)
    # Series 1 has zero sales in the entire window -> weight 0 -> safely excluded.
    history = np.array([[1, 0], [3, 0], [2, 0], [4, 0]], dtype=np.float64)
    prices = np.ones((4, 2), dtype=np.float64)
    metrics = M5Metrics(panel, expected_total_series=None)
    prepared, _ = metrics.prepare(history, prices)
    out = metrics.evaluate(prepared, np.array([[2.0, 99.0]]), np.array([[2.0, 0.0]]))
    # At item levels, the zero-revenue series has weight 0 so its error contributes 0.0;
    # at aggregated levels (e.g. Total), its error still enters the summed hierarchy total!
    assert out["by_level"]["Item"] == 0.0
    assert out["by_level"]["State × item"] == 0.0
    assert out["by_level"]["Store × item"] == 0.0
    assert out["by_level"]["Total"] > 0.0

    # Active series with constant positive history has zero RMSSE scale -> explicit ValueError.
    const_history = np.full((5, 2), 3.0, dtype=np.float64)
    with pytest.raises(ValueError, match="Undefined RMSSE scale"):
        metrics.prepare(const_history, np.ones((5, 2), dtype=np.float64))


def test_official_42840_contract_enforced_by_default():
    panel = _make_micro_panel()
    with pytest.raises(ValueError, match=str(OFFICIAL_TOTAL_SERIES)):
        M5Metrics(panel)


def test_forecast_origin_cutoff_invariance_and_negative_inputs():
    panel = _make_micro_panel()
    rng = np.random.default_rng(7)
    full_sales = rng.integers(1, 5, size=(50, len(panel))).astype(np.float64)
    full_prices = rng.uniform(1.0, 4.0, size=(50, len(panel)))

    origin = 35
    mutated_sales = full_sales.copy()
    mutated_sales[origin:, :] = 9999.0
    metrics = M5Metrics(panel, expected_total_series=None)

    prep_a, _ = metrics.prepare(full_sales[:origin], full_prices[origin - 28:origin])
    prep_b, _ = metrics.prepare(mutated_sales[:origin], full_prices[origin - 28:origin])
    truth = full_sales[origin:origin + 7]
    pred = np.full_like(truth, 2.5)
    assert metrics.evaluate(prep_a, truth, pred) == metrics.evaluate(prep_b, truth, pred)

    with pytest.raises(ValueError):
        metrics.evaluate(prep_a, truth, pred[:-1])
    bad_pred = pred.copy()
    bad_pred[0, 0] = np.nan
    with pytest.raises(ValueError):
        metrics.evaluate(prep_a, truth, bad_pred)
    with pytest.raises(ValueError):
        metrics.prepare(np.zeros((10, len(panel))), np.ones((10, len(panel))))


def test_reconciliation_preserves_store_totals_and_closure_leads():
    """Verify StoreDecomposition, department share allocation, and store-total reconciliation."""
    from run_bottleneck_audit import StoreDecomposition
    from run_department_volume_shares import allocate
    from run_store_timing_diagnostic import adjust_store_totals

    panel = _make_micro_panel()
    decomp = StoreDecomposition(panel)
    rng = np.random.default_rng(123)
    point = rng.uniform(1.0, 10.0, size=(28, len(panel)))
    dept_forecast = rng.uniform(5.0, 25.0, size=(28, decomp.by_store_department.shape[0]))

    # 1. Exact multiplicative decomposition round-trip.
    rebuilt = decomp.combine(decomp.components(point))
    np.testing.assert_allclose(rebuilt, point, rtol=1e-12, atol=1e-12)

    # 2. Department-share allocation conserves every store's daily total and freezes closure leads.
    closure_leads = [2, 15]
    allocated = allocate(point, dept_forecast, decomp, weight=0.50, closure_leads=closure_leads)
    np.testing.assert_allclose(
        (decomp.by_store @ allocated.T).T,
        (decomp.by_store @ point.T).T,
        rtol=1e-12,
        atol=1e-9,
    )
    np.testing.assert_array_equal(allocated[closure_leads], point[closure_leads])
    assert np.all(allocated >= 0.0) and np.isfinite(allocated).all()

    # 3. Weekly store-total reconciliation matches target totals and fails closed on zero blocks.
    store_indices = [np.flatnonzero(decomp.store_codes == s) for s in range(decomp.by_store.shape[0])]
    observed = rng.uniform(2.0, 12.0, size=(28, len(panel)))
    adjusted = adjust_store_totals(point, observed, store_indices, width=7)
    for positions in store_indices:
        got_weekly = adjusted[:, positions].sum(axis=1).reshape(4, 7).sum(axis=1)
        exp_weekly = observed[:, positions].sum(axis=1).reshape(4, 7).sum(axis=1)
        np.testing.assert_allclose(got_weekly, exp_weekly, rtol=1e-12, atol=1e-9)

    zero_block = point.copy()
    zero_block[:7, store_indices[0]] = 0.0
    with pytest.raises(ValueError, match="zero forecast block"):
        adjust_store_totals(zero_block, observed, store_indices, width=7)


def test_submission_id_order_and_duplicate_rejection():
    """Verify official <item_id>_<store_id>_<block> ordering and fail-closed checks."""
    from run_submission import FORECAST_COLUMNS, assert_ids

    panel = _make_micro_panel()
    assert len(FORECAST_COLUMNS) == 28 and FORECAST_COLUMNS[0] == "F1" and FORECAST_COLUMNS[-1] == "F28"

    valid_ids = panel["item_id"] + "_" + panel["store_id"] + "_evaluation"
    checked = assert_ids(panel, valid_ids, "evaluation")
    assert checked.tolist() == valid_ids.tolist()

    # Swapped row order must fail closed.
    swapped = pd.Series(list(reversed(valid_ids.tolist())))
    with pytest.raises(ValueError, match="Unexpected training IDs"):
        assert_ids(panel, swapped, "evaluation")

    # Wrong block suffix must fail closed.
    wrong_block = panel["item_id"] + "_" + panel["store_id"] + "_validation"
    with pytest.raises(ValueError, match="Unexpected training IDs"):
        assert_ids(panel, wrong_block, "evaluation")

    # Duplicate IDs must fail closed even on a 2-row panel.
    dup_panel = pd.concat([panel.iloc[[0]], panel.iloc[[0]]], ignore_index=True)
    dup_ids = dup_panel["item_id"] + "_" + dup_panel["store_id"] + "_evaluation"
    with pytest.raises(ValueError, match="Unexpected training IDs"):
        assert_ids(dup_panel, dup_ids, "evaluation")


def test_micro_replay_csv_precision_and_sha256_determinism(tmp_path):
    """Independent micro-replays must produce byte-identical CSV SHA-256 and matching WRMSSE."""
    from replay_final_models import csv_precision
    from run_bottleneck_audit import StoreDecomposition
    from run_department_volume_shares import allocate
    from run_experiment import digest
    from run_submission import FORECAST_COLUMNS, assert_ids

    panel = _make_micro_panel()
    ids = assert_ids(panel, panel["item_id"] + "_" + panel["store_id"] + "_evaluation", "evaluation")
    rng = np.random.default_rng(2026)
    history = rng.integers(1, 6, size=(40, len(panel))).astype(np.float64)
    prices = rng.uniform(1.5, 4.5, size=(28, len(panel)))
    truth = rng.integers(1, 6, size=(28, len(panel))).astype(np.float64)
    raw_point = rng.uniform(0.5, 8.0, size=(28, len(panel)))
    decomp = StoreDecomposition(panel)
    dept_fc = rng.uniform(4.0, 20.0, size=(28, decomp.by_store_department.shape[0]))

    def _build_replay_csv(dest: Path) -> tuple[Path, np.ndarray]:
        reconciled = allocate(csv_precision(raw_point), dept_fc, decomp, weight=0.50, closure_leads=[])
        frame = pd.DataFrame(reconciled.T, index=ids, columns=FORECAST_COLUMNS)
        frame.index.name = "id"
        frame.to_csv(dest, float_format="%.10f")
        return dest, reconciled

    csv_a, pred_a = _build_replay_csv(tmp_path / "replay_a.csv")
    csv_b, pred_b = _build_replay_csv(tmp_path / "replay_b.csv")

    assert digest(csv_a) == digest(csv_b)

    reloaded = pd.read_csv(csv_a).set_index("id").reindex(ids)[FORECAST_COLUMNS].to_numpy(dtype=np.float64).T
    np.testing.assert_allclose(reloaded, pred_a, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(pred_a, pred_b, rtol=0.0, atol=0.0)

    metrics = M5Metrics(panel, expected_total_series=None)
    prepared, _ = metrics.prepare(history, prices)
    score_direct = metrics.evaluate(prepared, truth, csv_precision(pred_a))
    score_reloaded = metrics.evaluate(prepared, truth, reloaded)
    assert math.isclose(score_direct["wrmsse"], score_reloaded["wrmsse"], rel_tol=1e-12, abs_tol=1e-12)

