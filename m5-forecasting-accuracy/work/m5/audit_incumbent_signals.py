"""Audit hierarchy contributions and forecast-time weekly signals for the incumbent."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

import cache_network_residual_inputs as cache
import run_experiment as base
from audit_store_day_shape import cached_windows
from run_bottleneck_audit import StoreDecomposition, score_context
from run_store_day_profiles import aggregates
from score_round02_confirmation import scoring_support


ROOT = Path(__file__).resolve().parent
HORIZON = base.HORIZON


def correlate(signal, error):
    signal, error = signal.ravel(), error.ravel()
    if np.std(signal) < 1e-12 or np.std(error) < 1e-12:
        return None
    return float(np.corrcoef(signal, error)[0, 1])


def weekly(daily):
    return daily.reshape(-1, 7, daily.shape[1]).sum(axis=1)


def previous_bias(data, origin, run, signature, predicted_week, actual_week):
    realized, predicted = [], []
    anchors = cache.anchors(origin)[-2:]
    for anchor in anchors:
        assert anchor + HORIZON <= origin
        totals, _ = cache.load_totals(run, anchor, signature)
        predicted.append(totals.sum(axis=0))
        realized.append(aggregates(data.history[anchor:anchor + HORIZON], data.stores).sum(axis=0))
    signal = np.sum(realized, axis=0) / np.sum(predicted, axis=0) - 1
    needed = actual_week / predicted_week - 1
    signs = np.sign(np.broadcast_to(signal, needed.shape))
    return {"anchors": anchors, "correlation": correlate(np.broadcast_to(signal, needed.shape), needed),
        "pooled_past_actual_divided_by_forecast_minus_one": float(np.sum(realized) / np.sum(predicted) - 1),
        "direction_matches": int((signs == np.sign(needed)).sum()), "observations": needed.size,
        "actual_above_forecast": int((needed > 0).sum()), "actual_below_forecast": int((needed < 0).sum())}


def department_data(data, origin, aggregation, groups, points, truth, score_weights):
    past_price = data.prices(slice(origin - 28, origin))
    past_sales = data.history[origin - 28:origin]
    weights = aggregation @ np.sum(past_sales * np.nan_to_num(past_price), axis=0)
    assert (weights > 0).all()
    price_count = np.isfinite(past_price).sum(axis=0)
    typical = np.divide(np.nansum(past_price, axis=0), price_count,
                        out=np.full(price_count.shape, np.nan, dtype=float), where=price_count > 0)
    future = data.prices(slice(origin, origin + HORIZON))
    reference_units = past_sales.sum(axis=0)
    units_by_group = aggregation @ reference_units
    offered = np.isfinite(future)
    discounts = offered & (future <= 0.95 * typical[None, :])
    available = weekly((aggregation @ (offered * reference_units).T).T) / (7 * units_by_group)
    exposure = weekly((aggregation @ (discounts * reference_units).T).T) / (7 * units_by_group)
    store_states = data.panel.drop_duplicates("store_id").set_index("store_id")["state_id"]
    snap_columns = [f"snap_{store_states[store]}" for store, _ in groups]
    snap = data.calendar.iloc[origin:origin+HORIZON][snap_columns].to_numpy(dtype=float)
    snap_exposure = weekly(snap) / 7
    predicted_units = weekly((aggregation @ points.T).T)
    actual_units = weekly((aggregation @ truth.T).T)
    needed = actual_units / predicted_units - 1
    within_group = needed - needed.mean(axis=0, keepdims=True)
    rms = np.sqrt(np.mean((aggregation @ (truth - points).T)**2, axis=1))
    contributions = score_weights * rms
    rows = []
    for dept in sorted(set(groups.get_level_values(1))):
        indexes = groups.get_level_values(1) == dept
        rows.append({"department": dept, "weighted_rmsse": float(contributions[indexes].sum()),
                     "score_weight_share": float(weights[indexes].sum()/weights.sum())})
    correlations = {}
    for label, value in (("known_discount_exposure", exposure), ("known_availability", available), ("snap_days", snap_exposure)):
        correlations[label] = correlate(value - value.mean(axis=0, keepdims=True), within_group)
    return rows, {"within_store_department_correlation_with_weekly_error": correlations,
                  "number_of_store_department_weeks": needed.size,
                  "mean_discount_exposure": float(exposure.mean()),
                  "positive_discount_cells": int((exposure > 0).sum()),
                  "mean_availability": float(available.mean())}


def department_probe(data, origin, hierarchy, forecast, truth, prepared):
    volume, share, item = hierarchy.components(forecast)
    recent = (hierarchy.by_store_department @ data.history[origin-28:origin].T).T.reshape(4, 7, -1).sum(axis=0)
    recent_store = np.column_stack([recent[:, hierarchy.department_store == store].sum(axis=1)
                                   for store in range(len(data.stores))])
    assert (recent_store > 0).all()
    recent_share = (recent / recent_store[:, hierarchy.department_store])[np.arange(HORIZON) % 7]
    candidate = hierarchy.combine((volume, 0.75*share + 0.25*recent_share, item))
    np.testing.assert_allclose((hierarchy.by_store @ candidate.T).T, volume, rtol=1e-12, atol=1e-9)
    return data.metrics.evaluate(prepared, truth, candidate)


def audit(archive, workspace, outputs):
    receipt = outputs / "M5-store-day-mix-kaggle-result.json"
    source = base.read_json(receipt)
    assert source["submission"]["privateScore"] == "0.62908"
    assert base.digest(outputs / source["submission"]["fileName"]) == source["submission_sha256"]
    environment = base.environment(archive)
    data = base.Data(archive)
    hierarchy = StoreDecomposition(data.panel)
    runs = workspace / "network-residual"
    frozen = base.read_json(runs / "development.json")
    signature = frozen["stamps"]["cache"]
    assert signature["round_one"]["upstream"]["round_one_environment"] == environment
    windows = []
    for origin, prediction, score in cached_windows(workspace, outputs, data):
        assert origin not in (1675, base.CONFIG["final_origin"])
        if origin == 1913:
            prepared, _ = score_context(archive, data, origin)
        else:
            prepared, _, _, _ = scoring_support(data, origin)
        truth = data.history[origin:origin+HORIZON]
        scores = data.metrics.evaluate(prepared, truth, prediction)
        assert abs(scores["wrmsse"] - score) < 1e-12
        _, keys, aggregation = data.metrics.levels[8]
        label, active, multipliers = prepared[8]
        assert label == "Store × department" and active.shape == aggregation.shape
        assert (active != aggregation).nnz == 0
        departments, visibility = department_data(data, origin, active, keys, prediction, truth, multipliers)
        assert abs(sum(row["weighted_rmsse"] for row in departments) - scores["by_level"][label]) < 1e-12
        probed = department_probe(data, origin, hierarchy, prediction, truth, prepared)
        a = weekly(aggregates(prediction, data.stores))
        y = weekly(aggregates(truth, data.stores))
        directional = previous_bias(data, origin, runs, signature, a, y) if origin in cache.DEVELOPMENT else None
        record = {"origin": origin, "dates": data.dates(origin), "wrmsse": scores["wrmsse"],
                  "store_week_wape": float(abs(a-y).sum()/y.sum()),
                  "store_week_net_bias_actual_minus_forecast": float((y-a).sum()/y.sum()),
                  "network_weeks_underforecast": int((y.sum(axis=1) > a.sum(axis=1)).sum()),
                  "recent_store_bias_predictability": directional,
                  "store_department_scores": departments, "data_signal_checks": visibility,
                  "fixed_store_day_25_percent_recent_department_share_probe": {
                      "scores": probed, "gain": scores["wrmsse"] - probed["wrmsse"]}}
        windows.append(record)
        print(origin, record["store_week_wape"], directional, visibility,
              record["fixed_store_day_25_percent_recent_department_share_probe"]["gain"], flush=True)
    departments = sorted({r["department"] for row in windows for r in row["store_department_scores"]})
    summary = {}
    for dept in departments:
        score = [next(r for r in row["store_department_scores"] if r["department"] == dept) for row in windows]
        summary[dept] = {"mean_weighted_rmsse_contribution": mean(r["weighted_rmsse"] for r in score),
                         "mean_weight_share": mean(r["score_weight_share"] for r in score)}
    base.write_json(outputs / "M5-incumbent-signal-audit.json", {
        "scope": "Only already scored historical windows. Weekly error direction is a diagnostic. Price and SNAP "
                 "associations are descriptive and centered within store-department and window. The 25% store-department "
                 "probe is an exploratory no-fit contrast using the last 28 days of actual sales indexed by weekday. "
                 "No new holdout scores or candidate selection.",
        "dataset_sha256": environment["dataset_sha256"], "code_sha256": base.digest(Path(__file__)),
        "receipt_sha256": base.digest(receipt), "windows": windows, "department_summary": summary})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--outputs", type=Path, required=True)
    args = parser.parse_args()
    audit(args.archive, args.workspace, args.outputs)


if __name__ == "__main__":
    main()
