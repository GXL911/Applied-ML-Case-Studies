"""Predict the national sales share of each day, then preserve store-week totals."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd

import run_department_volume_shares as model
import run_experiment as base
import run_independent_store_volume as upper
import run_snap_phase_timing as timing
import run_store_closure_guard as closure
import run_store_day_profiles as daily
from run_bottleneck_audit import StoreDecomposition
from run_network_day import align_network, older_origins
from run_store_weekday_change import fitting_view
from run_tweedie_trial import save_predictions


ROOT = Path(__file__).resolve().parent
H = base.HORIZON
WEEK = daily.WEEK
WEIGHTS = {"share_25": 0.25, "share_50": 0.50}
RULES = {"weights": WEIGHTS, "primary_windows": list(timing.PRIMARY), "stress_windows": list(timing.STRESS),
         "confirmation_origin": timing.CONFIRMATION, "confirmation_dates": timing.RULES["confirmation_dates"],
         "minimum_primary_mean_gain": 0.005, "maximum_stress_loss": 0.010, "minimum_confirmation_gain": 0.005,
         "minimum_training_daily_fraction_of_median": 0.05,
         "ridge_alpha": daily.QUESTION["ridge_alpha"]}


def signature(archive, outputs):
    return {"incumbent": timing.signature(archive, outputs), "code_sha256": base.digest(Path(__file__)),
            "calendar_features_sha256": base.digest(Path(daily.__file__))}


def fit_shares(data, origin):
    assert len(data.history) == origin
    quantities = data.history.sum(axis=1, dtype=np.float64)[:, None]
    calendar = data.calendar.assign(snap_NETWORK=data.snap_by_day @ [1, 2, 4])
    weekdays = calendar["wday"].to_numpy(dtype=np.int64)
    names = np.array(["NETWORK"])
    anchors = older_origins(origin)
    assert anchors and anchors[-1] + H == origin
    frames, observations = [], []
    for anchor in anchors:
        assert anchor + H <= origin
        rows, _ = daily.calendar_rows(quantities, calendar, weekdays, names, ["NETWORK"], anchor)
        frames.append(rows)
        observations.append(quantities[anchor:anchor + H, 0])
    forecast_rows, _ = daily.calendar_rows(quantities, calendar, weekdays, names, ["NETWORK"], origin)
    actual = np.concatenate(observations).reshape(-1, WEEK)
    # Structural near-closure days are handled by the existing guard rather than the ordinary profile.
    normal = actual.min(axis=1) >= RULES["minimum_training_daily_fraction_of_median"] * np.median(actual, axis=1)
    assert (actual.sum(axis=1) > 0).all() and normal.any()
    train = pd.get_dummies(pd.concat(frames, ignore_index=True), dtype=np.float64)
    future = pd.get_dummies(forecast_rows, dtype=np.float64).reindex(columns=train.columns, fill_value=0)
    fit = train.to_numpy().reshape(-1, WEEK, len(train.columns))[normal]
    next_ = future.to_numpy().reshape(-1, WEEK, len(train.columns))
    x = (fit - fit.mean(axis=1, keepdims=True)).reshape(-1, len(train.columns))
    z = (next_ - next_.mean(axis=1, keepdims=True)).reshape(-1, len(train.columns))
    y = (actual[normal] / actual[normal].mean(axis=1, keepdims=True) - 1).ravel()
    penalty = np.eye(x.shape[1]) * RULES["ridge_alpha"] * len(fit) / 24
    parameters = np.linalg.solve(x.T @ x + penalty, x.T @ y)
    relative = np.maximum(1 + (z @ parameters).reshape(-1, WEEK), 0)
    np.testing.assert_allclose(relative.sum(axis=1), np.maximum(relative.sum(axis=1), WEEK), atol=1e-12)
    shares = relative / relative.sum(axis=1, keepdims=True)
    assert np.isfinite(shares).all()
    return shares, {"training_weeks": int(normal.sum()), "excluded_near_closure_weeks": int((~normal).sum()),
                    "features": x.shape[1]}


def align_open_week(block, columns, shape):
    aligned = block.copy()
    target = shape * (columns.sum() / shape.sum())
    for _ in range(128):
        aligned *= (target / aligned.sum(axis=1))[:, None]
        aligned *= columns / aligned.sum(axis=0)
        if np.allclose(aligned.sum(axis=1), target, rtol=1e-12, atol=1e-9):
            break
    np.testing.assert_allclose(aligned.sum(axis=1), target, rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(aligned.sum(axis=0), columns, rtol=1e-12, atol=1e-9)
    return aligned


def apply_shares(point, shares, stores, weight, closure_leads):
    store = daily.aggregates(point, stores)
    blocks = store.reshape(-1, WEEK, len(stores))
    active = np.ones(H, dtype=bool)
    active[closure_leads] = False
    active = active.reshape(-1, WEEK)
    votes = np.where(active, shares, 0)
    current = np.where(active, blocks.sum(axis=2), 0)
    totals = current.sum(axis=1, keepdims=True)
    current = np.divide(current, totals, out=np.zeros_like(current), where=totals > 0)
    model_mass = votes.sum(axis=1, keepdims=True)
    votes = np.divide(votes, model_mass, out=current.copy(), where=model_mass > 0)
    desired = (1 - weight) * current + weight * votes
    if not closure_leads:
        adjusted_store, _ = align_network(store, desired.ravel())
    else:
        adjusted_store = blocks.copy()
        for i, eligible in enumerate(active):
            if eligible.any():
                open_block = blocks[i, eligible]
                assert (open_block > 0).all()
                adjusted_store[i, eligible] = align_open_week(open_block, open_block.sum(axis=0), desired[i, eligible])
        adjusted_store = adjusted_store.reshape(store.shape)
    point_changed, checks = daily.allocate_days(point, adjusted_store, stores)
    point_changed[closure_leads] = point[closure_leads]
    actual = daily.aggregates(point_changed, stores)
    np.testing.assert_allclose(actual, adjusted_store, rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(actual.reshape(-1, WEEK, len(stores)).sum(axis=1), blocks.sum(axis=1),
                               rtol=1e-12, atol=1e-9)
    return point_changed, checks


def develop(archive, outputs, signed):
    path = outputs / "M5-network-weekly-shares-results.json"
    if path.exists():
        raise ValueError("Development has already been scored")
    source = base.read_json(outputs / "M5-department-volume-shares-results.json")
    assert source["stamps"] == signed["incumbent"]["incumbent"] and source["selected"] == "share_50"
    data = base.Data(archive)
    hierarchy = StoreDecomposition(data.panel)
    rows = []
    for origin in (*timing.PRIMARY, *timing.STRESS):
        visible = fitting_view(data, origin)
        old_department = model.fit_department_volumes(visible, origin, hierarchy)
        base_volume, _ = model.baseline_for_window(visible, origin, old_department, hierarchy, source["stamps"], outputs)
        leads = list(closure.closure_targets(visible, origin))
        current = model.allocate(base_volume, old_department, hierarchy, model.WEIGHTS["share_50"], leads)
        shares, fit = fit_shares(visible, origin)
        forecasts, checks = {"A": current}, {}
        for arm, weight in WEIGHTS.items():
            forecasts[arm], checks[arm] = apply_shares(current, shares, data.stores, weight, leads)
        row = model.history.assess(archive, data, origin, forecasts)
        expected = next(x["scores"]["share_50"]["wrmsse"] for x in source["windows"] if x["origin"] == origin)
        assert abs(row["scores"]["A"]["wrmsse"] - expected) < 1e-12
        rows.append({**row, "fit": fit, "closure_leads": leads, "checks": checks})
    summary = {}
    for arm in WEIGHTS:
        primary = [row["gain"][arm] for row in rows if row["origin"] in timing.PRIMARY]
        stress = [row["gain"][arm] for row in rows if row["origin"] in timing.STRESS]
        passed = min(primary) > 0 and mean(primary) >= RULES["minimum_primary_mean_gain"] and min(stress) >= -RULES["maximum_stress_loss"]
        summary[arm] = {"primary_gains": primary, "primary_mean_gain": mean(primary), "stress_gains": stress, "passed": passed}
    selected = max((arm for arm in WEIGHTS if summary[arm]["passed"]),
                   key=lambda arm: summary[arm]["primary_mean_gain"], default=None)
    base.write_json(path, {"rules": RULES, "stamps": signed, "windows": rows, "summary": summary, "selected": selected})
    print(f"Selected {selected}; {summary}", flush=True)


def confirm(archive, outputs, signed):
    decision = outputs / "M5-network-weekly-shares-results.json"
    selection = base.read_json(decision)
    arm = selection["selected"]
    assert selection["stamps"] == signed and arm in WEIGHTS
    result = outputs / "M5-network-weekly-shares-confirmation.json"
    if result.exists():
        raise ValueError("Confirmation has already been scored")
    data = base.Data(archive)
    origin = RULES["confirmation_origin"]
    assert list(data.dates(origin)) == RULES["confirmation_dates"]
    visible = fitting_view(data, origin)
    hierarchy = StoreDecomposition(data.panel)
    old_department = model.fit_department_volumes(visible, origin, hierarchy)
    old_totals = model.upper_store_totals(old_department, hierarchy, data.stores)
    checkpoints, baseline_timing = model.history.fit_span(visible, origin, 13)
    bottom = model.mix.daily_mix(checkpoints, data.stores)
    targets = closure.closure_targets(visible, origin)
    volume = closure.apply_guard(upper.blend(bottom, old_totals, data.stores), data.stores, targets)
    incumbent = model.allocate(volume, old_department, hierarchy, model.WEIGHTS["share_50"], list(targets))
    shares, fit = fit_shares(visible, origin)
    adjusted, checks = apply_shares(incumbent, shares, data.stores, WEIGHTS[arm], list(targets))
    forecasts = {"A": incumbent, arm: adjusted}
    run = ROOT / "network-weekly-shares"
    run.mkdir(exist_ok=True)
    lock = run / "confirmation_lock.json"
    checksum = save_predictions(run / "confirmation_predictions.npz", forecasts)
    base.write_json(lock, {"decision_sha256": base.digest(decision), "predictions_sha256": checksum})
    row = model.history.assess(archive, data, origin, forecasts)
    promote = row["gain"][arm] >= RULES["minimum_confirmation_gain"]
    base.write_json(result, {**row, "arm": arm, "promote": promote, "fit": fit, "checks": checks,
                             "baseline_timing": baseline_timing, "lock_sha256": base.digest(lock)})
    print(f"Promote {promote}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("develop", "confirm"))
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    args = parser.parse_args()
    signed = signature(args.archive, args.outputs)
    if args.phase == "develop":
        develop(args.archive, args.outputs, signed)
    else:
        confirm(args.archive, args.outputs, signed)


if __name__ == "__main__":
    main()
