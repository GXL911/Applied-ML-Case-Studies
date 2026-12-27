"""Compare known SNAP cycle position with the ordinary day of the month."""

import argparse
from pathlib import Path
from statistics import mean

import lightgbm as lgb
import numpy as np

import run_department_volume_shares as model
import run_experiment as base
import run_independent_store_volume as upper
import run_store_closure_guard as closure
from run_bottleneck_audit import StoreDecomposition
from run_store_day_profiles import aggregates
from run_store_weekday_change import fitting_view
from run_tweedie_trial import save_predictions


ROOT = Path(__file__).resolve().parent
H = base.HORIZON
ARMS = ("snap_period_position", "day_of_month")
PRIMARY = (1213, 1577)
STRESS = (1605, 1675, 1423, 1815)
CONFIRMATION = 1145
RULES = {"arms": list(ARMS), "primary_windows": list(PRIMARY), "stress_windows": list(STRESS),
         "confirmation_origin": CONFIRMATION, "confirmation_dates": ["2014-03-19", "2014-04-15"],
         "minimum_primary_mean_gain": 0.005, "maximum_stress_loss": 0.010,
         "minimum_confirmation_gain": 0.005, "store_volume_weight": upper.Q["blend_share"]}


def signature(archive, outputs):
    receipt_path = outputs / "M5-department-volume-shares-kaggle-result.json"
    receipt = base.read_json(receipt_path)
    csv = outputs / receipt["submission"]["fileName"]
    assert receipt["submission"]["ref"] == "59168030" and base.digest(csv) == receipt["submission_sha256"]
    assert receipt["submission"]["status"] == "SubmissionStatus.COMPLETE"
    return {"incumbent": model.stamp(archive, outputs), "receipt_sha256": base.digest(receipt_path),
            "code_sha256": base.digest(Path(__file__))}


def calendar_covariates(data):
    dates = data.calendar["date"].str.split("-", expand=True)
    month_key = dates[0].astype(int) * 100 + dates[1].astype(int)
    day_of_month = dates[2].to_numpy(dtype=np.int8)
    phase = np.zeros_like(data.snap_by_day, dtype=np.int8)
    for month in month_key.unique():
        days = np.flatnonzero(month_key.to_numpy() == month)
        for state in range(phase.shape[1]):
            active = np.flatnonzero(data.snap_by_day[days, state])
            if not len(active):
                continue
            # Within the monthly period keep a running count of eligible dates, including gaps.
            first, last = active[0], active[-1]
            phase[days[first:last + 1], state] = np.cumsum(data.snap_by_day[days[first:last + 1], state])
            if last + 1 < len(days):
                phase[days[last + 1], state] = -1
    assert len(day_of_month) == len(phase) and phase.min() == -1 and phase.max() == 10
    return {"snap_period_position": phase,
            "day_of_month": np.broadcast_to(day_of_month[:, None], phase.shape)}


def fit_with_calendar(data, origin, hierarchy, calendar, arm):
    assert len(data.history) == origin
    q = upper.Q
    store = hierarchy.department_store
    _, keys, _ = data.metrics.levels[8]
    department = keys.get_level_values(1).factorize(sort=True)[0]
    state = np.array([data.category_codes[indexes[0], 4] for indexes in data.stores])[store]
    volume = (hierarchy.by_store_department @ data.history.T).T
    anchors = range(origin - q["training_snapshots"] * H, origin, H)
    names = [*upper.FEATURES, arm]

    def features(anchor):
        previous = upper.department_features(data, volume, anchor, store, department, state)
        extra = calendar[anchor:anchor + H, state][:, :, None]
        return np.concatenate((previous, extra), axis=2)

    x = np.concatenate([features(anchor) for anchor in anchors]).reshape(-1, len(names))
    y = volume[anchors.start:origin].ravel()
    assert len(x) == len(y) == 25_480
    training = lgb.Dataset(x, label=y, feature_name=names, categorical_feature=list(range(6)))
    fitted = lgb.train(q["lightgbm"], training, num_boost_round=q["rounds"])
    point = fitted.predict(features(origin).reshape(-1, len(names)), num_threads=q["lightgbm"]["num_threads"])
    assert np.isfinite(point).all() and (point > 0).all()
    return point.reshape(H, 70), int(fitted.feature_importance()[-1])


def apply_timing(point, old_upper, new_upper, stores, closure_leads):
    baseline = aggregates(point, stores)
    tentative = baseline + RULES["store_volume_weight"] * (new_upper - old_upper)
    open_day = np.ones(H, dtype=bool)
    open_day[closure_leads] = False
    assert np.all(tentative[open_day] > 0)
    # Preserve the old prediction on near-closure days and normalize the remaining daily volumes.
    active = open_day[:, None]
    old_weeks = np.where(active, baseline, 0).reshape(4, 7, -1).sum(axis=1)
    new_weeks = np.where(active, tentative, 0).reshape(4, 7, -1).sum(axis=1)
    factor = np.divide(old_weeks, new_weeks, out=np.ones_like(old_weeks), where=new_weeks > 0)
    new_daily = np.where(active, tentative * np.repeat(factor, 7, axis=0), baseline)
    ratio = np.divide(new_daily, baseline, out=np.ones_like(baseline), where=baseline > 0)
    changed = point.copy()
    for store, indexes in enumerate(stores):
        changed[:, indexes] *= ratio[:, store, None]
    assert np.isfinite(changed).all() and (changed >= 0).all()
    np.testing.assert_array_equal(changed[closure_leads], point[closure_leads])
    np.testing.assert_allclose(aggregates(changed, stores).reshape(4, 7, -1).sum(axis=1),
                               baseline.reshape(4, 7, -1).sum(axis=1), rtol=1e-12, atol=1e-9)
    return changed


def candidate(visible, origin, hierarchy, incumbent, old_department, covariate, arm, closure_leads):
    new_department, splits = fit_with_calendar(visible, origin, hierarchy, covariate, arm)
    old_totals = model.upper_store_totals(old_department, hierarchy, visible.stores)
    new_totals = model.upper_store_totals(new_department, hierarchy, visible.stores)
    point = apply_timing(incumbent, old_totals, new_totals, visible.stores, closure_leads)
    return point, splits


def develop(archive, outputs, signed):
    path = outputs / "M5-snap-phase-timing-results.json"
    if path.exists():
        raise ValueError("Development has already been scored")
    source = base.read_json(outputs / "M5-department-volume-shares-results.json")
    assert source["stamps"] == signed["incumbent"] and source["selected"] == "share_50"
    weights = model.WEIGHTS[source["selected"]]
    data = base.Data(archive)
    covariates = calendar_covariates(data)
    hierarchy = StoreDecomposition(data.panel)
    rows = []
    for origin in (*PRIMARY, *STRESS):
        visible = fitting_view(data, origin)
        old_department = model.fit_department_volumes(visible, origin, hierarchy)
        base_volume, _ = model.baseline_for_window(visible, origin, old_department, hierarchy, signed["incumbent"], outputs)
        leads = list(closure.closure_targets(visible, origin))
        a = model.allocate(base_volume, old_department, hierarchy, weights, leads)
        forecasts, split_counts = {"A": a}, {}
        for arm in ARMS:
            forecasts[arm], split_counts[arm] = candidate(visible, origin, hierarchy, a, old_department,
                                                         covariates[arm], arm, leads)
        row = model.history.assess(archive, data, origin, forecasts)
        expected = next(x["scores"]["share_50"]["wrmsse"] for x in source["windows"] if x["origin"] == origin)
        assert abs(row["scores"]["A"]["wrmsse"] - expected) < 1e-12
        rows.append({**row, "new_feature_splits": split_counts, "closure_leads": leads})
    summary = {}
    for arm in ARMS:
        primary = [row["gain"][arm] for row in rows if row["origin"] in PRIMARY]
        stress = [row["gain"][arm] for row in rows if row["origin"] in STRESS]
        passed = min(primary) > 0 and mean(primary) >= RULES["minimum_primary_mean_gain"] and min(stress) >= -RULES["maximum_stress_loss"]
        summary[arm] = {"primary_gains": primary, "primary_mean_gain": mean(primary), "stress_gains": stress, "passed": passed}
    winner = max((arm for arm in ARMS if summary[arm]["passed"]),
                 key=lambda arm: summary[arm]["primary_mean_gain"], default=None)
    base.write_json(path, {"rules": RULES, "stamps": signed, "windows": rows, "summary": summary, "selected": winner})
    print(f"Selected {winner}; {summary}", flush=True)


def confirm(archive, outputs, signed):
    decision = outputs / "M5-snap-phase-timing-results.json"
    selection = base.read_json(decision)
    arm = selection["selected"]
    assert selection["stamps"] == signed and arm in ARMS
    result = outputs / "M5-snap-phase-timing-confirmation.json"
    if result.exists():
        raise ValueError("Confirmation has already been scored")
    data = base.Data(archive)
    origin = CONFIRMATION
    assert list(data.dates(origin)) == RULES["confirmation_dates"]
    visible = fitting_view(data, origin)
    hierarchy = StoreDecomposition(data.panel)
    old_department = model.fit_department_volumes(visible, origin, hierarchy)
    old_totals = model.upper_store_totals(old_department, hierarchy, data.stores)
    checkpoints, timing = model.history.fit_span(visible, origin, 13)
    bottom = model.mix.daily_mix(checkpoints, data.stores)
    targets = closure.closure_targets(visible, origin)
    volume = closure.apply_guard(upper.blend(bottom, old_totals, data.stores), data.stores, targets)
    incumbent = model.allocate(volume, old_department, hierarchy, model.WEIGHTS["share_50"], list(targets))
    new, splits = candidate(visible, origin, hierarchy, incumbent, old_department,
                            calendar_covariates(visible)[arm], arm, list(targets))
    forecasts = {"A": incumbent, arm: new}
    run = ROOT / "snap-phase-timing"
    run.mkdir(exist_ok=True)
    lock = run / "confirmation_lock.json"
    checksum = save_predictions(run / "confirmation_predictions.npz", forecasts)
    base.write_json(lock, {"decision_sha256": base.digest(decision), "predictions_sha256": checksum})
    row = model.history.assess(archive, data, origin, forecasts)
    promote = row["gain"][arm] >= RULES["minimum_confirmation_gain"]
    base.write_json(result, {**row, "arm": arm, "promote": promote, "new_feature_splits": splits,
                             "baseline_timing": timing, "lock_sha256": base.digest(lock)})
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
