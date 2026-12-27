"""Test whether independent department volumes improve within-store allocation."""

import argparse
from pathlib import Path
from statistics import mean

import lightgbm as lgb
import numpy as np

import run_experiment as base
import run_history_extension as history
import run_independent_store_volume as upper
import run_store_closure_guard as closure
import run_store_day_mix as mix
import run_target_relative_lags as reference
from run_bottleneck_audit import StoreDecomposition
from run_store_day_profiles import aggregates
from run_store_weekday_change import fitting_view
from run_tweedie_trial import save_predictions


ROOT = Path(__file__).resolve().parent
WEIGHTS = {"share_25": 0.25, "share_50": 0.50}
PRIMARY = (1213, 1577)
STRESS = (1605, 1675, 1423, 1815)
CONFIRMATION = 1759
RULES = {"weights": WEIGHTS, "primary": list(PRIMARY), "stress": list(STRESS),
         "confirmation": CONFIRMATION, "confirmation_dates": ["2015-11-23", "2015-12-20"],
         "minimum_primary_mean_gain": 0.005, "maximum_stress_loss": 0.010,
         "minimum_confirmation_gain": 0.005}


def stamp(archive, outputs):
    manifest_path = outputs / "M5-store-closure-guard-submission-manifest.json"
    manifest = base.read_json(manifest_path)
    result_path = outputs / "M5-store-closure-guard-results.json"
    assert base.read_json(result_path)["blend_promote"] and base.digest(result_path) == manifest["results_sha256"]
    assert base.digest(outputs / manifest["file_name"]) == manifest["submission_sha256"]
    upstream = closure.volume_trial.signature(archive, outputs)
    return {"upstream": upstream, "local_baseline_manifest_sha256": base.digest(manifest_path),
            "code_sha256": base.digest(Path(__file__))}


def fit_department_volumes(data, origin, hierarchy):
    # Reuse the frozen upper model's inputs and budget, retaining all 70 outputs.
    assert len(data.history) == origin
    q, horizon = upper.Q, base.HORIZON
    store = hierarchy.department_store
    _, keys, _ = data.metrics.levels[8]
    np.testing.assert_array_equal(hierarchy.department_codes, keys.get_indexer(data.panel.set_index(["store_id", "dept_id"]).index))
    department = keys.get_level_values(1).factorize(sort=True)[0]
    states = np.array([data.category_codes[indexes[0], 4] for indexes in data.stores])[store]
    quantities = (hierarchy.by_store_department @ data.history.T).T
    anchors = range(origin - q["training_snapshots"] * horizon, origin, horizon)
    training = np.concatenate([
        upper.department_features(data, quantities, start, store, department, states) for start in anchors
    ]).reshape(-1, len(upper.FEATURES))
    labels = quantities[anchors.start:origin].ravel()
    assert training.shape[0] == labels.size == 70 * horizon * q["training_snapshots"]
    inputs = lgb.Dataset(training, label=labels, feature_name=upper.FEATURES, categorical_feature=list(range(6)))
    model = lgb.train(q["lightgbm"], inputs, num_boost_round=q["rounds"])
    future = upper.department_features(data, quantities, origin, store, department, states)
    point = model.predict(future.reshape(-1, len(upper.FEATURES)), num_threads=q["lightgbm"]["num_threads"])
    assert np.isfinite(point).all() and (point > 0).all()
    return point.reshape(horizon, 70)


def upper_store_totals(point, hierarchy, stores):
    return np.column_stack([point[:, hierarchy.department_store == store].sum(axis=1) for store in range(len(stores))])


def allocate(point, department_forecast, hierarchy, weight, closure_leads):
    totals, shares, _ = hierarchy.components(point)
    old_department = (hierarchy.by_store_department @ point.T).T
    supported = np.where(old_department > 0, department_forecast, 0.0)
    parent = np.column_stack([supported[:, hierarchy.department_store == store].sum(axis=1)
                              for store in range(totals.shape[1])])[:, hierarchy.department_store]
    independent = np.divide(supported, parent, out=shares.copy(), where=parent > 0)
    new_shares = (1 - weight) * shares + weight * independent
    scale = np.divide(new_shares, shares, out=np.ones_like(shares), where=old_department > 0)
    changed = point * scale[:, hierarchy.department_codes]
    changed[closure_leads] = point[closure_leads]
    assert np.isfinite(changed).all() and (changed >= 0).all()
    np.testing.assert_allclose((hierarchy.by_store @ changed.T).T, totals, rtol=1e-12, atol=1e-9)
    return changed


def baseline_for_window(data, origin, department, hierarchy, signed, outputs):
    if origin in closure.HOLDOUTS:
        source = ROOT / "store-closure-guard"
        row = base.read_json(source / f"d_{origin}.json")
        lock_path = source / f"d_{origin}_lock.json"
        lock = base.read_json(lock_path)
        assert row["lock_sha256"] == base.digest(lock_path)
        assert lock["selection_sha256"] == base.digest(outputs / "M5-store-closure-guard-development.json")
        path = source / f"d_{origin}_predictions.npz"
        assert base.digest(path) == lock["predictions_sha256"]
        with np.load(path) as cache:
            return cache["blend_guard"], row["scores"]["blend_guard"]["wrmsse"]
    old, _, _ = reference.archived_baseline(origin, signed["upstream"]["incumbent"])
    totals = upper_store_totals(department, hierarchy, data.stores)
    baseline = upper.blend(old, totals, data.stores)
    return closure.apply_guard(baseline, data.stores, closure.closure_targets(data, origin)), None


def score(archive, data, origin, forecasts):
    row = history.assess(archive, data, origin, forecasts)
    levels = row["scores"]["A"]["by_level"]
    for arm in forecasts.keys() - {"A"}:
        for level in ("Total", "State", "Store"):
            assert abs(row["scores"][arm]["by_level"][level] - levels[level]) < 1e-11
    return row


def develop(archive, outputs, signed):
    path = outputs / "M5-department-volume-shares-results.json"
    if path.exists():
        raise ValueError("Development has already been scored")
    data = base.Data(archive)
    hierarchy = StoreDecomposition(data.panel)
    rows = []
    for origin in (*PRIMARY, *STRESS):
        visible = fitting_view(data, origin)
        department = fit_department_volumes(visible, origin, hierarchy)
        frozen_totals, _ = upper.fit_upper(visible, origin)
        np.testing.assert_array_equal(upper_store_totals(department, hierarchy, data.stores), frozen_totals)
        point, expected = baseline_for_window(visible, origin, department, hierarchy, signed, outputs)
        leads = list(closure.closure_targets(visible, origin))
        forecasts = {"A": point, **{arm: allocate(point, department, hierarchy, weight, leads)
                                  for arm, weight in WEIGHTS.items()}}
        row = score(archive, data, origin, forecasts)
        assert expected is None or abs(row["scores"]["A"]["wrmsse"] - expected) < 1e-12
        rows.append({**row, "closure_leads": leads})
    summary = {}
    for arm in WEIGHTS:
        main = [row["gain"][arm] for row in rows if row["origin"] in PRIMARY]
        stress = [row["gain"][arm] for row in rows if row["origin"] in STRESS]
        passed = min(main) > 0 and mean(main) >= RULES["minimum_primary_mean_gain"] and min(stress) >= -RULES["maximum_stress_loss"]
        summary[arm] = {"primary_mean_gain": mean(main), "stress_gains": stress, "passed": passed}
    winner = max((arm for arm in WEIGHTS if summary[arm]["passed"]),
                 key=lambda arm: summary[arm]["primary_mean_gain"], default=None)
    base.write_json(path, {"rules": RULES, "stamps": signed, "windows": rows, "summary": summary, "selected": winner})
    print(f"Selected {winner}; {summary}", flush=True)


def confirm(archive, outputs, signed):
    selection = outputs / "M5-department-volume-shares-results.json"
    frozen = base.read_json(selection)
    arm = frozen["selected"]
    assert frozen["stamps"] == signed and arm in WEIGHTS
    destination = outputs / "M5-department-volume-shares-confirmation.json"
    if destination.exists():
        raise ValueError("Confirmation has already been scored")
    run = ROOT / "department-volume-shares"
    run.mkdir(exist_ok=True)
    data = base.Data(archive)
    origin = CONFIRMATION
    assert list(data.dates(origin)) == RULES["confirmation_dates"]
    visible = fitting_view(data, origin)
    hierarchy = StoreDecomposition(data.panel)
    department = fit_department_volumes(visible, origin, hierarchy)
    totals = upper_store_totals(department, hierarchy, data.stores)
    checkpoints, timing = history.fit_span(visible, origin, 13)
    points = mix.daily_mix(checkpoints, data.stores)
    targets = closure.closure_targets(visible, origin)
    baseline = closure.apply_guard(upper.blend(points, totals, data.stores), data.stores, targets)
    forecasts = {"A": baseline, arm: allocate(baseline, department, hierarchy, WEIGHTS[arm], list(targets))}
    lock = run / "confirmation_lock.json"
    base.write_json(lock, {"selection_sha256": base.digest(selection),
                          "predictions_sha256": save_predictions(run / "confirmation_predictions.npz", forecasts)})
    row = score(archive, data, origin, forecasts)
    promote = row["gain"][arm] >= RULES["minimum_confirmation_gain"]
    base.write_json(destination, {**row, "arm": arm, "promote": promote, "baseline_timing": timing,
                                 "lock_sha256": base.digest(lock)})
    print(f"Promote {promote}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("develop", "confirm"))
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    args = parser.parse_args()
    signed = stamp(args.archive, args.outputs)
    if args.phase == "develop":
        develop(args.archive, args.outputs, signed)
    else:
        confirm(args.archive, args.outputs, signed)


if __name__ == "__main__":
    main()
