"""Predict aggregate department volumes and test a fixed store-day blend."""

import argparse
from pathlib import Path
from statistics import mean
from time import perf_counter

import lightgbm as lgb
import numpy as np

import run_experiment as base
import run_history_extension as extension
import run_store_day_mix as mix
import run_store_weekday_change as historical
from run_bottleneck_audit import StoreDecomposition
from run_store_day_profiles import aggregates
from run_tweedie_trial import save_predictions


ROOT = Path(__file__).resolve().parent
PROTOCOL_FILE = ROOT / "independent_store_volume_question.json"
Q = base.read_json(PROTOCOL_FILE)
H = base.HORIZON
DEV = [*Q["primary_origins"], Q["stress_origin"]]
FEATURES = ["store", "department", "weekday", "month", "event_1", "event_2", "snap", "lead",
            "last_day", "mean_7", "mean_28", "mean_84", "same_weekday_mean_4", "target_lag_28", "target_lag_364"]


def stamp(archive, workspace, outputs):
    earlier = workspace / "history-extension/confirmation.json"
    assert not base.read_json(earlier)["promote"]
    return {"baseline": extension.stamp(archive, workspace, outputs), "prior_confirmation_sha256": base.digest(earlier),
        "code_sha256": base.digest(Path(__file__)), "question_sha256": base.digest(PROTOCOL_FILE),
        "aggregation_sha256": base.digest(ROOT / "run_bottleneck_audit.py")}


def department_features(data, quantities, anchor, store, department, state):
    assert 364 <= anchor <= len(quantities)
    days = np.arange(anchor, anchor+H)
    recent_weekdays = quantities[anchor-28:anchor].reshape(4, 7, -1).mean(axis=0)
    x = np.empty((H, len(store), len(FEATURES)), dtype=np.float32)
    x[:, :, 0] = store
    x[:, :, 1] = department
    x[:, :, 2:6] = data.day_categories[days, None, :]
    x[:, :, 6] = data.snap_by_day[days[:, None], state]
    x[:, :, 7] = np.arange(1, H+1)[:, None]
    x[:, :, 8] = quantities[anchor-1]
    for column, width in enumerate((7, 28, 84), start=9):
        x[:, :, column] = quantities[anchor-width:anchor].mean(axis=0)
    x[:, :, 12] = recent_weekdays[np.arange(H) % 7]
    x[:, :, 13] = quantities[days-28]
    x[:, :, 14] = quantities[days-364]
    return x


def fit_upper(data, origin):
    start = perf_counter()
    assert len(data.history) == origin
    hierarchy = StoreDecomposition(data.panel)
    store = hierarchy.department_store
    _, keys, _ = data.metrics.levels[8]
    department = keys.get_level_values(1).factorize(sort=True)[0]
    state_by_store = np.asarray([data.category_codes[indexes[0], 4] for indexes in data.stores])
    state = state_by_store[store]
    quantities = (hierarchy.by_store_department @ data.history.T).T
    assert quantities.shape == (origin, 70)
    anchors = range(origin-Q["training_snapshots"]*H, origin, H)
    x, y = [], []
    for anchor in anchors:
        assert anchor + H <= origin
        x.append(department_features(data, quantities, anchor, store, department, state))
        y.append(quantities[anchor:anchor+H])
    training = np.concatenate(x).reshape(-1, len(FEATURES))
    label = np.concatenate(y).ravel()
    assert training.shape[0] == label.size == 70*H*Q["training_snapshots"]
    dataset = lgb.Dataset(training, label=label, feature_name=FEATURES, categorical_feature=list(range(6)))
    model = lgb.train(Q["lightgbm"], dataset, num_boost_round=Q["rounds"])
    future = department_features(data, quantities, origin, store, department, state).reshape(-1, len(FEATURES))
    prediction = model.predict(future, num_threads=Q["lightgbm"]["num_threads"]).reshape(H, 70)
    assert np.isfinite(prediction).all() and (prediction > 0).all()
    totals = np.column_stack([prediction[:, store == index].sum(axis=1) for index in range(len(data.stores))])
    return totals, {"rows": label.size, "trees": model.num_trees(), "seconds": perf_counter()-start}


def blend(baseline, new_totals, stores):
    old_totals = aggregates(baseline, stores)
    fraction = Q["blend_share"]
    target = (1-fraction)*old_totals + fraction*new_totals
    prediction = baseline.copy()
    for store, indexes in enumerate(stores):
        prediction[:, indexes] *= (target[:, store]/old_totals[:, store])[:, None]
    np.testing.assert_allclose(aggregates(prediction, stores), target, rtol=1e-12, atol=1e-9)
    return prediction


def score(archive, data, origin, forecasts):
    scores, excluded, _ = historical.score(archive, data, origin, forecasts)
    gain = scores["A"]["wrmsse"]-scores["B"]["wrmsse"]
    print(f"d{origin} {scores['A']['wrmsse']:.8f} -> {scores['B']['wrmsse']:.8f}; gain {gain:+.8f}", flush=True)
    return {"origin": origin, "dates": data.dates(origin), "scores": scores, "gain": gain,
            "excluded_undefined_scale": excluded}


def develop(archive, workspace, outputs, run, signed):
    selection = run / "decision.json"
    if selection.exists():
        raise ValueError("Development already scored")
    data = base.Data(archive)
    prior = base.read_json(workspace / "history-extension/decision.json")
    references = {row["origin"]: row["scores"]["A"]["wrmsse"] for row in prior["windows"]}
    rows = []
    for origin in DEV:
        old, _ = extension.old_checkpoints(workspace, origin, signed["baseline"])
        a = mix.daily_mix(old, data.stores)
        totals, timing = fit_upper(historical.fitting_view(data, origin), origin)
        predictions = {"A": a, "B": blend(a, totals, data.stores)}
        row = score(archive, data, origin, predictions)
        assert abs(row["scores"]["A"]["wrmsse"]-references[origin]) < 1e-12
        prediction_hash = save_predictions(run / f"d_{origin}_predictions.npz", predictions)
        row.update(timing=timing, prediction_sha256=prediction_hash)
        rows.append(row)
    main = [row["gain"] for row in rows if row["origin"] in Q["primary_origins"]]
    stress = next(row["gain"] for row in rows if row["origin"] == Q["stress_origin"])
    advance = min(main) > 0 and mean(main) >= Q["minimum_primary_mean_gain"] and stress >= -Q["maximum_stress_loss"]
    base.write_json(selection, {"stamps": signed, "question": Q, "windows": rows,
        "primary_mean_gain": mean(main), "stress_gain": stress, "advance": advance})
    print(f"Primary mean {mean(main):+.8f}; advance {advance}", flush=True)


def confirm(archive, run, signed):
    selection_file = run / "decision.json"
    selection = base.read_json(selection_file)
    assert selection["stamps"] == signed and selection["advance"]
    for row in selection["windows"]:
        assert row["prediction_sha256"] == base.digest(run / f"d_{row['origin']}_predictions.npz")
    origin = Q["confirmation_origin"]
    assert max(DEV) + H <= origin
    report = run / "confirmation.json"
    if report.exists():
        raise ValueError("Confirmation already scored")
    data = base.Data(archive)
    assert list(data.dates(origin)) == Q["confirmation_dates"]
    visible = historical.fitting_view(data, origin)
    old, baseline_timing = extension.fit_span(visible, origin, 6)
    a = mix.daily_mix(old, data.stores)
    volume, aggregate_timing = fit_upper(visible, origin)
    forecasts = {"A": a, "B": blend(a, volume, data.stores)}
    lock = run / "confirmation_lock.json"
    checksum = save_predictions(run / "confirmation_predictions.npz", forecasts)
    base.write_json(lock, {"stamps": signed, "selection_sha256": base.digest(selection_file),
        "predictions_sha256": checksum, "baseline_timing": baseline_timing, "aggregate_timing": aggregate_timing})
    row = score(archive, data, origin, forecasts)
    promote = row["gain"] >= Q["minimum_confirmation_gain"]
    base.write_json(report, {**row, "promote": promote, "lock_sha256": base.digest(lock)})
    print(f"Promote {promote}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("develop", "confirm"))
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "independent-store-volume")
    parser.add_argument("--outputs", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    signed = stamp(args.archive, args.workspace, args.outputs)
    if args.phase == "develop":
        develop(args.archive, args.workspace, args.outputs, args.out_dir, signed)
    else:
        confirm(args.archive, args.out_dir, signed)


if __name__ == "__main__":
    main()
