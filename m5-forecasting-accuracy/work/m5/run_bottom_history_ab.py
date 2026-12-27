"""Compare 364 and 728 days of bottom-model labels with the submitted upper mix fixed."""

import argparse
from pathlib import Path
from statistics import mean
from time import perf_counter
from zipfile import ZipFile

import lightgbm as lgb
import numpy as np
import pandas as pd

import run_department_volume_shares as model
import run_experiment as base
import run_history_extension as history
import run_independent_store_volume as upper
import run_store_closure_guard as closure
import run_store_day_mix as mix
from run_bottleneck_audit import StoreDecomposition
from run_store_weekday_change import fitting_view
from run_tweedie_trial import save_predictions


ROOT = Path(__file__).resolve().parent
H = base.HORIZON
PRIMARY = (1213, 1577)
STRESS = (1605, 1675)
HOLDOUTS = {1143: ["2014-03-17", "2014-04-13"], 1647: ["2015-08-03", "2015-08-30"]}
RULES = {"primary_origins": list(PRIMARY), "stress_origins": list(STRESS),
         "holdouts": {str(day): dates for day, dates in HOLDOUTS.items()}, "days_A": 364, "days_B": 728,
         "checkpoints": list(history.CHECKPOINTS), "minimum_primary_mean_gain": 0.005,
         "maximum_stress_loss": 0.010, "minimum_holdout_mean_gain": 0.005,
         "volume_weight": upper.Q["blend_share"], "department_weight": model.WEIGHTS["share_50"]}


def signature(archive, outputs):
    receipt_path = outputs / "M5-department-volume-shares-kaggle-result.json"
    receipt = base.read_json(receipt_path)
    assert receipt["submission"]["ref"] == "59168030" and receipt["submission"]["privateScore"] == "0.59519"
    assert base.digest(outputs / receipt["submission"]["fileName"]) == receipt["submission_sha256"]
    return {"incumbent": model.stamp(archive, outputs), "receipt_sha256": base.digest(receipt_path),
            "trial_code_sha256": base.digest(Path(__file__))}


def observed_origins(value):
    if isinstance(value, dict):
        origin = value.get("origin")
        if isinstance(origin, int) and any(key in value for key in ("scores", "wrmsse", "score", "baseline_score", "gain")):
            yield origin
        for child in value.values():
            yield from observed_origins(child)
    elif isinstance(value, list):
        for child in value:
            yield from observed_origins(child)


def freeze(archive, outputs, run, signed):
    lock = run / "protocol_lock.json"
    if lock.exists():
        assert base.read_json(lock)["stamps"] == signed and base.read_json(lock)["rules"] == RULES
        return
    files = list(outputs.glob("*.json")) + list(ROOT.glob("*/*.json"))
    scored = sorted({origin for path in files for origin in observed_origins(base.read_json(path))})
    assert all(abs(origin - used) >= H for origin in HOLDOUTS for used in scored)
    assert all(abs(origin - used) >= H for origin in HOLDOUTS for used in (*PRIMARY, *STRESS))
    with ZipFile(archive) as bundle, bundle.open("calendar.csv") as source:
        dates = pd.read_csv(source, usecols=["date"])["date"]
    for origin, expected in HOLDOUTS.items():
        assert [dates.iloc[origin], dates.iloc[origin + H - 1]] == expected
    base.write_json(lock, {"rules": RULES, "stamps": signed, "previously_scored_origins": scored})
    print(f"Locked historical holdouts {HOLDOUTS}", flush=True)


def fit_extended(data, origin):
    """Replay the 13-block recipe with 13 older blocks prepended to the label window."""
    assert data.history.shape == (origin, 30_490) and not data.history.flags.writeable
    starts = list(range(origin - RULES["days_B"], origin, H))
    assert starts[-13:] == history.anchors(origin, 13) and starts[0] >= 364
    started = perf_counter()
    columns = len(base.FEATURES)
    series = len(data.panel)
    train = np.empty((len(starts), H, series, columns), dtype=np.float32)
    for anchor, block in zip(starts, train, strict=True):
        data.features(anchor, block)
    labels = data.history[starts[0]:origin]
    future = np.empty((H, series, columns), dtype=np.float32)
    data.features(origin, future)
    assert labels.size == 22_196_720 and train.shape[-1] == 24
    nbytes = train.nbytes + labels.nbytes + future.nbytes
    prepared = perf_counter()
    dataset = lgb.Dataset(train.reshape(-1, columns), label=labels.ravel(), feature_name=base.FEATURES,
                          categorical_feature=base.CATEGORICAL)
    fitted = lgb.train(base.CONFIG["lightgbm"], dataset, num_boost_round=max(history.CHECKPOINTS))
    fit_end = perf_counter()
    assert fitted.num_trees() == max(history.CHECKPOINTS)
    del dataset, train
    points = {str(rounds): fitted.predict(future.reshape(-1, columns), num_iteration=rounds,
                                         num_threads=base.CONFIG["lightgbm"]["num_threads"]).reshape(H, series)
              for rounds in history.CHECKPOINTS}
    assert all(np.isfinite(point).all() and (point >= 0).all() for point in points.values())
    return points, {"rows": labels.size, "snapshots": starts, "input_array_bytes": nbytes,
                    "feature_seconds": prepared - started, "fit_seconds": fit_end - prepared,
                    "predict_seconds": perf_counter() - fit_end}


def apply_incumbent_upper(visible, origin, point, hierarchy, department, targets):
    totals = model.upper_store_totals(department, hierarchy, visible.stores)
    volume = closure.apply_guard(upper.blend(point, totals, visible.stores), visible.stores, targets)
    return model.allocate(volume, department, hierarchy, RULES["department_weight"], list(targets))


def evaluate(archive, outputs, run, signed, origin, confirm):
    lock = run / "protocol_lock.json"
    protocol = base.read_json(lock)
    assert protocol["stamps"] == signed and protocol["rules"] == RULES
    decision_path = outputs / "M5-bottom-history-ab-development.json"
    if confirm:
        decision = base.read_json(decision_path)
        assert decision["advance"] and decision["protocol_sha256"] == base.digest(lock)
    result_path = run / f"d_{origin}.json"
    if result_path.exists():
        print(f"d{origin} already completed", flush=True)
        return
    data = base.Data(archive)
    visible = fitting_view(data, origin)
    hierarchy = StoreDecomposition(data.panel)
    department = model.fit_department_volumes(visible, origin, hierarchy)
    targets = closure.closure_targets(visible, origin)
    if confirm:
        assert list(data.dates(origin)) == HOLDOUTS[origin]
        old, a_timing = history.fit_span(visible, origin, 13)
        a = apply_incumbent_upper(visible, origin, mix.daily_mix(old, visible.stores), hierarchy, department, targets)
    else:
        incumbent = base.read_json(outputs / "M5-department-volume-shares-results.json")
        assert incumbent["stamps"] == signed["incumbent"] and incumbent["selected"] == "share_50"
        volume, _ = model.baseline_for_window(visible, origin, department, hierarchy, signed["incumbent"], outputs)
        a = model.allocate(volume, department, hierarchy, RULES["department_weight"], list(targets))
        a_timing = {"rows": 11_098_360, "source": "frozen incumbent replay"}
    new, b_timing = fit_extended(visible, origin)
    b = apply_incumbent_upper(visible, origin, mix.daily_mix(new, visible.stores), hierarchy, department, targets)
    forecast_file = run / f"d_{origin}_predictions.npz"
    prediction_lock = run / f"d_{origin}_prediction_lock.json"
    predictions = {"A": a, "B": b}
    base.write_json(prediction_lock, {"predictions_sha256": save_predictions(forecast_file, predictions),
        "protocol_sha256": base.digest(lock), "decision_sha256": base.digest(decision_path) if confirm else None})
    row = history.assess(archive, data, origin, predictions)
    if not confirm:
        expected = next(item["scores"]["share_50"]["wrmsse"] for item in incumbent["windows"] if item["origin"] == origin)
        assert abs(row["scores"]["A"]["wrmsse"] - expected) < 1e-12
    levels = {level: value - row["scores"]["B"]["by_level"][level] for level, value in row["scores"]["A"]["by_level"].items()}
    base.write_json(result_path, {**row, "gain_by_level": levels, "timing": {"A": a_timing, "B": b_timing},
        "prediction_lock_sha256": base.digest(prediction_lock), "closure_leads": list(targets)})
    print(f"d{origin} State x department gain {levels['State × department']:+.6f}; fit {b_timing['fit_seconds']:.1f}s", flush=True)


def summary(outputs, run, signed, confirm):
    protocol = run / "protocol_lock.json"
    assert base.read_json(protocol)["stamps"] == signed
    decision_path = outputs / "M5-bottom-history-ab-development.json"
    if confirm:
        decision = base.read_json(decision_path)
        assert decision["advance"]
    rows = []
    for origin in HOLDOUTS if confirm else (*PRIMARY, *STRESS):
        row = base.read_json(run / f"d_{origin}.json")
        lock = run / f"d_{origin}_prediction_lock.json"
        sealed = base.read_json(lock)
        assert row["origin"] == origin and row["prediction_lock_sha256"] == base.digest(lock)
        assert sealed["predictions_sha256"] == base.digest(run / f"d_{origin}_predictions.npz")
        assert sealed["protocol_sha256"] == base.digest(protocol)
        assert sealed["decision_sha256"] == (base.digest(decision_path) if confirm else None)
        rows.append(row)
    gains = [row["gain"]["B"] for row in rows]
    common = {"rules": RULES, "stamps": signed, "protocol_sha256": base.digest(protocol), "windows": rows,
              "mean_gain": mean(gains), "worst_gain": min(gains),
              "mean_state_department_gain": mean(row["gain_by_level"]["State × department"] for row in rows)}
    if confirm:
        promote = min(gains) > 0 and mean(gains) >= RULES["minimum_holdout_mean_gain"]
        base.write_json(outputs / "M5-bottom-history-ab-confirmation.json",
                        {**common, "promote": promote, "decision_sha256": base.digest(decision_path)})
        print(f"Holdouts: {gains}; promote {promote}", flush=True)
    else:
        primary = gains[:len(PRIMARY)]
        stress = gains[len(PRIMARY):]
        advance = min(primary) > 0 and mean(primary) >= RULES["minimum_primary_mean_gain"] and min(stress) >= -RULES["maximum_stress_loss"]
        base.write_json(decision_path, {**common, "primary_mean_gain": mean(primary), "advance": advance})
        print(f"Primary mean {mean(primary):+.6f}, stress {stress}; advance {advance}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "develop", "decide", "confirm", "summarize"))
    parser.add_argument("--origin", type=int)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    args = parser.parse_args()
    signed = signature(args.archive, args.outputs)
    run = ROOT / "bottom-history-ab"
    run.mkdir(exist_ok=True)
    if args.phase == "freeze":
        freeze(args.archive, args.outputs, run, signed)
    elif args.phase in ("develop", "confirm"):
        allowed = HOLDOUTS if args.phase == "confirm" else (*PRIMARY, *STRESS)
        if args.origin not in allowed:
            parser.error("Select an origin registered for the phase")
        evaluate(args.archive, args.outputs, run, signed, args.origin, args.phase == "confirm")
    else:
        summary(args.outputs, run, signed, args.phase == "summarize")


if __name__ == "__main__":
    main()
