"""Compare Poisson with Tweedie under the first-round M5 training recipe."""

import argparse
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np

import run_cross_year_screen as history
import run_experiment as base
import run_store_department as paired


ROOT = Path(__file__).resolve().parent
QUESTION_FILE = ROOT / "tweedie_question.json"
QUESTION = base.read_json(QUESTION_FILE)
SPLIT = history.QUESTION
DEVELOPMENT = [origin for origins in SPLIT["development_origins_by_year"].values() for origin in origins]
PARAMETERS = dict(base.CONFIG["lightgbm"], objective="tweedie",
                  tweedie_variance_power=QUESTION["variance_power"])


def stamps(archive, workspace, outputs):
    return {
        **paired.verify_inputs(archive, workspace, outputs),
        "trial_files": {name: base.digest(ROOT / name) for name in (
            "run_tweedie_trial.py", "tweedie_question.json", "run_cross_year_screen.py",
            "run_store_day_profiles.py", "score_round02_confirmation.py",
        )},
    }


def fit_tweedie(training, target, future):
    columns = len(base.FEATURES)
    start = perf_counter()
    dataset = lgb.Dataset(training.reshape(-1, columns), label=target.ravel(),
                          feature_name=base.FEATURES, categorical_feature=base.CATEGORICAL)
    model = lgb.train(PARAMETERS, dataset, num_boost_round=base.CONFIG["boost_rounds"])
    fitted = perf_counter()
    values = model.predict(future.reshape(-1, columns), num_threads=PARAMETERS["num_threads"])
    forecast = values.reshape(future.shape[:2])
    assert np.isfinite(forecast).all() and (forecast >= 0).all()
    return forecast, {"fit_seconds": fitted - start, "predict_seconds": perf_counter() - fitted,
                      "trees": model.num_trees()}


def produce_pair(data, workspace, origin):
    inputs = base.get_features(data, origin)
    a, cached_a = paired.direct_prediction(workspace, origin, inputs)
    tweedie, timing = fit_tweedie(*inputs)
    details = {"training_origins": base.training_origins(origin), "training_rows": inputs[1].size,
               "baseline_from_cache": cached_a is not None, "tweedie_timing": timing}
    return {"A": a, "tweedie": tweedie}, details, cached_a


def gain(row):
    return paired.improvement(row, "tweedie")


def assess(archive, data, origin, point, details, cached_a):
    row = history.score(archive, data, origin, point)
    if cached_a is not None:
        assert abs(row["scores"]["A"]["wrmsse"] - cached_a) < 1e-10
    row.update(details)
    row["gain"] = gain(row)
    a = row["scores"]["A"]["by_level"]
    b = row["scores"]["tweedie"]["by_level"]
    row["gain_by_level"] = {level: a[level] - b[level] for level in a}
    assert np.isclose(np.mean(list(row["gain_by_level"].values())), row["gain"], atol=1e-12)
    print(f"d{origin} Poisson {row['scores']['A']['wrmsse']:.8f} "
          f"Tweedie {row['scores']['tweedie']['wrmsse']:.8f} "
          f"gain {row['gain']:+.8f} fit {details['tweedie_timing']['fit_seconds']:.1f}s", flush=True)
    return row


def save_predictions(path, point):
    with path.with_suffix(".tmp").open("wb") as destination:
        np.savez_compressed(destination, **point)
    path.with_suffix(".tmp").replace(path)
    return base.digest(path)


def window(archive, workspace, outputs, run, origin):
    if origin not in DEVELOPMENT:
        raise ValueError("Expected a registered development origin")
    result = run / f"d_{origin}.json"
    if result.exists():
        raise ValueError("Window has already been recorded")
    signed = stamps(archive, workspace, outputs)
    if origin not in QUESTION["pilot_origins"]:
        pilot = base.read_json(run / "pilot.json")
        assert pilot["stamps"] == signed and pilot["advance"]
    data = base.Data(archive)
    point, details, cached_a = produce_pair(data, workspace, origin)
    signature = save_predictions(run / f"d_{origin}_predictions.npz", point)
    row = assess(archive, data, origin, point, details, cached_a)
    base.write_json(result, {"stamps": signed, "assessment": row, "predictions_sha256": signature})


def pilot(archive, workspace, outputs, run):
    signed = stamps(archive, workspace, outputs)
    rows = paired.load_rows(run, QUESTION["pilot_origins"], signed)
    gains = [gain(row) for row in rows]
    mean_gain = float(np.mean(gains))
    advance = mean_gain >= QUESTION["minimum_pilot_gain"] and min(gains) >= -QUESTION["maximum_pilot_window_loss"]
    base.write_json(run / "pilot.json", {"stamps": signed, "question": QUESTION, "parameters": PARAMETERS,
                                        "boost_rounds": base.CONFIG["boost_rounds"], "windows": rows,
                                        "mean_gain": mean_gain, "advance": advance})
    print(f"Pilot mean gain {mean_gain:+.8f}; advance {advance}", flush=True)


def decide(archive, workspace, outputs, run):
    signed = stamps(archive, workspace, outputs)
    pilot_file = run / "pilot.json"
    pilot_result = base.read_json(pilot_file)
    assert pilot_result["stamps"] == signed and pilot_result["advance"]
    rows = paired.load_rows(run, DEVELOPMENT, signed)
    year_gains = {year: float(np.mean([gain(row) for row in rows if row["origin"] in origins]))
                  for year, origins in SPLIT["development_origins_by_year"].items()}
    macro_gain = float(np.mean(list(year_gains.values())))
    selected = (macro_gain >= SPLIT["minimum_year_macro_gain"]
                and sum(value > 0 for value in year_gains.values()) >= SPLIT["minimum_improved_years"]
                and min(year_gains.values()) >= -SPLIT["maximum_year_mean_loss"])
    base.write_json(run / "cross_year.json", {"stamps": signed, "pilot_sha256": base.digest(pilot_file),
                                             "windows": rows, "year_gains": year_gains,
                                             "macro_gain": macro_gain, "selected": selected})
    print(year_gains, f"macro {macro_gain:+.8f}; selected {selected}", flush=True)


def confirm(archive, workspace, outputs, run):
    selection_file = run / "cross_year.json"
    selection = base.read_json(selection_file)
    assert selection["stamps"] == stamps(archive, workspace, outputs) and selection["selected"]
    if (run / "confirmation_lock.json").exists():
        raise ValueError("Confirmation forecasts have already been frozen")
    data = base.Data(archive)
    origin = SPLIT["confirmation_origin"]
    point, details, cached_a = produce_pair(data, workspace, origin)
    prediction_sha = save_predictions(run / "confirmation_predictions.npz", point)
    lock = run / "confirmation_lock.json"
    base.write_json(lock, {"selection_sha256": base.digest(selection_file), "predictions_sha256": prediction_sha})
    row = assess(archive, data, origin, point, details, cached_a)
    promotes = gain(row) >= SPLIT["minimum_confirmation_gain"]
    base.write_json(run / "confirmation.json", {"assessment": row, "promote": promotes,
                                               "lock_sha256": base.digest(lock)})
    print(f"Promote {promotes}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["window", "pilot", "decide", "confirm"])
    parser.add_argument("--origin", type=int)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "tweedie")
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    shared = (args.archive, args.workspace, args.outputs, args.out_dir)
    if args.phase == "window":
        window(*shared, args.origin)
    else:
        {"pilot": pilot, "decide": decide, "confirm": confirm}[args.phase](*shared)


if __name__ == "__main__":
    main()
