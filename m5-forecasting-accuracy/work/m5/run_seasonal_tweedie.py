"""Test the interaction between loss and seasonal training coverage on M5."""

import argparse
from pathlib import Path

import numpy as np

import run_experiment as base
import run_round04 as seasonal
import run_tweedie_trial as trial
from score_round02_confirmation import scoring_support


ROOT = Path(__file__).resolve().parent
QUESTION_FILE = ROOT / "seasonal_tweedie_question.json"
QUESTION = base.read_json(QUESTION_FILE)
POISSON = ("recent_poisson", "seasonal_poisson")
CANDIDATE = "seasonal_tweedie"


def stamp(archive, workspace, outputs):
    result = trial.stamps(archive, workspace, outputs)
    result["factorial_files"] = {name: base.digest(ROOT / name) for name in (
        "run_seasonal_tweedie.py", QUESTION_FILE.name, "run_round04.py", "round04_protocol.json",
    )}
    return result


def frozen_recent(workspace, origin, stamp):
    path = workspace / "tweedie"
    if origin == 1605:
        selection = base.read_json(path / "cross_year.json")
        assert selection["stamps"] == {k: v for k, v in stamp.items() if k != "factorial_files"}
        lock = base.read_json(path / "confirmation_lock.json")
        assert lock["selection_sha256"] == base.digest(path / "cross_year.json")
        file = path / "confirmation_predictions.npz"
    else:
        lock = base.read_json(path / f"d_{origin}.json")
        assert lock["stamps"] == {k: v for k, v in stamp.items() if k != "factorial_files"}
        file = path / f"d_{origin}_predictions.npz"
    assert lock["predictions_sha256"] == base.digest(file)
    with np.load(file) as predictions:
        return {"recent_poisson": predictions["A"], "recent_tweedie": predictions["tweedie"]}


def forecasts(data, workspace, origin, signed):
    timing = {}
    if origin in (1605, 1885):
        point = frozen_recent(workspace, origin, signed)
    else:
        inputs = base.get_features(data, origin)
        a, timing["recent_poisson"] = base.fit_arm(*inputs, [slice(None)])
        tweedie, timing["recent_tweedie"] = trial.fit_tweedie(*inputs)
        point = {"recent_poisson": a, "recent_tweedie": tweedie}
        del inputs
    inputs = seasonal.seasonal_inputs(data, origin)
    if origin == 1885:
        prior = workspace / "round04"
        file = prior / "development_predictions.npz"
        assert base.read_json(prior / "development.json")["predictions_sha256"] == base.digest(file)
        with np.load(file) as saved:
            point["seasonal_poisson"] = saved[f"d_{origin}_seasonal"]
    else:
        point["seasonal_poisson"], timing["seasonal_poisson"] = base.fit_arm(*inputs, [slice(None)])
    point[CANDIDATE], timing[CANDIDATE] = trial.fit_tweedie(*inputs)
    return point, timing


def assess(data, origin, point):
    prepared, exclusions, _, _ = scoring_support(data, origin)
    truth = data.history[origin:origin + base.HORIZON]
    scores = {name: data.metrics.evaluate(prepared, truth, pred) for name, pred in point.items()}
    values = {name: row["wrmsse"] for name, row in scores.items()}
    recent_gain = values["recent_poisson"] - values["recent_tweedie"]
    seasonal_gain = values["seasonal_poisson"] - values[CANDIDATE]
    print(f"d{origin} {values}; Tweedie interaction {seasonal_gain - recent_gain:+.8f}", flush=True)
    return {"scores": scores, "exclusions": exclusions,
            "gain_vs_poisson_arms": {name: values[name] - values[CANDIDATE] for name in POISSON},
            "gain_from_seasonal_inputs_for_tweedie": values["recent_tweedie"] - values[CANDIDATE],
            "tweedie_interaction": seasonal_gain - recent_gain}


def evaluate(archive, workspace, run, origin, signed, *, selection_file=None):
    root = f"d_{origin}" if selection_file is None else "confirmation"
    record = run / f"{root}.json"
    if record.exists():
        raise ValueError("Window already recorded")
    data = base.Data(archive)
    point, timing = forecasts(data, workspace, origin, signed)
    forecast_file = run / f"{root}_predictions.npz"
    checksum = trial.save_predictions(forecast_file, point)
    lock = None
    if selection_file is not None:
        lock = run / "confirmation_lock.json"
        base.write_json(lock, {"selection_sha256": base.digest(selection_file), "predictions_sha256": checksum})
    row = assess(data, origin, point)
    evidence = {**row, "origin": origin, "dates": data.dates(origin), "stamps": signed,
                "predictions_sha256": checksum, "fresh_fit_timing": timing,
                "recent_origins": base.training_origins(origin), "seasonal_origins": seasonal.seasonal_origins(origin)}
    if lock is not None:
        evidence["lock_sha256"] = base.digest(lock)
        evidence["promote"] = min(row["gain_vs_poisson_arms"].values()) >= QUESTION[
            "minimum_confirmation_gain_vs_both_poisson_arms"]
    base.write_json(record, evidence)


def decide(run, signed):
    rows = {origin: base.read_json(run / f"d_{origin}.json") for origin in QUESTION["development_origins"]}
    for origin, row in rows.items():
        assert row["stamps"] == signed
        assert row["predictions_sha256"] == base.digest(run / f"d_{origin}_predictions.npz")
    mean_gains = {a: float(np.mean([rows[d]["gain_vs_poisson_arms"][a]
                                  for d in QUESTION["summer_development_origins"]])) for a in POISSON}
    minimum = min(gain for row in rows.values() for gain in row["gain_vs_poisson_arms"].values())
    selected = (min(mean_gains.values()) >= QUESTION["minimum_mean_gain_vs_both_poisson_arms"]
                and minimum >= -QUESTION["maximum_window_loss_vs_both_poisson_arms"])
    base.write_json(run / "decision.json", {"stamps": signed, "question": QUESTION, "windows": rows,
                                            "summer_mean_gains": mean_gains, "worst_gain": minimum,
                                            "selected": selected})
    print(f"Summer gains {mean_gains}; worst {minimum:+.8f}; selected {selected}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["window", "decide", "confirm"])
    parser.add_argument("--origin", type=int)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "seasonal-tweedie")
    args = parser.parse_args()
    run = args.out_dir
    run.mkdir(exist_ok=True, parents=True)
    signed = stamp(args.archive, args.workspace, args.outputs)
    if args.phase == "window":
        if args.origin not in QUESTION["development_origins"]:
            raise ValueError("Expected a registered development window")
        evaluate(args.archive, args.workspace, run, args.origin, signed)
    elif args.phase == "decide":
        decide(run, signed)
    else:
        selection = run / "decision.json"
        decision = base.read_json(selection)
        assert decision["stamps"] == signed and decision["selected"]
        evaluate(args.archive, args.workspace, run, QUESTION["confirmation_origin"], signed,
                 selection_file=selection)


if __name__ == "__main__":
    main()
