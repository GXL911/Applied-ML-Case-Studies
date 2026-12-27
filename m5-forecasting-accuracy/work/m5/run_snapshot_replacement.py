"""Compare replacement of zero, one, or two training snapshots under Poisson."""

import argparse
from copy import copy
from pathlib import Path
from statistics import mean

import numpy as np

import run_experiment as base
import run_round04 as seasonal
import run_seasonal_tweedie as previous
import run_tweedie_trial as trial
from run_bottleneck_audit import score_context
from score_round02_confirmation import scoring_support


ROOT = Path(__file__).resolve().parent
QUESTION_FILE = ROOT / "snapshot_replacement_question.json"
QUESTION = base.read_json(QUESTION_FILE)
GROUPS = QUESTION["groups"]
ARMS = ("0", "1", "2")


def stamp(archive, workspace, outputs):
    return {"prior": previous.stamp(archive, workspace, outputs),
            "code_sha256": base.digest(Path(__file__)), "protocol_sha256": base.digest(QUESTION_FILE)}


def get_cached(workspace, origin, signed):
    if origin in (877, 1241, 1605):
        source = workspace / "seasonal-tweedie"
        prefix = "confirmation" if origin == 1241 else f"d_{origin}"
        evidence = base.read_json(source / f"{prefix}.json")
        assert evidence["stamps"] == signed["prior"]
        file = source / f"{prefix}_predictions.npz"
        assert base.digest(file) == evidence["predictions_sha256"]
        with np.load(file) as cache:
            point = {"0": cache["recent_poisson"], "2": cache["seasonal_poisson"]}
        return point, {"0": evidence["scores"]["recent_poisson"]["wrmsse"],
                       "2": evidence["scores"]["seasonal_poisson"]["wrmsse"]}

    source = workspace / "round04"
    if origin == 1213:
        evidence = base.read_json(source / "confirmation.json")
        lock = source / "confirmation_lock.json"
        file = source / "confirmation_predictions.npz"
        assert evidence["prediction_lock_sha256"] == base.digest(lock)
        assert base.read_json(lock)["prediction_sha256"] == base.digest(file)
        with np.load(file) as cache:
            point = {"0": cache["A"], "2": cache["seasonal"]}
        scores = evidence["result"]["scores"]
        return point, {"0": scores["A"]["wrmsse"], "2": scores["seasonal"]["wrmsse"]}

    evidence = base.read_json(source / "development.json")
    file = source / "development_predictions.npz"
    assert evidence["predictions_sha256"] == base.digest(file)
    a, score_a = trial.paired.direct_prediction(workspace, origin, None)
    with np.load(file) as cache:
        b = cache[f"d_{origin}_seasonal"]
    row = next(row for row in evidence["windows"] if row["origin"] == origin)
    return {"0": a, "2": b}, {"0": score_a, "2": row["scores"]["seasonal"]["wrmsse"]}


def fit(data, origin, arm):
    if arm == "2":
        training, target, future = seasonal.seasonal_inputs(data, origin)
    else:
        training, target, future = base.get_features(data, origin)
    if arm == "1":
        previous_year = origin - 364
        data.features(previous_year, training[:base.HORIZON])
        target[:base.HORIZON] = data.history[previous_year:previous_year + base.HORIZON]
    assert target.size == 5_122_320
    return base.fit_arm(training, target, future, [slice(None)])


def assess(archive, data, origin, point):
    if origin == 1913:
        prepared, weight_error = score_context(archive, data, origin)
        exclusions = []
    else:
        prepared, exclusions, _, _ = scoring_support(data, origin)
        weight_error = None
    actual = data.history[origin:origin + base.HORIZON]
    assert all(values.shape == actual.shape and np.isfinite(values).all() and (values >= 0).all()
               for values in point.values())
    return {"scores": {arm: data.metrics.evaluate(prepared, actual, point[arm]) for arm in ARMS},
            "excluded_undefined_scale": exclusions, "max_official_weight_error": weight_error}


def evaluate(archive, workspace, run, origin, signed, *, selection_file=None, group=None):
    name = f"d_{origin}" if selection_file is None else f"confirmation_{group}"
    report = run / f"{name}.json"
    lock_file = run / f"{name}_lock.json"
    prediction_file = run / f"{name}_predictions.npz"
    if report.exists():
        raise ValueError("Window already scored")
    data = base.Data(archive)
    fitting_data = copy(data)
    fitting_data.history = data.history[:origin]
    fitting_data.history.setflags(write=False)
    point, expected, timing = {}, {}, {}
    if selection_file is None:
        point, expected = get_cached(workspace, origin, signed)
    if lock_file.exists():
        lock = base.read_json(lock_file)
        assert lock["stamps"] == signed and lock["selection_sha256"] == base.digest(selection_file)
        assert lock["predictions_sha256"] == base.digest(prediction_file)
        with np.load(prediction_file) as frozen:
            point = {arm: frozen[arm] for arm in ARMS}
        timing = lock["fresh_fit_timing"]
        checksum = lock["predictions_sha256"]
    else:
        for arm in ARMS:
            if arm not in point:
                point[arm], timing[arm] = fit(fitting_data, origin, arm)
        checksum = trial.save_predictions(prediction_file, point)
        if selection_file is not None:
            base.write_json(lock_file, {"stamps": signed, "selection_sha256": base.digest(selection_file),
                                        "predictions_sha256": checksum, "fresh_fit_timing": timing})
    row = assess(archive, data, origin, point)
    values = {arm: record["wrmsse"] for arm, record in row["scores"].items()}
    for arm, score in expected.items():
        assert abs(score - values[arm]) < 1e-10, (origin, arm, score, values[arm])
    per_level = {arm: {level: baseline - row["scores"][arm]["by_level"][level]
                       for level, baseline in row["scores"]["0"]["by_level"].items()} for arm in ("1", "2")}
    row.update(origin=origin, dates=data.dates(origin), stamps=signed, predictions_sha256=checksum,
               fresh_fit_timing=timing, training_rows_by_arm={arm: 5_122_320 for arm in ARMS},
               training_origins={"0": base.training_origins(origin), "2": seasonal.seasonal_origins(origin),
                                 "1": [origin - 364, *base.training_origins(origin)[1:]]},
               gain_by_level_vs_zero=per_level)
    if selection_file is not None:
        selection = base.read_json(selection_file)["groups"][group]["selected"]
        gain = values["0"] - values[selection]
        gap = values[selection] - min(values.values())
        row.update(lock_sha256=base.digest(lock_file), selected=selection, selected_gain_vs_zero=gain,
                   selected_gap_from_best=gap,
                   confirmed=(gain >= QUESTION["minimum_confirmation_gain"]
                              and gap <= QUESTION["confirmation_tolerance_to_best"]))
    base.write_json(report, row)
    print(f"{name} {values}; fits {timing}", flush=True)


def decide(run, signed):
    decisions = {}
    for name, spec in GROUPS.items():
        rows = []
        for origin in spec["development_origins"]:
            row = base.read_json(run / f"d_{origin}.json")
            assert row["stamps"] == signed
            assert row["predictions_sha256"] == base.digest(run / f"d_{origin}_predictions.npz")
            rows.append(row)
        scores = {arm: [row["scores"][arm]["wrmsse"] for row in rows] for arm in ARMS}
        gains = {arm: [a - score for a, score in zip(scores["0"], scores[arm], strict=True)]
                 for arm in ("1", "2")}
        means = {arm: mean(values) for arm, values in gains.items()}
        eligible = [arm for arm, values in gains.items() if means[arm] >= QUESTION["minimum_mean_gain"]
                    and min(values) >= -QUESTION["maximum_window_loss"]
                    and sum(gain > 0 for gain in values) >= QUESTION["minimum_improved_windows"]]
        best = max((means[arm] for arm in eligible), default=0.0)
        selected = next((arm for arm in eligible if best - means[arm] <= QUESTION["tie_margin"]), "0")
        decisions[name] = {"selected": selected, "eligible": eligible, "mean_gains": means,
                           "mean_scores": {arm: mean(values) for arm, values in scores.items()}, "windows": rows}
        print(f"{name} mean gains {means}; select {selected}", flush=True)
    base.write_json(run / "decision.json", {"stamps": signed, "question": QUESTION, "groups": decisions})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["window", "decide", "confirm"])
    parser.add_argument("--origin", type=int)
    parser.add_argument("--group", choices=GROUPS)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "snapshot-replacement")
    args = parser.parse_args()
    run = args.out_dir
    run.mkdir(exist_ok=True, parents=True)
    signed = stamp(args.archive, args.workspace, args.outputs)
    if args.phase == "window":
        if not any(args.origin in spec["development_origins"] for spec in GROUPS.values()):
            raise ValueError("Expected a registered development origin")
        evaluate(args.archive, args.workspace, run, args.origin, signed)
    elif args.phase == "decide":
        decide(run, signed)
    else:
        if args.group is None:
            parser.error("confirm needs --group")
        selection_file = run / "decision.json"
        assert base.read_json(selection_file)["stamps"] == signed
        evaluate(args.archive, args.workspace, run, GROUPS[args.group]["confirmation_origin"], signed,
                 selection_file=selection_file, group=args.group)


if __name__ == "__main__":
    main()
