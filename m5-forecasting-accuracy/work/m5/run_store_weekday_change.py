"""Test one aggregate weekday feature on the recent-only Poisson baseline."""

import argparse
from copy import copy
from pathlib import Path
from statistics import mean
from time import perf_counter

import lightgbm as lgb
import numpy as np

import run_experiment as base
from run_bottleneck_audit import score_context
from run_store_day_profiles import aggregates
from run_tweedie_trial import save_predictions
from score_round02_confirmation import scoring_support


ROOT = Path(__file__).resolve().parent
QUESTION_FILE = ROOT / "store_weekday_change_question.json"
QUESTION = base.read_json(QUESTION_FILE)
FEATURE = "store_weekday_change"
FEATURES = [*base.FEATURES, FEATURE]
ORIGINS = QUESTION["spring_origins"] + QUESTION["summer_stress_origins"]
HORIZON = base.HORIZON
SOURCE_NAMES = {1269: "confirmation_summer"}


def stamp(archive, source, outputs):
    received = base.read_json(outputs / "M5-Kaggle-late-results.json")
    receipt = next(row for row in received["submissions"] if row["candidate"] == "direct")
    assert receipt["kaggle_private_wrmsse"] == "0.63721"
    assert base.digest(outputs / receipt["file_name"]) == receipt["submission_sha256"]
    upstream = source / "decision.json"
    environment = base.environment(archive)
    assert environment == base.read_json(upstream)["stamps"]["prior"]["environment"]
    return {"round_one_environment": environment, "kaggle_baseline_receipt": receipt,
            "source_selection_sha256": base.digest(upstream),
            "code_sha256": {name: base.digest(ROOT / name) for name in (
                "run_store_weekday_change.py", QUESTION_FILE.name, "run_store_day_profiles.py",
                "run_bottleneck_audit.py", "score_round02_confirmation.py",
            )}}


def fitting_view(data, origin):
    visible = copy(data)
    visible.history = data.history[:origin]
    visible.history.setflags(write=False)
    return visible


def weekday_change(totals, anchor):
    if anchor < 56 or anchor > len(totals):
        raise ValueError("Need the 56 complete days preceding each forecast origin")
    previous, recent = totals[anchor - 56:anchor].reshape(2, 4, 7, -1).mean(axis=1)
    return np.log1p(recent) - np.log1p(previous)


def feature_inputs(data, origin):
    assert data.history.shape[0] == origin
    anchors = base.training_origins(origin)
    series = len(data.panel)
    columns = len(FEATURES)
    shape = (HORIZON, series, columns)
    x = np.empty((len(anchors), *shape), dtype=np.float32)
    y = np.empty((len(anchors), HORIZON, series), dtype=np.int32)
    future = np.empty(shape, dtype=np.float32)
    store_codes = data.category_codes[:, 3]
    totals = aggregates(data.history, data.stores)
    slots = np.arange(HORIZON) % 7
    for anchor, block in zip((*anchors, origin), (*x, future), strict=True):
        data.features(anchor, block[:, :, :-1])
        delta = weekday_change(totals, anchor)
        block[:, :, -1] = delta[slots[:, None], store_codes]
    for index, anchor in enumerate(anchors):
        assert anchor + HORIZON <= origin
        y[index] = data.history[anchor:anchor + HORIZON]
    return x.reshape(-1, series, columns), y.reshape(-1, series), future


def fit_candidate(data, origin):
    x, y, future = feature_inputs(data, origin)
    assert y.size == 5_122_320 and np.isfinite(x[:, :, -1]).all()
    start = perf_counter()
    dataset = lgb.Dataset(x.reshape(-1, len(FEATURES)), label=y.ravel(), feature_name=FEATURES,
                          categorical_feature=base.CATEGORICAL)
    model = lgb.train(base.CONFIG["lightgbm"], dataset, num_boost_round=base.CONFIG["boost_rounds"])
    fitted = perf_counter()
    point = model.predict(future.reshape(-1, len(FEATURES)),
                          num_threads=base.CONFIG["lightgbm"]["num_threads"]).reshape(future.shape[:2])
    assert np.isfinite(point).all() and (point >= 0).all()
    return point, {"fit_seconds": fitted - start, "predict_seconds": perf_counter() - fitted,
                   "trees": model.num_trees(), "feature_splits": int(model.feature_importance()[-1]),
                   "feature_split_gain": float(model.feature_importance(importance_type="gain")[-1])}


def preflight(archive, run, signed):
    data = base.Data(archive)
    origin = QUESTION["spring_origins"][0]
    visible = fitting_view(data, origin)
    x, y, future = feature_inputs(visible, origin)
    old_x, old_y, old_future = base.get_features(visible, origin)
    for start in range(0, len(x), HORIZON):
        stop = start + HORIZON
        np.testing.assert_array_equal(x[start:stop, :, :-1], old_x[start:stop])
    np.testing.assert_array_equal(y, old_y)
    np.testing.assert_array_equal(future[:, :, :-1], old_future)

    totals = aggregates(visible.history, visible.stores)
    historical_weekdays = visible.calendar["wday"].to_numpy()
    for anchor, values in ((origin - HORIZON, x[-HORIZON:, :, -1]), (origin, future[:, :, -1])):
        # Cross-check against the calendar weekday and per-store means without using the slot layout.
        for lead in range(HORIZON):
            weekday = historical_weekdays[anchor + lead]
            old = np.arange(anchor - 56, anchor - 28)
            new = np.arange(anchor - 28, anchor)
            recent_mean = totals[new[historical_weekdays[new] == weekday]].mean(axis=0)
            old_mean = totals[old[historical_weekdays[old] == weekday]].mean(axis=0)
            expected = np.log1p(recent_mean) - np.log1p(old_mean)
            np.testing.assert_array_equal(values[lead], expected[visible.category_codes[:, 3]].astype(np.float32))
        perturbed = totals.copy()
        perturbed[anchor:] *= 10
        np.testing.assert_array_equal(weekday_change(totals, anchor), weekday_change(perturbed, anchor))
    confirmation = QUESTION["confirmation_origin"]
    assert list(data.dates(confirmation)) == QUESTION["confirmation_dates"]
    assert all(abs(confirmation - origin) >= HORIZON and min(base.training_origins(origin))
               >= confirmation + HORIZON for origin in ORIGINS)
    base.write_json(run / "preflight.json", {"stamps": signed, "origin": origin, "feature": FEATURE,
        "same_training_targets_and_existing_feature_values": True, "calendar_alignment_checked": True,
        "post_anchor_perturbation_check": True, "confirmation_target_dates_outside_all_dev_fit_targets": True})
    print("Preflight passed: original 24 feature values and training targets match exactly", flush=True)


def historical_baseline(source, origin, signed):
    prior = base.read_json(source / "decision.json")
    name = SOURCE_NAMES.get(origin, f"d_{origin}")
    row = base.read_json(source / f"{name}.json")
    assert row["stamps"] == prior["stamps"]
    assert base.digest(source / "decision.json") == signed["source_selection_sha256"]
    path = source / f"{name}_predictions.npz"
    digest = base.digest(path)
    assert row["predictions_sha256"] == digest
    if origin in SOURCE_NAMES:
        lock_path = source / f"{name}_lock.json"
        assert row["lock_sha256"] == base.digest(lock_path)
        assert base.read_json(lock_path)["predictions_sha256"] == digest
    with np.load(path) as saved:
        return saved["0"], row["scores"]["0"]["wrmsse"], digest


def score(archive, data, origin, forecasts):
    if origin == 1913:
        prepared, weight_error = score_context(archive, data, origin)
        exclusions = []
    else:
        prepared, exclusions, _, _ = scoring_support(data, origin)
        weight_error = None
    truth = data.history[origin:origin + HORIZON]
    scores = {arm: data.metrics.evaluate(prepared, truth, point) for arm, point in forecasts.items()}
    return scores, exclusions, weight_error


def evaluate(archive, source, run, signed, origin, *, selection=None):
    name = "confirmation" if selection is not None else f"d_{origin}"
    result = run / f"{name}.json"
    predictions = run / f"{name}_predictions.npz"
    lock_file = run / "confirmation_lock.json"
    if result.exists():
        raise ValueError("Window already scored")
    data = base.Data(archive)
    visible = fitting_view(data, origin)
    expected = reference_digest = None
    if selection is not None and lock_file.exists():
        lock = base.read_json(lock_file)
        assert lock["stamps"] == signed and lock["selection_sha256"] == base.digest(selection)
        checksum = base.digest(predictions)
        assert lock["predictions_sha256"] == checksum
        with np.load(predictions) as saved:
            points = {arm: saved[arm] for arm in ("A", "B")}
        timing = lock["timing"]
    else:
        timing = {}
        if selection is None:
            a, expected, reference_digest = historical_baseline(source, origin, signed)
        else:
            a, timing["A"] = base.fit_arm(*base.get_features(visible, origin), [slice(None)])
        b, timing["B"] = fit_candidate(visible, origin)
        points = {"A": a, "B": b}
        checksum = save_predictions(predictions, points)
        if selection is not None:
            base.write_json(lock_file, {"stamps": signed, "selection_sha256": base.digest(selection),
                                        "predictions_sha256": checksum, "timing": timing})
    scores, exclusions, weight_error = score(archive, data, origin, points)
    if expected is not None:
        assert abs(scores["A"]["wrmsse"] - expected) < 1e-10
    gain = scores["A"]["wrmsse"] - scores["B"]["wrmsse"]
    levels = {key: value - scores["B"]["by_level"][key] for key, value in scores["A"]["by_level"].items()}
    assert abs(mean(levels.values()) - gain) < 1e-12
    row = {"origin": origin, "dates": data.dates(origin), "stamps": signed, "scores": scores,
           "gain": gain, "gain_by_level": levels, "excluded_undefined_scale": exclusions,
           "max_official_weight_error": weight_error, "training_rows": 5_122_320,
           "training_origins": base.training_origins(origin), "predictions_sha256": checksum,
           "baseline_reference_sha256": reference_digest, "timing": timing}
    if selection is not None:
        row.update(lock_sha256=base.digest(lock_file), promote=gain >= QUESTION["minimum_confirmation_gain"])
    base.write_json(result, row)
    print(f"{name} A {scores['A']['wrmsse']:.8f} B {scores['B']['wrmsse']:.8f} "
          f"gain {gain:+.8f}; {timing['B']['feature_splits']} feature splits", flush=True)


def decide(run, signed):
    windows = []
    for origin in ORIGINS:
        row = base.read_json(run / f"d_{origin}.json")
        assert row["stamps"] == signed
        assert row["predictions_sha256"] == base.digest(run / f"d_{origin}_predictions.npz")
        windows.append(row)
    spring = [row["gain"] for row in windows if row["origin"] in QUESTION["spring_origins"]]
    summer = [row["gain"] for row in windows if row["origin"] in QUESTION["summer_stress_origins"]]
    advances = (mean(spring) >= QUESTION["minimum_spring_mean_gain"]
                and sum(gain > 0 for gain in spring) >= QUESTION["minimum_spring_wins"]
                and min(spring) >= -QUESTION["maximum_spring_window_loss"]
                and mean(summer) >= -QUESTION["maximum_summer_mean_loss"]
                and min(summer) >= -QUESTION["maximum_summer_window_loss"])
    base.write_json(run / "decision.json", {"stamps": signed, "question": QUESTION, "windows": windows,
        "spring_mean_gain": mean(spring), "summer_mean_gain": mean(summer), "advance": advances})
    print(f"Spring mean {mean(spring):+.8f}; summer mean {mean(summer):+.8f}; advance {advances}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "window", "decide", "confirm"))
    parser.add_argument("--origin", type=int)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--source", type=Path, default=ROOT / "snapshot-replacement")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "store-weekday-change")
    parser.add_argument("--outputs", type=Path, required=True)
    args = parser.parse_args()
    run = args.out_dir
    run.mkdir(exist_ok=True, parents=True)
    signed = stamp(args.archive, args.source, args.outputs)
    if args.phase == "preflight":
        preflight(args.archive, run, signed)
        return
    assert base.read_json(run / "preflight.json")["stamps"] == signed
    if args.phase == "window":
        if args.origin not in ORIGINS:
            parser.error("window needs a registered development or stress origin")
        evaluate(args.archive, args.source, run, signed, args.origin)
    elif args.phase == "decide":
        decide(run, signed)
    else:
        selection = run / "decision.json"
        decision = base.read_json(selection)
        assert decision["stamps"] == signed and decision["advance"]
        evaluate(args.archive, args.source, run, signed, QUESTION["confirmation_origin"], selection=selection)


if __name__ == "__main__":
    main()
