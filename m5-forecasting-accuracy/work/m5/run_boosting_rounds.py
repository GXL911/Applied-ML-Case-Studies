"""Read fixed checkpoints from a single Poisson fit for each M5 origin."""

import argparse
from pathlib import Path
from statistics import mean
from time import perf_counter

import lightgbm as lgb
import numpy as np

import run_experiment as base
import run_store_weekday_change as weekday
from run_tweedie_trial import save_predictions


ROOT = Path(__file__).resolve().parent
QUESTION_FILE = ROOT / "boosting_rounds_question.json"
QUESTION = base.read_json(QUESTION_FILE)
CHECKPOINTS = QUESTION["checkpoints"]
ORIGINS = QUESTION["primary_origins"] + QUESTION["stress_origins"]
REFERENCE = str(base.CONFIG["boost_rounds"])


def stamp(archive, workspace, outputs):
    current = weekday.stamp(archive, workspace / "snapshot-replacement", outputs)
    second = workspace / "round02"
    lock = second / "confirmation_lock.json"
    ab_file = second / "ab_confirmation.json"
    assert base.read_json(ab_file)["confirmation_lock_sha256"] == base.digest(lock)
    development = base.read_json(second / "baseline.json")
    assert development["round01_environment"] == current["round_one_environment"]
    return {"upstream": current, "code_sha256": base.digest(Path(__file__)),
            "question_sha256": base.digest(QUESTION_FILE),
            "round02_confirmation_sha256": base.digest(ab_file)}


def reference(workspace, origin, signed):
    if origin != 1577:
        return weekday.historical_baseline(workspace / "snapshot-replacement", origin, signed["upstream"])
    second = workspace / "round02"
    report = second / "ab_confirmation.json"
    assert base.digest(report) == signed["round02_confirmation_sha256"]
    row = base.read_json(report)["result"]
    assert row["origin"] == origin
    lock = base.read_json(second / "confirmation_lock.json")
    file = second / "confirmation_predictions.npz"
    assert base.digest(file) == lock["prediction_sha256"]
    with np.load(file) as saved:
        return saved["A"], row["scores"]["A"]["wrmsse"], lock["prediction_sha256"]


def forecast_checkpoints(data, origin, requested, max_rounds):
    assert data.history.shape[0] == origin
    training, target, future = base.get_features(data, origin)
    assert len(base.FEATURES) == 24 and target.size == 5_122_320
    start = perf_counter()
    reached = {}

    def save_elapsed(env):
        step = env.iteration + 1
        if step in requested:
            reached[str(step)] = perf_counter() - start

    columns = len(base.FEATURES)
    dataset = lgb.Dataset(training.reshape(-1, columns), label=target.ravel(), feature_name=base.FEATURES,
                          categorical_feature=base.CATEGORICAL)
    model = lgb.train(base.CONFIG["lightgbm"], dataset, num_boost_round=max_rounds, callbacks=[save_elapsed])
    fitted = perf_counter() - start
    assert model.num_trees() == max_rounds and len(reached) == len(requested)
    point, prediction_seconds = {}, {}
    for rounds in requested:
        before = perf_counter()
        values = model.predict(future.reshape(-1, columns), num_iteration=rounds,
                               num_threads=base.CONFIG["lightgbm"]["num_threads"]).reshape(future.shape[:2])
        assert np.isfinite(values).all() and (values >= 0).all()
        point[str(rounds)] = values
        prediction_seconds[str(rounds)] = perf_counter() - before
    return point, {"fit_seconds": fitted, "checkpoint_fit_seconds": reached,
                   "checkpoint_predict_seconds": prediction_seconds, "trained_trees": model.num_trees()}


def evaluate(archive, workspace, origin, run, signed, selection=None):
    stem = f"d_{origin}" if selection is None else "confirmation"
    report_file = run / f"{stem}.json"
    prediction_file = run / f"{stem}_predictions.npz"
    lock_file = run / "confirmation_lock.json"
    if report_file.exists():
        raise ValueError("Window already scored")
    data = base.Data(archive)
    visible = weekday.fitting_view(data, origin)
    expected = reference_digest = None
    chosen = base.read_json(selection)["selected"] if selection is not None else None
    requested = CHECKPOINTS if chosen is None else [int(REFERENCE), int(chosen)]
    if selection is not None and lock_file.exists():
        lock = base.read_json(lock_file)
        assert lock["stamps"] == signed and lock["selection_sha256"] == base.digest(selection)
        checksum = base.digest(prediction_file)
        assert checksum == lock["predictions_sha256"]
        with np.load(prediction_file) as saved:
            point = {str(rounds): saved[str(rounds)] for rounds in requested}
        timing = lock["timing"]
    else:
        point, timing = forecast_checkpoints(visible, origin, requested, max(CHECKPOINTS))
        if selection is None:
            cached, expected, reference_digest = reference(workspace, origin, signed)
        else:
            assert list(data.dates(origin)) == QUESTION["confirmation_dates"]
            cached, original_timing = base.fit_arm(*base.get_features(visible, origin), [slice(None)])
            timing["original_fit_for_replay"] = original_timing
        np.testing.assert_array_equal(point[REFERENCE], cached)
        checksum = save_predictions(prediction_file, point)
        if selection is not None:
            base.write_json(lock_file, {"selection_sha256": base.digest(selection),
                "predictions_sha256": checksum, "stamps": signed, "timing": timing})
    scores, exclusions, weight_error = weekday.score(archive, data, origin, point)
    reference_score = scores[REFERENCE]["wrmsse"]
    if expected is not None:
        assert abs(reference_score - expected) < 1e-10
    gains = {arm: reference_score - score["wrmsse"] for arm, score in scores.items()}
    gains_levels = {arm: {level: orig - scores[arm]["by_level"][level]
                          for level, orig in scores[REFERENCE]["by_level"].items()} for arm in scores}
    for arm in scores:
        assert abs(mean(gains_levels[arm].values()) - gains[arm]) < 1e-12
    result = {"origin": origin, "dates": data.dates(origin), "stamps": signed, "scores": scores,
        "gain": gains, "gain_by_level": gains_levels, "timing": timing,
        "excluded_undefined_scale": exclusions, "max_official_weight_error": weight_error,
        "training_origins": base.training_origins(origin), "training_rows": 5_122_320,
        "predictions_sha256": checksum, "reference_predictions_sha256": reference_digest,
        "first_100_bitwise_replay": True}
    if selection is not None:
        result.update(selected=chosen, lock_sha256=base.digest(lock_file),
                      promote=gains[chosen] >= QUESTION["minimum_confirmation_gain"])
    base.write_json(report_file, result)
    print(f"{stem} { {arm: value['wrmsse'] for arm, value in scores.items()} }; gains {gains}", flush=True)


def decide(run, signed):
    report = run / "decision.json"
    if report.exists():
        raise ValueError("Selection already frozen")
    rows = {}
    for origin in ORIGINS:
        row = base.read_json(run / f"d_{origin}.json")
        assert row["stamps"] == signed and row["first_100_bitwise_replay"]
        assert row["predictions_sha256"] == base.digest(run / f"d_{origin}_predictions.npz")
        rows[origin] = row
    summary = {}
    for rounds in CHECKPOINTS[1:]:
        arm = str(rounds)
        primary = [rows[origin]["gain"][arm] for origin in QUESTION["primary_origins"]]
        stress = [rows[origin]["gain"][arm] for origin in QUESTION["stress_origins"]]
        summary[arm] = {"primary_gains": primary, "mean_primary_gain": mean(primary), "stress_gains": stress,
                        "eligible": min(primary) > 0 and mean(primary) >= QUESTION["minimum_primary_mean_gain"]
                        and min(stress) >= -QUESTION["maximum_stress_window_loss"]}
    eligible = [arm for arm in summary if summary[arm]["eligible"]]
    selected = max(eligible, key=lambda arm: (summary[arm]["mean_primary_gain"], -int(arm)), default=None)
    base.write_json(report, {"selected": selected, "stamps": signed, "question": QUESTION,
                             "summary": summary, "windows": list(rows.values())})
    print(summary, f"selected {selected}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("window", "decide", "confirm"))
    parser.add_argument("--origin", type=int)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "boosting-rounds")
    parser.add_argument("--outputs", type=Path, required=True)
    args = parser.parse_args()
    run = args.out_dir
    run.mkdir(exist_ok=True, parents=True)
    signed = stamp(args.archive, args.workspace, args.outputs)
    if args.phase == "window":
        if args.origin not in ORIGINS:
            parser.error("window needs a registered selection or stress origin")
        evaluate(args.archive, args.workspace, args.origin, run, signed)
    elif args.phase == "decide":
        decide(run, signed)
    else:
        selection = run / "decision.json"
        decision = base.read_json(selection)
        assert decision["stamps"] == signed and decision["selected"] is not None
        holdout = QUESTION["confirmation_origin"]
        assert min(base.training_origins(min(ORIGINS))) >= holdout + base.HORIZON
        evaluate(args.archive, args.workspace, holdout, run, signed, selection)


if __name__ == "__main__":
    main()
