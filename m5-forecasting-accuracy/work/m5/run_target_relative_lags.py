"""Test target-relative sales features on the 13-snapshot Poisson baseline."""

import argparse
from pathlib import Path
from statistics import mean
from time import perf_counter

import lightgbm as lgb
import numpy as np

import run_experiment as base
import run_history_extension as history
import run_store_day_mix as mix
from run_store_weekday_change import fitting_view
from run_tweedie_trial import save_predictions


ROOT = Path(__file__).resolve().parent
QUESTION_FILE = ROOT / "target_relative_lags_question.json"
QUESTION = base.read_json(QUESTION_FILE)
DEVELOPMENT = [*QUESTION["primary_origins"], *QUESTION["stress_origins"]]
HORIZON = base.HORIZON
FEATURES = [*base.FEATURES, "target_lag_28", "target_lag_35", "target_mean_7_at_lag_28", "target_mean_28_at_lag_28"]


def stamp(archive, outputs):
    receipt = outputs / "M5-model-repair-kaggle-results.json"
    best = base.read_json(receipt)["candidates"]["history-extension"]
    assert best["receipt"]["ref"] == QUESTION["baseline_submission_ref"]
    assert best["receipt"]["privateScore"] == QUESTION["baseline_private_wrmsse"]
    assert base.digest(outputs / best["receipt"]["fileName"]) == best["submission_sha256"]
    return {"baseline": history.stamp(archive, ROOT, outputs), "receipt_sha256": base.digest(receipt),
            "question_sha256": base.digest(QUESTION_FILE), "model_sha256": base.digest(Path(__file__))}


def target_sales_features(data, anchor, block):
    assert HORIZON == 28 and 55 <= anchor <= len(data.history)
    visible = data.history[:anchor]
    for lead in range(HORIZON):
        # The target row is zero-based; the latest included row is target minus 28.
        end = anchor + lead - 28 + 1
        block[lead, :, 0] = visible[end - 1]
        block[lead, :, 1] = visible[end - 8]
        block[lead, :, 2] = visible[end - 7:end].mean(axis=0)
        block[lead, :, 3] = visible[end - 28:end].mean(axis=0)


def inputs(data, origin):
    assert len(data.history) == origin
    snapshots = history.anchors(origin, QUESTION["snapshots"])
    shape = (HORIZON, len(data.panel), len(FEATURES))
    train = np.empty((len(snapshots), *shape), dtype=np.float32)
    labels = np.empty(train.shape[:-1], dtype=np.int32)
    future = np.empty(shape, dtype=np.float32)
    original_columns = len(base.FEATURES)
    for snapshot, block in zip((*snapshots, origin), (*train, future), strict=True):
        data.features(snapshot, block[:, :, :original_columns])
        target_sales_features(data, snapshot, block[:, :, original_columns:])
    for index, snapshot in enumerate(snapshots):
        assert snapshot + HORIZON <= origin
        labels[index] = data.history[snapshot:snapshot + HORIZON]
    # Check the most recent permissible covariate for both ends of the horizon.
    np.testing.assert_array_equal(future[0, :, original_columns], data.history[origin - 28])
    np.testing.assert_array_equal(future[-1, :, original_columns], data.history[origin - 1])
    return train, labels, future, snapshots


def fit_candidate(data, origin):
    started = perf_counter()
    train, labels, future, snapshots = inputs(data, origin)
    assert labels.size == 11_098_360 and len(FEATURES) == 28
    memory = train.nbytes + labels.nbytes + future.nbytes
    prepared = perf_counter()
    dataset = lgb.Dataset(train.reshape(-1, len(FEATURES)), label=labels.ravel(), feature_name=FEATURES,
                          categorical_feature=base.CATEGORICAL)
    model = lgb.train(base.CONFIG["lightgbm"], dataset, num_boost_round=max(history.CHECKPOINTS))
    fitted = perf_counter()
    assert model.num_trees() == max(history.CHECKPOINTS)
    points = {}
    splits = {}
    for rounds in history.CHECKPOINTS:
        values = model.predict(future.reshape(-1, len(FEATURES)), num_iteration=rounds,
                               num_threads=base.CONFIG["lightgbm"]["num_threads"])
        points[str(rounds)] = values.reshape(future.shape[:2])
        assert np.isfinite(values).all() and (values >= 0).all()
        count = model.feature_importance(iteration=rounds)[len(base.FEATURES):].tolist()
        splits[str(rounds)] = dict(zip(FEATURES[len(base.FEATURES):], count, strict=True))
    return points, {"snapshots": snapshots, "rows": labels.size, "input_array_bytes": memory,
                    "feature_seconds": prepared - started, "fit_seconds": fitted - prepared,
                    "predict_seconds": perf_counter() - fitted, "new_feature_splits": splits}


def archived_baseline(origin, signed):
    source = ROOT / "history-extension"
    if origin == history.QUESTION["confirmation_origin"]:
        record = base.read_json(source / "confirmation.json")
        lock_path = source / "confirmation_lock.json"
        lock = base.read_json(lock_path)
        assert record["lock_sha256"] == base.digest(lock_path)
        assert lock["selection_sha256"] == base.digest(source / "decision.json")
        path = source / "confirmation_predictions.npz"
    else:
        record = base.read_json(source / f"d_{origin}.json")
        lock = record
        path = source / f"d_{origin}_predictions.npz"
    assert record["origin"] == origin and lock["stamps"] == signed["baseline"]
    assert base.digest(path) == lock["predictions_sha256"]
    with np.load(path) as cached:
        return cached["B"], record["scores"]["B"]["wrmsse"], lock["predictions_sha256"]


def window(archive, run, signed, origin):
    result = run / f"d_{origin}.json"
    if result.exists():
        raise ValueError("Window already scored")
    old, expected, baseline_hash = archived_baseline(origin, signed)
    data = base.Data(archive)
    new, timing = fit_candidate(fitting_view(data, origin), origin)
    candidate = mix.daily_mix(new, data.stores)
    point = {"A": old, "B": candidate,
             "totals_only": mix.daily_mix({"100": candidate, "200": old}, data.stores),
             "shares_only": mix.daily_mix({"100": old, "200": candidate}, data.stores)}
    row = history.assess(archive, data, origin, point)
    assert abs(row["scores"]["A"]["wrmsse"] - expected) < 1e-12
    base.write_json(result, {**row, "stamps": signed, "baseline_predictions_sha256": baseline_hash,
        "timing": timing, "predictions_sha256": save_predictions(run / f"d_{origin}_predictions.npz", point)})


def decide(run, signed, outputs):
    destination = outputs / "M5-target-relative-lags-results.json"
    if destination.exists():
        raise ValueError("Selection already frozen")
    rows = []
    for origin in DEVELOPMENT:
        row = base.read_json(run / f"d_{origin}.json")
        assert row["origin"] == origin and row["stamps"] == signed
        assert row["predictions_sha256"] == base.digest(run / f"d_{origin}_predictions.npz")
        rows.append(row)
    primary = [row["gain"]["B"] for row in rows if row["origin"] in QUESTION["primary_origins"]]
    stress = [row["gain"]["B"] for row in rows if row["origin"] in QUESTION["stress_origins"]]
    advance = (min(primary) > 0 and mean(primary) >= QUESTION["minimum_primary_mean_gain"]
               and min(stress) >= -QUESTION["maximum_stress_loss"])
    base.write_json(destination, {"question": QUESTION, "features_added": FEATURES[len(base.FEATURES):],
        "stamps": signed, "windows": rows, "primary_mean_gain": mean(primary), "stress_gains": stress,
        "advance": advance})
    print(f"Primary mean {mean(primary):+.8f}; stress {stress}; advance {advance}", flush=True)


def confirm(archive, run, signed, outputs):
    selection_file = outputs / "M5-target-relative-lags-results.json"
    selection = base.read_json(selection_file)
    assert selection["stamps"] == signed and selection["advance"]
    report = outputs / "M5-target-relative-lags-confirmation.json"
    if report.exists():
        raise ValueError("Confirmation already scored")
    origin = QUESTION["confirmation_origin"]
    assert max(DEVELOPMENT) + HORIZON <= origin
    data = base.Data(archive)
    assert list(data.dates(origin)) == QUESTION["confirmation_dates"]
    lock = run / "confirmation_lock.json"
    path = run / "confirmation_predictions.npz"
    if lock.exists():
        sealed = base.read_json(lock)
        assert sealed["stamps"] == signed and sealed["selection_sha256"] == base.digest(selection_file)
        assert sealed["predictions_sha256"] == base.digest(path)
        with np.load(path) as cached:
            point = {arm: cached[arm] for arm in ("A", "B")}
    else:
        visible = fitting_view(data, origin)
        baseline, baseline_time = history.fit_span(visible, origin, QUESTION["snapshots"])
        candidate, candidate_time = fit_candidate(visible, origin)
        point = history.point_forecasts(baseline, candidate, data.stores, diagnostics=False)
        sealed = {"selection_sha256": base.digest(selection_file), "predictions_sha256": save_predictions(path, point),
                  "stamps": signed, "timing": {"A": baseline_time, "B": candidate_time}}
        base.write_json(lock, sealed)
    row = history.assess(archive, data, origin, point)
    promote = row["gain"]["B"] >= QUESTION["minimum_confirmation_gain"]
    base.write_json(report, {**row, "promote": promote, "lock_sha256": base.digest(lock), "timing": sealed["timing"]})
    print(f"Promote {promote}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("window", "decide", "confirm"))
    parser.add_argument("--origin", type=int)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "target-relative-lags")
    parser.add_argument("--outputs", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    signed = stamp(args.archive, args.outputs)
    if args.phase == "window":
        if args.origin not in DEVELOPMENT:
            parser.error("window requires a registered origin")
        window(args.archive, args.out_dir, signed, args.origin)
    elif args.phase == "decide":
        decide(args.out_dir, signed, args.outputs)
    else:
        confirm(args.archive, args.out_dir, signed, args.outputs)


if __name__ == "__main__":
    main()
