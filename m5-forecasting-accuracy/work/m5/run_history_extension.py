"""Test thirteen consecutive label snapshots while retaining the six recent ones."""

import argparse
from pathlib import Path
from statistics import mean
from time import perf_counter

import lightgbm as lgb
import numpy as np

import run_experiment as base
import run_store_day_mix as mix
import run_store_weekday_change as historical
from run_tweedie_trial import save_predictions


ROOT = Path(__file__).resolve().parent
QUESTION_FILE = ROOT / "history_extension_question.json"
QUESTION = base.read_json(QUESTION_FILE)
HORIZON = base.HORIZON
DEVELOPMENT = [*QUESTION["primary_origins"], QUESTION["stress_origin"]]
CHECKPOINTS = (100, 200)


def stamp(archive, workspace, outputs):
    path = outputs / "M5-store-day-mix-kaggle-result.json"
    receipt = base.read_json(path)
    assert receipt["submission"]["privateScore"] == "0.62908"
    assert base.digest(outputs / receipt["submission"]["fileName"]) == receipt["submission_sha256"]
    baseline = mix.stamps(archive, workspace, outputs)
    assert base.read_json(workspace / "store-day-mix/decision.json")["stamps"] == baseline
    return {"baseline": baseline, "receipt_sha256": base.digest(path),
            "question_sha256": base.digest(QUESTION_FILE), "model_sha256": base.digest(Path(__file__))}


def anchors(origin, count):
    if count not in (QUESTION["baseline_snapshots"], QUESTION["candidate_snapshots"]):
        raise ValueError("Unregistered snapshot count")
    result = list(range(origin - count*HORIZON, origin, HORIZON))
    old = base.training_origins(origin)
    assert result[-len(old):] == old and len(result) == count
    return result


def inputs(data, origin, count):
    assert len(data.history) == origin
    if count == QUESTION["baseline_snapshots"]:
        return base.get_features(data, origin)
    snapshots = anchors(origin, count)
    columns = len(base.FEATURES)
    series = len(data.panel)
    shape = (HORIZON, series, columns)
    train = np.empty((count, *shape), dtype=np.float32)
    labels = np.empty((count, HORIZON, series), dtype=np.int32)
    for index, start in enumerate(snapshots):
        assert start + HORIZON <= origin
        data.features(start, train[index])
        labels[index] = data.history[start:start+HORIZON]
    future = np.empty(shape, dtype=np.float32)
    data.features(origin, future)
    return train.reshape(-1, series, columns), labels.reshape(-1, series), future


def fit_span(data, origin, count):
    prepare = perf_counter()
    train, labels, future = inputs(data, origin, count)
    rows = labels.size
    assert rows == count * HORIZON * 30_490 and len(base.FEATURES) == 24
    memory = train.nbytes + labels.nbytes + future.nbytes
    start = perf_counter()
    columns = len(base.FEATURES)
    dataset = lgb.Dataset(train.reshape(-1, columns), label=labels.ravel(), feature_name=base.FEATURES,
                          categorical_feature=base.CATEGORICAL)
    model = lgb.train(base.CONFIG["lightgbm"], dataset, num_boost_round=max(CHECKPOINTS))
    fitted = perf_counter()
    assert model.num_trees() == max(CHECKPOINTS)
    out = {}
    for rounds in CHECKPOINTS:
        values = model.predict(future.reshape(-1, columns), num_iteration=rounds,
                               num_threads=base.CONFIG["lightgbm"]["num_threads"])
        out[str(rounds)] = values.reshape(future.shape[:2])
    assert all(np.isfinite(values).all() and (values >= 0).all() for values in out.values())
    return out, {"snapshots": anchors(origin, count), "rows": rows, "input_array_bytes": memory,
                 "feature_seconds": start - prepare, "fit_seconds": fitted - start,
                 "predict_seconds": perf_counter() - fitted}


def old_checkpoints(workspace, origin, signed):
    source = workspace / "boosting-rounds"
    path = source / f"d_{origin}_predictions.npz"
    audit = base.read_json(source / f"d_{origin}.json")
    assert audit["stamps"] == signed["baseline"]["initial_curve_stamps"]
    assert base.digest(path) == audit["predictions_sha256"]
    with np.load(path) as npz:
        return {str(rounds): npz[str(rounds)] for rounds in CHECKPOINTS}, audit["predictions_sha256"]


def point_forecasts(old, new, stores, *, diagnostics):
    result = {"A": mix.daily_mix(old, stores), "B": mix.daily_mix(new, stores)}
    if diagnostics:
        result["totals_only"] = mix.daily_mix({"100": new["100"], "200": old["200"]}, stores)
        result["shares_only"] = mix.daily_mix({"100": old["100"], "200": new["200"]}, stores)
    return result


def assess(archive, data, origin, point):
    scores, exclusions, _ = historical.score(archive, data, origin, point)
    values = {arm: row["wrmsse"] for arm, row in scores.items()}
    improvement = {arm: values["A"] - value for arm, value in values.items() if arm != "A"}
    print(f"d{origin} {values}; gain {improvement}", flush=True)
    return {"origin": origin, "dates": data.dates(origin), "scores": scores, "gain": improvement,
            "excluded_undefined_scale": exclusions}


def window(archive, workspace, outputs, run, signed, origin):
    result = run / f"d_{origin}.json"
    if result.exists():
        raise ValueError("Window already scored")
    data = base.Data(archive)
    old, checksum = old_checkpoints(workspace, origin, signed)
    new, timing = fit_span(historical.fitting_view(data, origin), origin, QUESTION["candidate_snapshots"])
    forecast = point_forecasts(old, new, data.stores, diagnostics=True)
    row = assess(archive, data, origin, forecast)
    references = base.read_json(outputs / "M5-boosting-reversal-audit.json")["windows"]
    expected = next(x["scores"]["001"]["wrmsse"] for x in references if x["origin"] == origin)
    assert abs(row["scores"]["A"]["wrmsse"] - expected) < 1e-12
    base.write_json(result, {**row, "stamps": signed, "source_checkpoints_sha256": checksum, "timing": timing,
        "predictions_sha256": save_predictions(run / f"d_{origin}_predictions.npz", forecast)})


def decide(run, signed):
    destination = run / "decision.json"
    if destination.exists():
        raise ValueError("Selection already frozen")
    rows = []
    for origin in DEVELOPMENT:
        row = base.read_json(run / f"d_{origin}.json")
        assert row["stamps"] == signed and row["predictions_sha256"] == base.digest(run / f"d_{origin}_predictions.npz")
        rows.append(row)
    primary = [row["gain"]["B"] for row in rows if row["origin"] in QUESTION["primary_origins"]]
    stress = next(row["gain"]["B"] for row in rows if row["origin"] == QUESTION["stress_origin"])
    advance = min(primary) > 0 and mean(primary) >= QUESTION["minimum_primary_mean_gain"] and stress >= -QUESTION["maximum_stress_loss"]
    base.write_json(destination, {"question": QUESTION, "stamps": signed, "windows": rows,
        "primary_mean_gain": mean(primary), "stress_gain": stress, "advance": advance})
    print(f"Primary mean {mean(primary):+.8f}; stress {stress:+.8f}; advance {advance}", flush=True)


def confirm(archive, run, signed):
    selection_file = run / "decision.json"
    selection = base.read_json(selection_file)
    assert selection["stamps"] == signed and selection["advance"]
    report = run / "confirmation.json"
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
        visible = historical.fitting_view(data, origin)
        old, original_timing = fit_span(visible, origin, QUESTION["baseline_snapshots"])
        new, extension_timing = fit_span(visible, origin, QUESTION["candidate_snapshots"])
        point = point_forecasts(old, new, data.stores, diagnostics=False)
        sealed = {"selection_sha256": base.digest(selection_file), "predictions_sha256": save_predictions(path, point),
                  "stamps": signed, "timing": {"A": original_timing, "B": extension_timing}}
        base.write_json(lock, sealed)
    row = assess(archive, data, origin, point)
    promote = row["gain"]["B"] >= QUESTION["minimum_confirmation_gain"]
    base.write_json(report, {**row, "promote": promote, "lock_sha256": base.digest(lock), "timing": sealed["timing"]})
    print(f"Promote {promote}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("window", "decide", "confirm"))
    parser.add_argument("--origin", type=int)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "history-extension")
    parser.add_argument("--outputs", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    signed = stamp(args.archive, args.workspace, args.outputs)
    if args.phase == "window":
        if args.origin not in DEVELOPMENT:
            parser.error("window requires a registered origin")
        window(args.archive, args.workspace, args.outputs, args.out_dir, signed, args.origin)
    elif args.phase == "decide":
        decide(args.out_dir, signed)
    else:
        confirm(args.archive, args.out_dir, signed)


if __name__ == "__main__":
    main()
