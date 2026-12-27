"""Test within-store department pooling against the original global direct model."""

import argparse
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd

import run_experiment as base
import run_cross_year_screen as history


ROOT = Path(__file__).resolve().parent
QUESTION_PATH = ROOT / "store_department_question.json"
QUESTION = base.read_json(QUESTION_PATH)
SPLIT = history.QUESTION
CHOICES = QUESTION["order"]
DEVELOPMENT = [origin for values in SPLIT["development_origins_by_year"].values() for origin in values]


def group_indexes(panel):
    codes, keys = pd.MultiIndex.from_frame(panel[["store_id", "dept_id"]]).factorize(sort=True)
    groups = [np.flatnonzero(codes == number) for number in range(len(keys))]
    assert np.array_equal(np.sort(np.concatenate(groups)), np.arange(len(panel)))
    return zip(keys, groups, strict=True)


def fit_grouped(training, target, future, panel):
    feature_count = len(base.FEATURES)
    configuration = {**base.CONFIG["lightgbm"], "num_threads": QUESTION["group_threads"]}
    result = np.empty(future.shape[:2], dtype=np.float64)
    groups = []
    for name, indexes in group_indexes(panel):
        x = training[:, indexes, :].reshape(-1, feature_count)
        y = target[:, indexes].ravel()
        dataset = lgb.Dataset(x, label=y, feature_name=base.FEATURES,
                              categorical_feature=base.CATEGORICAL)
        model = lgb.train(configuration, dataset, num_boost_round=base.CONFIG["boost_rounds"])
        values = model.predict(future[:, indexes, :].reshape(-1, feature_count),
                               num_threads=configuration["num_threads"])
        result[:, indexes] = values.reshape(base.HORIZON, len(indexes))
        groups.append({"store": name[0], "department": name[1], "series": len(indexes),
                       "training_rows": y.size, "trees": model.num_trees()})
    assert len(groups) == 70 and sum(group["training_rows"] for group in groups) == target.size
    assert np.isfinite(result).all() and (result >= 0).all()
    return result, groups


def verify_inputs(archive, workspace, outputs):
    refs = base.read_json(outputs / "M5-Kaggle-late-results.json")
    receipt = next(row for row in refs["submissions"] if row["candidate"] == "direct")
    path = outputs / receipt["file_name"]
    assert receipt["kaggle_private_wrmsse"] == "0.63721" and base.digest(path) == receipt["submission_sha256"]
    config = base.environment(archive)
    dev = base.read_json(workspace / "round02/baseline.json")
    assert dev["round01_environment"] == config
    r3 = base.read_json(workspace / "round03/confirmation_prediction_lock.json")
    r4 = base.read_json(workspace / "round04/confirmation_lock.json")
    pointers = {
        "round02/baseline_predictions.npz": dev["prediction_sha256"],
        "round03/confirmation_predictions.npz": r3["prediction_sha256"],
        "round04/confirmation_predictions.npz": r4["prediction_sha256"],
    }
    for file, expected in pointers.items():
        assert base.digest(workspace / file) == expected
    return {
        "environment": config, "source_predictions": pointers, "official_baseline": receipt,
        "code_sha256": base.digest(Path(__file__)), "question_sha256": base.digest(QUESTION_PATH),
        "split_sha256": base.digest(ROOT / "cross_year_question.json"),
    }


def direct_prediction(workspace, origin, inputs):
    if origin == 1213:
        with np.load(workspace / "round04/confirmation_predictions.npz") as forecasts:
            prediction = forecasts["A"]
        expected = base.read_json(workspace / "round04/confirmation.json")["result"]["scores"]["A"]["wrmsse"]
        return prediction, expected
    if origin == 1549:
        with np.load(workspace / "round03/confirmation_predictions.npz") as forecasts:
            prediction = forecasts["A"]
        expected = base.read_json(workspace / "round03/confirmation.json")["result"]["scores"]["A"]["wrmsse"]
        return prediction, expected
    if origin in (1857, 1885, 1913):
        with np.load(workspace / "round02/baseline_predictions.npz") as forecasts:
            prediction = forecasts[f"d_{origin}"]
        dev = base.read_json(workspace / "round02/baseline.json")
        expected = next(row["scores"]["wrmsse"] for row in dev["windows"] if row["origin"] == origin)
        return prediction, expected
    return base.fit_arm(*inputs, [slice(None)])[0], None


def compare(archive, data, workspace, origin, choices):
    inputs = base.get_features(data, origin)
    a, known_score = direct_prediction(workspace, origin, inputs)
    start = perf_counter()
    b, buckets = fit_grouped(*inputs, data.panel)
    elapsed = perf_counter() - start
    all_forecasts = {"store_department": b, "equal_mix": (a + b) / 2}
    point = {"A": a, **{name: all_forecasts[name] for name in choices}}
    score = history.score(archive, data, origin, point)
    if known_score is not None:
        assert abs(known_score - score["scores"]["A"]["wrmsse"]) < 1e-10
    score.update({"training_origins": base.training_origins(origin), "groups": buckets,
                  "grouped_runtime_seconds": elapsed, "baseline_from_cache": known_score is not None})
    return score, point


def window(archive, workspace, outputs, run, origin):
    if origin not in DEVELOPMENT:
        raise ValueError("Window must be registered for development")
    path = run / f"d_{origin}.json"
    if path.exists():
        raise ValueError("Window already recorded")
    stamps = verify_inputs(archive, workspace, outputs)
    data = base.Data(archive)
    score, points = compare(archive, data, workspace, origin, CHOICES)
    saved = run / f"d_{origin}_predictions.npz"
    np.savez_compressed(saved, **points)
    base.write_json(path, {"stamps": stamps, "assessment": score, "predictions_sha256": base.digest(saved)})
    print(origin, {key: round(item["wrmsse"], 8) for key, item in score["scores"].items()},
          f"fit {score['grouped_runtime_seconds']:.1f}s", flush=True)


def load_rows(run, origins, stamps):
    rows = []
    for origin in origins:
        saved = base.read_json(run / f"d_{origin}.json")
        assert saved["stamps"] == stamps
        assert saved["predictions_sha256"] == base.digest(run / f"d_{origin}_predictions.npz")
        rows.append(saved["assessment"])
    return rows


def improvement(row, name):
    return row["scores"]["A"]["wrmsse"] - row["scores"][name]["wrmsse"]


def middle_improvement(row, name):
    a = row["scores"]["A"]["by_level"]
    b = row["scores"][name]["by_level"]
    return float(np.mean([a[level] - b[level] for level in list(a)[3:9]]))


def pilot(archive, workspace, outputs, run):
    stamps = verify_inputs(archive, workspace, outputs)
    rows = load_rows(run, QUESTION["pilot_origins"], stamps)
    summary = {}
    for name in CHOICES:
        gains = [improvement(w, name) for w in rows]
        middle = [middle_improvement(w, name) for w in rows]
        average = float(np.mean(gains))
        middle_avg = float(np.mean(middle))
        advance = (average >= QUESTION["minimum_pilot_gain"] and middle_avg > 0
                   and min(gains) >= -QUESTION["maximum_pilot_window_loss"])
        summary[name] = {"gains": gains, "mean_gain": average, "middle_gains": middle,
                         "middle_mean_gain": middle_avg, "advance": advance}
    prospect = [name for name in CHOICES if summary[name]["advance"]]
    base.write_json(run / "pilot.json", {"origins": QUESTION["pilot_origins"], "stamps": stamps,
                                        "windows": rows, "summary": summary, "advance": prospect})
    print(summary, flush=True)


def decide(archive, workspace, outputs, run):
    source = base.read_json(run / "pilot.json")
    if not source["advance"]:
        raise ValueError("Pilot gate did not pass")
    stamps = verify_inputs(archive, workspace, outputs)
    assert source["stamps"] == stamps
    rows = load_rows(run, DEVELOPMENT, stamps)
    summaries = {}
    for name in source["advance"]:
        gains = {year: float(np.mean([improvement(row, name) for row in rows if row["origin"] in origins]))
                 for year, origins in SPLIT["development_origins_by_year"].items()}
        average = float(np.mean(list(gains.values())))
        advances = (average >= SPLIT["minimum_year_macro_gain"]
                    and sum(x > 0 for x in gains.values()) >= SPLIT["minimum_improved_years"]
                    and min(gains.values()) >= -SPLIT["maximum_year_mean_loss"])
        summaries[name] = {"year_gains": gains, "macro_gain": average, "advances": advances}
    eligible = [name for name in source["advance"] if summaries[name]["advances"]]
    winner = max(eligible, key=lambda name: summaries[name]["macro_gain"], default=None)
    base.write_json(run / "cross_year.json", {
        "selected": winner, "summaries": summaries, "windows": rows, "stamps": stamps,
    })
    print(summaries, "selected", winner, flush=True)


def confirm(archive, workspace, outputs, run):
    selected_file = run / "cross_year.json"
    selection = base.read_json(selected_file)
    winner = selection["selected"]
    if winner is None:
        raise ValueError("No candidate passed the cross-year gate")
    assert selection["stamps"] == verify_inputs(archive, workspace, outputs)
    data = base.Data(archive)
    origin = SPLIT["confirmation_origin"]
    inputs = base.get_features(data, origin)
    a = base.fit_arm(*inputs, [slice(None)])[0]
    b, _ = fit_grouped(*inputs, data.panel)
    point = b if winner == "store_department" else (a + b) / 2
    pred_file = run / "confirmation_predictions.npz"
    np.savez_compressed(pred_file, A=a, **{winner: point})
    lock = run / "confirmation_lock.json"
    base.write_json(lock, {"selection_sha256": base.digest(selected_file),
                           "predictions_sha256": base.digest(pred_file), "candidate": winner})
    result = history.score(archive, data, origin, {"A": a, winner: point})
    gain = improvement(result, winner)
    base.write_json(run / "confirmation.json", {"winner": winner, "gain": gain,
        "promote": gain >= SPLIT["minimum_confirmation_gain"], "assessment": result,
        "lock_sha256": base.digest(lock)})
    print("Confirmation", gain, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["window", "pilot", "decide", "confirm"])
    parser.add_argument("--origin", type=int)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "store-department")
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    shared = (args.archive, args.workspace, args.outputs, args.out_dir)
    if args.phase == "window":
        window(*shared, args.origin)
    else:
        {"pilot": pilot, "decide": decide, "confirm": confirm}[args.phase](*shared)


if __name__ == "__main__":
    main()
