"""Direct-model comparison with cross-year development and a locked confirmation."""

import argparse
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import lightgbm as lgb
import numpy as np
import pandas as pd

import run_experiment as base
from score_round02_confirmation import scoring_support


ROOT = Path(__file__).resolve().parent
PROTOCOL_FILE = ROOT / "round04_protocol.json"
PROTOCOL = base.read_json(PROTOCOL_FILE)
HORIZON = base.HORIZON


def seasonal_origins(origin):
    return [origin - 392, origin - 364, *base.training_origins(origin)[2:]]


def seasonal_inputs(data, origin):
    snapshots = seasonal_origins(origin)
    assert len(snapshots) == len(base.training_origins(origin)) == 6
    series = len(data.panel)
    features = np.empty((len(snapshots), HORIZON, series, len(base.FEATURES)), dtype=np.float32)
    target = np.empty((len(snapshots), HORIZON, series), dtype=np.int32)
    for index, snapshot in enumerate(snapshots):
        assert snapshot + HORIZON <= origin
        data.features(snapshot, features[index])
        target[index] = data.history[snapshot:snapshot + HORIZON]
    future = np.empty(features.shape[1:], dtype=np.float32)
    data.features(origin, future)
    return features.reshape(-1, series, len(base.FEATURES)), target.reshape(-1, series), future


def snapshot_weights(data, origin):
    past = data.history[:origin]
    prices = data.prices(slice(origin - 28, origin))
    if np.any((past[-28:] > 0) & ~np.isfinite(prices)):
        raise ValueError("A positive historical sale has no observed price")
    revenue = (past[-28:] * np.nan_to_num(prices)).sum(axis=0)
    first = (past > 0).argmax(axis=0)
    observations = len(past) - 1 - first
    diffs = np.diff(past, axis=0)
    sum_squared = np.einsum("ij,ij->j", diffs, diffs, dtype=np.float64)
    first_units = past[first, np.arange(past.shape[1])].astype(np.float64)
    sum_squared -= np.where(first > 0, first_units ** 2, 0)
    valid = (revenue > 0) & (observations > 0) & (sum_squared > 0)
    low, high = PROTOCOL["weight_bounds_before_mean_normalizing"]
    raw = revenue[valid] * np.sqrt(observations[valid] / sum_squared[valid])
    relative = raw / np.median(raw)
    assert np.isfinite(relative).all() and relative.size > 0
    weights = np.full(past.shape[1], 1.0)
    weights[revenue == 0] = low
    weights[valid] = np.clip(relative, low, high)
    weights /= weights.mean()
    return weights, {
        "origin": origin,
        "zero_revenue_series": int((revenue == 0).sum()),
        "positive_revenue_undefined_scale": int(((revenue > 0) & ~valid).sum()),
        "valid_series_clipped_low": int((relative < low).sum()),
        "valid_series_clipped_high": int((relative > high).sum()),
        "mean_normalized_weight": float(weights.mean()),
    }


def fit_seasonal(data, origin):
    x, y, future = seasonal_inputs(data, origin)
    training_sales = [int(values.sum()) for values in y.reshape(6, HORIZON, y.shape[1])]
    pred, timing = base.fit_arm(x, y, future, [slice(None)])
    return pred, {"timing": timing, "origins": seasonal_origins(origin),
                  "units_by_training_window": training_sales, "training_rows": int(y.size)}


def fit_weighted(data, origin, inputs=None):
    x, y, future = base.get_features(data, origin) if inputs is None else inputs
    weights = np.empty(y.shape, dtype=np.float64)
    evidence = []
    origins = base.training_origins(origin)
    for index, snapshot in enumerate(origins):
        panel, stats = snapshot_weights(data, snapshot)
        weights[index * HORIZON:(index + 1) * HORIZON] = panel
        evidence.append(stats)
    start = perf_counter()
    dataset = lgb.Dataset(x.reshape(-1, x.shape[-1]), label=y.ravel(), weight=weights.ravel(),
                          feature_name=base.FEATURES, categorical_feature=base.CATEGORICAL)
    model = lgb.train(base.CONFIG["lightgbm"], dataset, num_boost_round=base.CONFIG["boost_rounds"])
    fit_time = perf_counter() - start
    start = perf_counter()
    prediction = model.predict(future.reshape(-1, future.shape[-1]),
                               num_threads=base.CONFIG["lightgbm"]["num_threads"])
    return prediction.reshape(future.shape[:2]), {
        "timing": {"fit_seconds": fit_time, "predict_seconds": perf_counter() - start},
        "origins": origins, "training_rows": int(y.size), "weight_statistics": evidence,
        "units_by_training_window": [int(values.sum()) for values in y.reshape(6, HORIZON, y.shape[1])],
    }


def weights_leakage_check(data, snapshot):
    before, _ = snapshot_weights(data, snapshot)
    saved = data.history[snapshot:].copy()
    try:
        data.history[snapshot:] = 1000000
        after, _ = snapshot_weights(data, snapshot)
        np.testing.assert_array_equal(before, after)
    finally:
        data.history[snapshot:] = saved


def score(archive, data, origin, predictions):
    exclusions, weight_error = [], None
    if origin == PROTOCOL["confirmation_origin"]:
        prepared, exclusions, _, _ = scoring_support(data, origin)
    else:
        reference = None
        if origin == 1913:
            with ZipFile(archive) as bundle, bundle.open("weights_validation.csv") as source:
                reference = pd.read_csv(source)
        prepared, error = data.metrics.prepare(data.history[:origin], data.prices(slice(origin - 28, origin)),
                                               reference)
        if reference is not None:
            weight_error = error
    truth = data.history[origin:origin + HORIZON]
    outcomes = {}
    for name, point in predictions.items():
        assert point.shape == truth.shape and np.isfinite(point).all() and (point >= 0).all()
        score = data.metrics.evaluate(prepared, truth, point)
        score["unit_bias"] = float(point.sum() / truth.sum() - 1.0)
        score["weeks"] = []
        for i in range(0, HORIZON, 7):
            actual_week, predicted_week = truth[i:i + 7], point[i:i + 7]
            score["weeks"].append({
                "wrmsse": data.metrics.evaluate(prepared, actual_week, predicted_week)["wrmsse"],
                "unit_bias": float(predicted_week.sum() / actual_week.sum() - 1),
            })
        outcomes[name] = score
    return {"origin": origin, "dates": data.dates(origin), "scores": outcomes,
            "excluded_undefined_scale": exclusions, "max_official_weight_error": weight_error}


def verify_sources(archive, workspace):
    signature = base.environment(archive)
    round02 = workspace / "round02"
    round03 = workspace / "round03"
    previous = base.read_json(round02 / "baseline.json")
    confirm = base.read_json(round03 / "confirmation.json")
    lock = round03 / "confirmation_prediction_lock.json"
    assert signature == previous["round01_environment"]
    assert confirm["result"]["origin"] == PROTOCOL["stress_origin"]
    assert confirm["prediction_lock_sha256"] == base.digest(lock)
    dev_hash = base.digest(round02 / "baseline_predictions.npz")
    stress_hash = base.digest(round03 / "confirmation_predictions.npz")
    assert previous["prediction_sha256"] == dev_hash
    assert base.read_json(lock)["prediction_sha256"] == stress_hash
    return previous, confirm, {
        "round01_environment": signature,
        "round02_audit_sha256": base.digest(round02 / "baseline.json"),
        "round02_predictions_sha256": dev_hash,
        "round03_confirmation_sha256": base.digest(round03 / "confirmation.json"),
        "round03_prediction_lock_sha256": base.digest(lock),
        "round03_confirmation_predictions_sha256": stress_hash,
        "protocol_sha256": base.digest(PROTOCOL_FILE),
        "round04_code_sha256": base.digest(Path(__file__)),
        "confirmation_scorer_sha256": base.digest(ROOT / "score_round02_confirmation.py"),
    }


def choose(windows):
    policy = PROTOCOL["selection"]
    stress_index = next(i for i, w in enumerate(windows) if w["origin"] == PROTOCOL["stress_origin"])
    summary = {}
    for treatment in policy["tie_order"]:
        gains = [w["scores"]["A"]["wrmsse"] - w["scores"][treatment]["wrmsse"] for w in windows]
        mean = float(np.mean(gains))
        wins = sum(g > 0 for g in gains)
        stress_gain = gains[stress_index]
        passes = (mean >= policy["minimum_mean_gain"] and wins >= policy["minimum_winning_windows"]
                  and stress_gain >= -policy["maximum_stress_window_loss"])
        summary[treatment] = {"gains": gains, "mean_gain": mean, "wins": wins,
                              "stress_gain": stress_gain, "passes": passes}
    eligible = [candidate for candidate in policy["tie_order"] if summary[candidate]["passes"]]
    return max(eligible, key=lambda name: summary[name]["mean_gain"], default=None), summary


def develop(archive, workspace, output):
    report = output / "development.json"
    if report.exists():
        raise ValueError("Development already scored")
    prev, stress, signature = verify_sources(archive, workspace)
    references = {w["origin"]: w["scores"]["wrmsse"] for w in prev["windows"]}
    references[PROTOCOL["stress_origin"]] = stress["result"]["scores"]["A"]["wrmsse"]
    data = base.Data(archive)
    assert data.dates(PROTOCOL["confirmation_origin"]) == tuple(PROTOCOL["confirmation_dates"])
    weights_leakage_check(data, base.training_origins(PROTOCOL["stress_origin"])[0])
    windows, payload = [], {}
    with (np.load(workspace / "round02" / "baseline_predictions.npz") as previous,
          np.load(workspace / "round03" / "confirmation_predictions.npz") as stress_predictions):
        for origin in PROTOCOL["development_origins"]:
            a = stress_predictions["A"] if origin == PROTOCOL["stress_origin"] else previous[f"d_{origin}"]
            print(f"d_{origin}: starting two direct-model fits", flush=True)
            seasonal, seasonal_details = fit_seasonal(data, origin)
            weighted, weighted_details = fit_weighted(data, origin)
            assert seasonal_details["training_rows"] == weighted_details["training_rows"]
            result = score(archive, data, origin, {"A": a, "seasonal": seasonal, "weighted": weighted})
            assert abs(result["scores"]["A"]["wrmsse"] - references[origin]) < 1e-10
            result["training"] = {"seasonal": seasonal_details, "weighted": weighted_details}
            windows.append(result)
            payload[f"d_{origin}_seasonal"] = seasonal
            payload[f"d_{origin}_weighted"] = weighted
            print(" | ".join(f"{name} {entry['wrmsse']:.6f}" for name, entry in result["scores"].items()),
                  flush=True)
    predictions = output / "development_predictions.npz"
    np.savez_compressed(predictions, **payload)
    selected, summary = choose(windows)
    base.write_json(report, {
        "source_signature": signature, "windows": windows, "decision": summary, "selected": selected,
        "predictions_sha256": base.digest(predictions), "weight_future_sales_perturbation_passed": True,
    })
    print(f"Selected: {selected}", flush=True)


def confirm(archive, workspace, output):
    path = output / "confirmation.json"
    if path.exists():
        raise ValueError("Confirmation already recorded")
    report = output / "development.json"
    dev = base.read_json(report)
    _, _, signature = verify_sources(archive, workspace)
    assert dev["source_signature"] == signature
    assert dev["predictions_sha256"] == base.digest(output / "development_predictions.npz")
    if dev["selected"] is None:
        base.write_json(path, {"status": "no_eligible_candidate", "development_sha256": base.digest(report),
                               "promote": False})
        print("No candidate met the cross-year development rules", flush=True)
        return
    origin = PROTOCOL["confirmation_origin"]
    data = base.Data(archive)
    selected = dev["selected"]
    x, y, future = base.get_features(data, origin)
    a, _ = base.fit_arm(x, y, future, [slice(None)])
    if selected == "weighted":
        changed, _ = fit_weighted(data, origin, (x, y, future))
    else:
        del x, y, future
        changed, _ = fit_seasonal(data, origin)
    predictions = {"A": a, selected: changed}
    saved = output / "confirmation_predictions.npz"
    np.savez_compressed(saved, **predictions)
    freeze = output / "confirmation_lock.json"
    base.write_json(freeze, {"development_sha256": base.digest(report), "prediction_sha256": base.digest(saved),
                             "candidate": selected})
    result = score(archive, data, origin, predictions)
    gain = result["scores"]["A"]["wrmsse"] - result["scores"][selected]["wrmsse"]
    base.write_json(path, {
        "status": "scored", "prediction_lock_sha256": base.digest(freeze),
        "result": result, "gain": gain,
        "promote": gain > PROTOCOL["selection"]["confirmation_minimum_gain_exclusive"],
    })
    print(f"d_{origin} confirmation gain: {gain:+.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["develop", "confirm"])
    parser.add_argument("--archive", type=Path, default=ROOT / "data" / "m5.zip")
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "round04")
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    phases = {"develop": develop, "confirm": confirm}
    phases[args.phase](args.archive, args.workspace, args.run_dir)


if __name__ == "__main__":
    main()
