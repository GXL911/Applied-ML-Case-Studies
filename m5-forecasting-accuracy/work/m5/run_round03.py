"""Compare two independently implemented changes to the fixed-origin M5 baseline."""

import argparse
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import lightgbm as lgb
import numpy as np
import pandas as pd

import run_experiment as base


ROOT = Path(__file__).resolve().parent
PROTOCOL_PATH = ROOT / "round03_protocol.json"
PROTOCOL = base.read_json(PROTOCOL_PATH)
HORIZON = base.HORIZON
ROLLING_NAMES = ["last_1", "last_7", "sales_mean_7", "sales_mean_28"]
ROLLING_COLS = [base.FEATURES.index(name) for name in ROLLING_NAMES]
PEER_NAMES = ["other_stores_item_mean_7", "other_stores_item_mean_28"]
ITEM = "Item"
BOTTOM = "Store × item"


def rolling_history(past):
    """Training and inference share the same rolling feature definitions."""
    return np.column_stack([
        past[-1], past[-7], past[-7:].mean(axis=0), past[-28:].mean(axis=0),
    ])


def peer_columns(history, item_codes):
    """Average the other stores' sales for each item, excluding the local store."""
    peer_count = np.bincount(item_codes)[item_codes] - 1
    means = []
    for days in (7, 28):
        own_mean = history[-days:].mean(axis=0)
        total = np.bincount(item_codes, weights=own_mean)[item_codes]
        means.append(np.divide(total - own_mean, peer_count,
                               out=np.full(len(item_codes), np.nan), where=peer_count > 0))
    return np.column_stack(means)


def recursive_rollout(model, fixed_future, origin_history):
    """Run the model against a history containing only observations to the cutoff."""
    history = np.empty((2 * HORIZON, fixed_future.shape[1]), dtype=np.float64)
    history[:HORIZON] = origin_history[-HORIZON:]
    day_two_lag = None
    for offset, fixed_day in enumerate(fixed_future):
        end = HORIZON + offset
        features = fixed_day.copy()
        features[:, ROLLING_COLS] = rolling_history(history[:end])
        if offset == 1:
            day_two_lag = features[:, ROLLING_COLS[0]].astype(np.float64)
        prediction = model.predict(features, num_threads=base.CONFIG["lightgbm"]["num_threads"])
        if not np.isfinite(prediction).all() or (prediction < 0).any():
            raise ValueError("Invalid recursive prediction")
        history[end] = prediction
    return history[HORIZON:], day_two_lag


def train(features, target, names):
    start = perf_counter()
    dataset = lgb.Dataset(features.reshape(-1, len(names)), label=target.ravel(),
                          feature_name=names, categorical_feature=base.CATEGORICAL)
    model = lgb.train(base.CONFIG["lightgbm"], dataset, num_boost_round=base.CONFIG["boost_rounds"])
    return model, perf_counter() - start


def fit_recursive(data, origin, features, target, fixed_future):
    changed = features.copy()
    for index, snapshot in enumerate(base.training_origins(origin)):
        for step in range(HORIZON):
            end = snapshot + step
            assert end < origin
            changed[index * HORIZON + step][:, ROLLING_COLS] = rolling_history(data.history[end - 28:end])
    model, fit_time = train(changed, target, base.FEATURES)
    del changed
    start = perf_counter()
    prediction, day_two_lag = recursive_rollout(model, fixed_future, data.history[:origin])
    np.testing.assert_array_equal(day_two_lag, prediction[0].astype(np.float32))
    timing = {"fit_seconds": fit_time, "predict_seconds": perf_counter() - start}
    return prediction, day_two_lag, model, timing


def fit_peers(data, origin, features, target, fixed_future):
    item_codes = data.category_codes[:, 0]
    expanded = np.empty((*features.shape[:2], features.shape[-1] + len(PEER_NAMES)), dtype=np.float32)
    expanded[:, :, :features.shape[-1]] = features
    for index, snapshot in enumerate(base.training_origins(origin)):
        expanded[index * HORIZON:(index + 1) * HORIZON, :, features.shape[-1]:] = peer_columns(
            data.history[:snapshot], item_codes,
        )
    model, fit_time = train(expanded, target, [*base.FEATURES, *PEER_NAMES])
    del expanded
    start = perf_counter()
    future = np.empty((*fixed_future.shape[:2], fixed_future.shape[-1] + len(PEER_NAMES)), dtype=np.float32)
    future[:, :, :fixed_future.shape[-1]] = fixed_future
    future[:, :, fixed_future.shape[-1]:] = peer_columns(data.history[:origin], item_codes)
    prediction = model.predict(future.reshape(-1, future.shape[-1]),
                               num_threads=base.CONFIG["lightgbm"]["num_threads"])
    return prediction.reshape(fixed_future.shape[:2]), {
        "fit_seconds": fit_time, "predict_seconds": perf_counter() - start,
    }


def perturb_future_sales(data, origin, original_future, model, original_prediction):
    saved = data.history[origin:].copy()
    before_peer = peer_columns(data.history[:origin], data.category_codes[:, 0])
    try:
        data.history[origin:] = 1_000_000
        changed = np.empty_like(original_future)
        data.features(origin, changed)
        np.testing.assert_array_equal(changed, original_future)
        new_prediction, _ = recursive_rollout(model, changed, data.history[:origin])
        np.testing.assert_array_equal(new_prediction, original_prediction)
        np.testing.assert_array_equal(peer_columns(data.history[:origin], data.category_codes[:, 0]), before_peer)
    finally:
        data.history[origin:] = saved


def trace_one(data, origin, future, predictions, day_two_lag):
    panel = data.panel
    select = (panel.item_id == "HOUSEHOLD_2_366") & (panel.store_id == "CA_1")
    position = int(np.flatnonzero(select)[0])
    peer = peer_columns(data.history[:origin], data.category_codes[:, 0])[position]
    return {
        "item": str(panel.item_id.iloc[position]), "store": str(panel.store_id.iloc[position]),
        "origin_day": origin, "origin_date": str(data.calendar.date.iloc[origin - 1]),
        "dates": data.dates(origin),
        "A_day_1_and_2": predictions["A"][:2, position].tolist(),
        "R_day_1_and_2": predictions["R"][:2, position].tolist(),
        "S_day_1_and_2": predictions["S"][:2, position].tolist(),
        "A_last_sale_quantity_feature_day_2": float(future[1, position, ROLLING_COLS[0]]),
        "R_last_sale_quantity_feature_day_2": float(day_two_lag[position]),
        "peer_mean_7_and_28": peer.tolist(),
    }


def score(archive, data, origin, predictions):
    official = None
    if origin == 1913:
        with ZipFile(archive) as bundle, bundle.open("weights_validation.csv") as handle:
            official = pd.read_csv(handle)
    metrics, max_weight_error = data.metrics.prepare(
        data.history[:origin], data.prices(slice(origin - 28, origin)), official,
    )
    truth = data.history[origin:origin + HORIZON]
    output = {}
    for name, point in predictions.items():
        assert point.shape == truth.shape and np.isfinite(point).all() and (point >= 0).all()
        scored = data.metrics.evaluate(metrics, truth, point)
        scored["weeks"] = [data.metrics.evaluate(metrics, truth[start:start + 7], point[start:start + 7])["wrmsse"]
                           for start in range(0, HORIZON, 7)]
        output[name] = scored
    return {"origin": origin, "dates": data.dates(origin), "scores": output,
            "max_official_weight_error": max_weight_error if official is not None else None}


def sources(archive, baseline_dir):
    signature = base.environment(archive)
    audit = base.read_json(baseline_dir / "baseline.json")
    assert audit["round01_environment"] == signature
    path = baseline_dir / "baseline_predictions.npz"
    prediction_hash = base.digest(path)
    assert audit["prediction_sha256"] == prediction_hash
    return audit, {
        "round01_environment": signature, "baseline_audit_sha256": base.digest(baseline_dir / "baseline.json"),
        "baseline_prediction_sha256": prediction_hash, "protocol_sha256": base.digest(PROTOCOL_PATH),
        "round03_code_sha256": base.digest(Path(__file__)),
    }


def decision(windows):
    policy = PROTOCOL["selection"]
    by_arm = {}
    for name in policy["tie_order"]:
        gains = [w["scores"]["A"]["wrmsse"] - w["scores"][name]["wrmsse"] for w in windows]
        mean = float(np.mean(gains))
        wins = sum(gain > 0 for gain in gains)
        by_arm[name] = {"gains": gains, "mean_gain": mean, "wins": wins,
                        "passes": mean >= policy["minimum_mean_wrmsse_gain"]
                        and wins >= policy["minimum_winning_windows"]}
    eligible = [name for name in policy["tie_order"] if by_arm[name]["passes"]]
    selected = max(eligible, key=lambda name: by_arm[name]["mean_gain"], default=None)
    return selected, by_arm


def develop(archive, baseline_dir, destination):
    output = destination / "development.json"
    if output.exists():
        raise ValueError("Development already scored")
    audit, hashes = sources(archive, baseline_dir)
    data = base.Data(archive)
    assert data.dates(PROTOCOL["confirmation_origin"]) == tuple(PROTOCOL["confirmation_dates"])
    windows, to_save = [], {}
    teaching_trace = None
    perturbation_checked = False
    with np.load(baseline_dir / "baseline_predictions.npz") as cached:
        for expected, previous in zip(PROTOCOL["development_origins"], audit["windows"], strict=True):
            origin = previous["origin"]
            assert expected == origin
            x, y, fixed = base.get_features(data, origin)
            r, lag, model, r_time = fit_recursive(data, origin, x, y, fixed)
            s, s_time = fit_peers(data, origin, x, y, fixed)
            a = cached[f"d_{origin}"]
            candidates = {"A": a, "R": r, "A+R": (a + r) / 2, "S": s}
            if not perturbation_checked:
                perturb_future_sales(data, origin, fixed, model, r)
                teaching_trace = trace_one(data, origin, fixed, candidates, lag)
                perturbation_checked = True
            del x, y, model
            result = score(archive, data, origin, candidates)
            assert abs(result["scores"]["A"]["wrmsse"] - previous["scores"]["wrmsse"]) < 1e-10
            result["timing"] = {"R": r_time, "S": s_time}
            windows.append(result)
            for name, point in candidates.items():
                if name in ("R", "S"):
                    to_save[f"d_{origin}_{name}"] = point
            print(f"d_{origin}: " + " | ".join(f"{name} {value['wrmsse']:.6f}"
                  for name, value in result["scores"].items()), flush=True)
    predictions_path = destination / "development_predictions.npz"
    np.savez_compressed(predictions_path, **to_save)
    selected, gains = decision(windows)
    base.write_json(output, {
        "source_hashes": hashes, "development_prediction_sha256": base.digest(predictions_path),
        "windows": windows, "selection": gains, "selected": selected,
        "rollout_future_sales_perturbation_passed": perturbation_checked, "walkthrough": teaching_trace,
    })
    print(f"Development selection: {selected}", flush=True)


def confirm(archive, baseline_dir, destination):
    output = destination / "confirmation.json"
    if output.exists():
        raise ValueError("Confirmation already recorded")
    development_path = destination / "development.json"
    dev = base.read_json(development_path)
    _, hashes = sources(archive, baseline_dir)
    assert dev["source_hashes"] == hashes
    assert base.digest(destination / "development_predictions.npz") == dev["development_prediction_sha256"]
    selected = dev["selected"]
    if selected is None:
        base.write_json(output, {
            "development_sha256": base.digest(development_path), "status": "no_eligible_candidate",
            "promote": False,
        })
        print("No candidate met the development gate")
        return
    origin = PROTOCOL["confirmation_origin"]
    data = base.Data(archive)
    x, y, fixed = base.get_features(data, origin)
    a, _ = base.fit_arm(x, y, fixed, [slice(None)])
    if selected == "S":
        changed, _ = fit_peers(data, origin, x, y, fixed)
    else:
        r, _, _, _ = fit_recursive(data, origin, x, y, fixed)
        changed = r if selected == "R" else (a + r) / 2
    predicted = {"A": a, selected: changed}
    path = destination / "confirmation_predictions.npz"
    np.savez_compressed(path, **predicted)
    lock_path = destination / "confirmation_prediction_lock.json"
    base.write_json(lock_path, {"development_sha256": base.digest(development_path),
                               "prediction_sha256": base.digest(path), "selected": selected})
    result = score(archive, data, origin, predicted)
    gain = result["scores"]["A"]["wrmsse"] - result["scores"][selected]["wrmsse"]
    base.write_json(output, {
        "prediction_lock_sha256": base.digest(lock_path), "status": "scored", "result": result,
        "gain": gain, "selected": selected,
        "promote": gain > PROTOCOL["selection"]["minimum_confirmation_gain_exclusive"],
    })
    print(f"d_{origin} {selected} confirmation gain: {gain:+.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("develop", "confirm"))
    parser.add_argument("--archive", type=Path, default=ROOT / "data" / "m5.zip")
    parser.add_argument("--baseline-dir", type=Path, default=ROOT / "round02")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "round03")
    args = parser.parse_args()
    args.run_dir.mkdir(exist_ok=True, parents=True)
    phase = develop if args.phase == "develop" else confirm
    phase(args.archive, args.baseline_dir, args.run_dir)


if __name__ == "__main__":
    main()
