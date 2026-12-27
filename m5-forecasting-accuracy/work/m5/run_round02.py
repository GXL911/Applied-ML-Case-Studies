"""Run the M5 baseline audit, one-feature ablation and historical confirmation."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd

import run_experiment as first


HERE = Path(__file__).resolve().parent
PROTOCOL_PATH = HERE / "round02_protocol.json"
PROTOCOL = first.read_json(PROTOCOL_PATH)
HORIZON = first.HORIZON
GROUPS = ["price_gap", "0", "1-7", "8-14", "15-21", "22-28"]
CANDIDATES = {
    "days_since_nonzero": "Days since the last observed positive unit sale; missing when no positive sale is observed.",
    "recent_level_change": "log1p(mean sales over the last 7 days) minus log1p(mean sales over the preceding 21 days).",
}


def group_state(data, origin):
    recent = data.history[origin - 28:origin]
    price = data.prices(slice(origin - 28, origin))
    nonzero_days = (recent > 0).sum(axis=0)
    frequency = np.searchsorted([0, 7, 14, 21, 28], nonzero_days, side="left") + 1
    frequency[~np.isfinite(price).all(axis=0)] = 0
    revenue = np.sum(recent * np.nan_to_num(price), axis=0)
    weight = revenue / revenue.sum()
    trend = level_change(recent)
    return frequency, weight, trend


def level_change(recent):
    return np.log1p(recent[-7:].mean(axis=0)) - np.log1p(recent[:-7].mean(axis=0))


def bottom_contribution(prepared, truth, prediction):
    _, aggregation, multiplier = prepared[-1]
    assert np.all(np.diff(aggregation.indptr) == 1)
    active = aggregation.indices
    errors = prediction - truth
    terms = np.zeros(truth.shape[1])
    terms[active] = multiplier * np.sqrt(np.mean(errors[:, active] ** 2, axis=0))
    return terms


def group_record(mask, weight, terms, truth, prediction):
    actual_units = int(truth[:, mask].sum())
    forecast_units = float(prediction[:, mask].sum())
    return {
        "series": int(mask.sum()),
        "actual_units": actual_units,
        "forecast_units": forecast_units,
        "bias_units": forecast_units - actual_units,
        "relative_bias": (forecast_units / actual_units - 1) if actual_units else None,
        "weight_share": float(weight[mask].sum()),
        "layer12_error": float(terms[mask].sum()),
        "layer12_error_share": float(terms[mask].sum() / terms.sum()),
    }


def diagnose(data, origin, prepared, truth, prediction):
    frequency, weight, trend = group_state(data, origin)
    terms = bottom_contribution(prepared, truth, prediction)
    groups = {
        group: group_record(frequency == index, weight, terms, truth, prediction)
        for index, group in enumerate(GROUPS)
    }
    assert sum(r["series"] for r in groups.values()) == len(weight)
    assert np.isclose(sum(r["weight_share"] for r in groups.values()), 1)
    assert np.isclose(sum(r["layer12_error"] for r in groups.values()), terms.sum())
    threshold = np.log(1.2)
    trends = {"falling": trend < -threshold, "stable": np.abs(trend) <= threshold,
              "rising": trend > threshold}
    by_trend = {
        group: {name: group_record((frequency == index) & mask, weight, terms, truth, prediction)
                for name, mask in trends.items()}
        for index, group in enumerate(GROUPS)
    }
    return groups, by_trend


def price_value(value):
    return float(value) if np.isfinite(value) else None


def walkthrough(data, origin, prediction):
    frequency, weight, _ = group_state(data, origin)
    series = len(data.panel)
    future_prices = data.prices(slice(origin, origin + HORIZON))
    price_changed = (future_prices[1:] != future_prices[:-1]).any(axis=0)
    prior = data.history[origin - 28:origin]
    sales_days = (prior > 0).sum(axis=0)
    item_codes = data.category_codes[:, 0]
    pair = None
    for sparse in np.flatnonzero((frequency == 2) & price_changed & (prior[-1] == 0)):
        regular = np.flatnonzero((item_codes == item_codes[sparse]) & (frequency == 5))
        if regular.size:
            pair = [int(sparse), int(regular[0])]
            break
    if pair is None:
        raise ValueError("No series pair satisfies the registered walkthrough criteria")
    assert max(pair) < series
    item_mask = item_codes == item_codes[pair[0]]
    target = data.history[origin:origin + HORIZON]
    _, _, aggregate_window = data.metrics.levels[9]
    item_group = int((aggregate_window @ item_mask).argmax())
    prepared, _ = data.metrics.prepare(data.history[:origin], data.prices(slice(origin - 28, origin)))
    leaf_terms = bottom_contribution(prepared, target, prediction)
    _, item_active_aggregation, item_multiplier = prepared[9]
    sparse_positions = np.flatnonzero(item_active_aggregation[:, pair[0]].toarray().ravel())
    assert len(sparse_positions) == 1 and np.isclose(aggregate_window[item_group].sum(), item_mask.sum())
    item_term = float(item_multiplier[sparse_positions[0]] * np.sqrt(np.mean(
        ((prediction - target)[:, item_mask].sum(axis=1)) ** 2
    )))
    summary = []
    timeline = []
    for column in pair:
        history = data.history[:origin, column]
        full_price = data.price_grid[data.day_weeks[:origin], column]
        first_observed_price = np.flatnonzero(np.isfinite(full_price))[0]
        first_sale = np.flatnonzero(history > 0)[0]
        info = data.panel.iloc[column].to_dict()
        info.update({
            "first_price_date": data.calendar.date.iloc[first_observed_price],
            "first_positive_date": data.calendar.date.iloc[first_sale],
            "selling_days_prior_28": int(sales_days[column]),
            "units_prior_28": int(prior[:, column].sum()),
            "units_forecast": float(prediction[:, column].sum()),
            "units_actual": int(target[:, column].sum()),
            "layer12_weight": float(weight[column]),
            "layer12_error": float(leaf_terms[column]),
        })
        summary.append(info)
        for day in range(origin - 28, origin + HORIZON):
            cal = data.calendar.iloc[day]
            before_cut = day < origin
            timeline.append({
                "store": info["store_id"], "day": f"d_{day + 1}", "date": cal.date,
                "weekday": cal.weekday, "forecast_step": None if before_cut else day - origin + 1,
                "wm_yr_wk": int(cal.wm_yr_wk),
                "price": price_value(data.price_grid[data.day_weeks[day], column]),
                "event_1": cal.event_name_1 if pd.notna(cal.event_name_1) else None,
                "event_2": cal.event_name_2 if pd.notna(cal.event_name_2) else None,
                "snap": int(cal[f"snap_{info['state_id']}"]),
                "sales_at_cutoff": int(data.history[day, column]) if before_cut else None,
                "forecast": None if before_cut else float(prediction[day - origin, column]),
                "sales_seen_later": None if before_cut else int(target[day - origin, column]),
            })
    return {
        "cutoff": data.calendar.date.iloc[origin - 1],
        "pair": summary, "timeline": timeline, "item_all_store_count": int(item_mask.sum()),
        "item_actual_28": int(target[:, item_mask].sum()),
        "item_forecast_28": float(prediction[:, item_mask].sum()),
        "item_layer10_error": item_term,
        "selection_rule": "First series in panel order with prior-28 full price, 1–7 selling days, zero units on cutoff day and a known forecast price change, paired with the first 22–28-day series for the same item.",
    }


def make_baseline(run, archive):
    signature = first.environment(archive)
    previous = first.read_json(run.parent / "round01" / "development.json")
    if previous["environment"] != signature:
        raise ValueError("Round-one environment or source hash is different")
    results_path = run / "baseline.json"
    if results_path.exists():
        raise ValueError("The baseline audit already exists")
    data = first.Data(archive)
    results, predictions = [], {}
    midpoint = None
    for previous_window in previous["windows"]:
        origin = previous_window["origin"]
        assert origin in PROTOCOL["development_origins"]
        training, target, future = first.get_features(data, origin)
        pred, timing = first.fit_arm(training, target, future, [slice(None)])
        del training, target, future
        prepared, _ = data.metrics.prepare(data.history[:origin], data.prices(slice(origin - 28, origin)))
        truth = data.history[origin:origin + HORIZON]
        score = data.metrics.evaluate(prepared, truth, pred)
        reference = previous_window["scores"]["global"]
        assert all(abs(score["by_level"][level] - reference["by_level"][level]) < 1e-10
                   for level in score["by_level"])
        groups, trend_groups = diagnose(data, origin, prepared, truth, pred)
        assert np.isclose(sum(group["layer12_error"] for group in groups.values()),
                          score["by_level"]["Store × item"])
        results.append({"origin": origin, "date": data.dates(origin), "scores": score,
                        "timing": timing, "groups": groups, "trend_groups": trend_groups})
        predictions[f"d_{origin}"] = pred
        if origin == PROTOCOL["development_origins"][0]:
            midpoint = walkthrough(data, origin, pred)
        print(f"d_{origin} froze predictions; round-one score {score['wrmsse']:.9f}", flush=True)
    path = run / "baseline_predictions.npz"
    np.savez_compressed(path, **predictions)
    data.panel.to_csv(run / "panel.csv", index=False)
    first.write_json(run / "walkthrough.json", midpoint)
    first.write_json(results_path, {
        "protocol_sha256": first.digest(PROTOCOL_PATH), "round01_environment": signature,
        "prediction_sha256": first.digest(path), "panel_sha256": first.digest(run / "panel.csv"),
        "windows": results,
    })


def new_feature(data, origin, name):
    history = data.history[:origin]
    if name == "recent_level_change":
        return level_change(history[-28:])
    positive_from_end = (history > 0)[::-1]
    return np.where(positive_from_end.any(axis=0), positive_from_end.argmax(axis=0), np.nan)


def fit_candidate(data, origin, name):
    training, target, future = first.get_features(data, origin)
    expanded = np.empty((*training.shape[:2], training.shape[2] + 1), dtype=np.float32)
    expanded[:, :, :-1] = training
    for index, snapshot in enumerate(first.training_origins(origin)):
        expanded[index * HORIZON:(index + 1) * HORIZON, :, -1] = new_feature(data, snapshot, name)
    del training
    future_expanded = np.empty((*future.shape[:2], future.shape[2] + 1), dtype=np.float32)
    future_expanded[:, :, :-1] = future
    future_expanded[:, :, -1] = new_feature(data, origin, name)
    start = perf_counter()
    dataset = lgb.Dataset(expanded.reshape(-1, expanded.shape[-1]), label=target.ravel(),
                          feature_name=[*first.FEATURES, name], categorical_feature=first.CATEGORICAL)
    model = lgb.train(first.CONFIG["lightgbm"], dataset, num_boost_round=first.CONFIG["boost_rounds"])
    fit_seconds = perf_counter() - start
    start = perf_counter()
    pred = model.predict(future_expanded.reshape(-1, future_expanded.shape[-1]),
                         num_threads=first.CONFIG["lightgbm"]["num_threads"]).reshape(future.shape[:2])
    assert np.isfinite(pred).all() and (pred >= 0).all()
    return pred, {"fit_seconds": fit_seconds, "predict_seconds": perf_counter() - start}


def signed_repetition(records):
    signs = [np.sign(r["relative_bias"]) for r in records if r["relative_bias"] is not None]
    return max(signs.count(-1), signs.count(1))


def freeze_candidate(run, name, reason):
    path = run / "candidate_lock.json"
    if path.exists():
        raise ValueError("Candidate already locked")
    baseline = first.read_json(run / "baseline.json")
    assert baseline["protocol_sha256"] == first.digest(PROTOCOL_PATH)
    intervened = [w["groups"]["1-7"] for w in baseline["windows"]]
    screen = PROTOCOL["intermittent_screen"]
    passes = (sum(r["layer12_error_share"] >= screen["minimum_layer12_error_share"] for r in intervened)
              >= screen["minimum_windows"] and signed_repetition(intervened) >= screen["minimum_windows"])
    if passes != (name == "days_since_nonzero"):
        raise ValueError("Candidate contradicts the registered intermittent-demand rule")
    first.write_json(path, {
        "name": name, "feature_definition": CANDIDATES[name], "reason": reason,
        "code_sha256": first.digest(Path(__file__)), "protocol_sha256": first.digest(PROTOCOL_PATH),
        "baseline_sha256": first.digest(run / "baseline.json"), "intermittent_screen_passed": passes,
    })


def verify_candidate(run, archive):
    path = run / "candidate_lock.json"
    lock = first.read_json(path)
    baseline = first.read_json(run / "baseline.json")
    assert lock["code_sha256"] == first.digest(Path(__file__))
    assert lock["protocol_sha256"] == first.digest(PROTOCOL_PATH) == baseline["protocol_sha256"]
    assert lock["baseline_sha256"] == first.digest(run / "baseline.json")
    assert baseline["round01_environment"] == first.environment(archive)
    assert baseline["prediction_sha256"] == first.digest(run / "baseline_predictions.npz")
    return lock, baseline


def comparison(data, origin, truth, a, b, timing):
    prepared, _ = data.metrics.prepare(data.history[:origin], data.prices(slice(origin - 28, origin)))
    scores = {arm: data.metrics.evaluate(prepared, truth, pred) for arm, pred in [("A", a), ("B", b)]}
    tables = {arm: diagnose(data, origin, prepared, truth, pred)[0] for arm, pred in [("A", a), ("B", b)]}
    gain = scores["A"]["wrmsse"] - scores["B"]["wrmsse"]
    print(f"d_{origin}: {scores['A']['wrmsse']:.8f} A / {scores['B']['wrmsse']:.8f} B; gain {gain:+.8f}",
          flush=True)
    return {"origin": origin, "date": data.dates(origin), "scores": scores,
            "gain": gain, "groups": tables, "timing": timing}


def develop_candidate(run, archive):
    if (run / "ab_development.json").exists():
        raise ValueError("Development comparison already frozen")
    lock, baseline = verify_candidate(run, archive)
    data = first.Data(archive)
    results, predictions = [], {}
    with np.load(run / "baseline_predictions.npz") as original:
        for window in baseline["windows"]:
            origin = window["origin"]
            key = f"d_{origin}"
            pred, timing = fit_candidate(data, origin, lock["name"])
            result = comparison(data, origin, data.history[origin:origin + HORIZON], original[key], pred,
                                {"A": window["timing"], "B": timing})
            assert result["scores"]["A"] == window["scores"]
            results.append(result)
            predictions[key] = pred
    gains = [w["gain"] for w in results]
    mean_gain = float(np.mean(gains))
    win_count = sum(gain > 0 for gain in gains)
    rule = PROTOCOL["selection"]
    gate = mean_gain >= rule["minimum_mean_wrmsse_gain"] and win_count >= rule["minimum_development_wins"]
    prediction_path = run / "candidate_predictions.npz"
    np.savez_compressed(prediction_path, **predictions)
    first.write_json(run / "ab_development.json", {
        "candidate_lock_sha256": first.digest(run / "candidate_lock.json"),
        "prediction_sha256": first.digest(prediction_path),
        "windows": results, "mean_gain": mean_gain, "winning_windows": win_count,
        "development_gate_passed": gate,
    })


def confirm(run, archive):
    if (run / "ab_confirmation.json").exists():
        raise ValueError("Confirmation already scored")
    lock, _ = verify_candidate(run, archive)
    development = run / "ab_development.json"
    decision = first.read_json(development)
    assert decision["candidate_lock_sha256"] == first.digest(run / "candidate_lock.json")
    assert decision["prediction_sha256"] == first.digest(run / "candidate_predictions.npz")
    origin = PROTOCOL["confirmation_origin"]
    assert origin + HORIZON < min(PROTOCOL["development_origins"])
    data = first.Data(archive)
    training, target, future = first.get_features(data, origin)
    a, timing_a = first.fit_arm(training, target, future, [slice(None)])
    del training, target, future
    b, timing_b = fit_candidate(data, origin, lock["name"])
    prediction_path = run / "confirmation_predictions.npz"
    np.savez_compressed(prediction_path, A=a, B=b)
    freeze_path = run / "confirmation_lock.json"
    first.write_json(freeze_path, {"development_sha256": first.digest(development),
                                  "prediction_sha256": first.digest(prediction_path)})
    result = comparison(data, origin, data.history[origin:origin + HORIZON], a, b,
                        {"A": timing_a, "B": timing_b})
    confirmation_pass = result["gain"] > PROTOCOL["selection"]["confirmation_requires_gain_above"]
    first.write_json(run / "ab_confirmation.json", {
        "confirmation_lock_sha256": first.digest(freeze_path), "result": result,
        "confirmation_gate_passed": confirmation_pass,
        "promote_B": bool(confirmation_pass and decision["development_gate_passed"]),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["baseline", "freeze", "develop", "confirm"])
    parser.add_argument("--run-dir", type=Path, default=HERE / "round02")
    parser.add_argument("--archive", type=Path, default=HERE / "data" / "m5.zip")
    parser.add_argument("--candidate", choices=list(CANDIDATES))
    parser.add_argument("--reason")
    args = parser.parse_args()
    args.run_dir.mkdir(exist_ok=True, parents=True)
    if args.phase == "freeze":
        if not args.candidate or not args.reason:
            parser.error("freeze requires candidate and reason")
        freeze_candidate(args.run_dir, args.candidate, args.reason)
    else:
        phases = {"baseline": make_baseline, "develop": develop_candidate, "confirm": confirm}
        phases[args.phase](args.run_dir, args.archive)


if __name__ == "__main__":
    main()
