"""Compare three forecast-time methods for allocating each store's weekly total."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import run_experiment as base
import run_round04 as seasonal
from score_round02_confirmation import scoring_support


ROOT = Path(__file__).resolve().parent
QUESTION_PATH = ROOT / "store_day_question.json"
QUESTION = base.read_json(QUESTION_PATH)
HORIZON = base.HORIZON
WEEK = 7
CANDIDATES = QUESTION["tie_order"]


def aggregates(history, stores):
    return np.column_stack([history[:, columns].sum(axis=1) for columns in stores]).astype(np.float64)


def date_profiles(totals, weekdays, origin):
    previous = totals[origin - HORIZON:origin]
    days = weekdays[origin - HORIZON:origin]
    if len(previous) != HORIZON or origin < 364 + HORIZON:
        raise ValueError("Insufficient history for store-day profiles")
    recent_by_day = np.stack([previous[days == day].mean(axis=0) for day in range(1, 8)])
    recent = recent_by_day[weekdays[origin:origin + HORIZON] - 1]
    annual = totals[origin - 364:origin - 364 + HORIZON]
    return recent, annual, previous.mean(axis=0)


def calendar_rows(totals, calendar, weekdays, store_names, states, origin):
    recent, annual, recent_level = date_profiles(totals, weekdays, origin)
    annual_level = totals[origin - 364 - HORIZON:origin - 364].mean(axis=0)
    days = calendar.iloc[origin:origin + HORIZON]
    n_stores = len(store_names)
    stores = np.tile(store_names, HORIZON)
    dow = np.repeat(days["wday"].astype(str).to_numpy(), n_stores)
    snap = days[[f"snap_{state}" for state in states]].to_numpy(dtype=str).ravel()
    frame = pd.DataFrame({
        "weekday": dow,
        "store_weekday": np.char.add(np.char.add(stores, "_"), dow.astype(str)),
        "store_snap": np.char.add(np.char.add(stores, "_"), snap),
        "month": np.repeat(days["month"].astype(str).to_numpy(), n_stores),
        "event_name_1": np.repeat(days["event_name_1"].fillna("none").to_numpy(), n_stores),
        "event_name_2": np.repeat(days["event_name_2"].fillna("none").to_numpy(), n_stores),
        "event_type_1": np.repeat(days["event_type_1"].fillna("none").to_numpy(), n_stores),
        "event_type_2": np.repeat(days["event_type_2"].fillna("none").to_numpy(), n_stores),
        "recent_profile": (np.log1p(recent) - np.log1p(recent_level)).ravel(),
        "annual_profile": (np.log1p(annual) - np.log1p(annual_level)).ravel(),
    })
    return frame, np.log1p(recent_level)


def forecast_ridge(data, totals, weekdays, origin):
    stores = np.array([data.panel["store_id"].iat[pos[0]] for pos in data.stores], dtype=str)
    states = [data.panel["state_id"].iat[pos[0]] for pos in data.stores]
    features, response = [], []
    for snapshot in seasonal.seasonal_origins(origin):
        assert snapshot + HORIZON <= origin
        part, level = calendar_rows(totals, data.calendar, weekdays, stores, states, snapshot)
        features.append(part)
        response.append((np.log1p(totals[snapshot:snapshot + HORIZON]) - level).ravel())
    future, level = calendar_rows(totals, data.calendar, weekdays, stores, states, origin)
    encoded = pd.get_dummies(pd.concat(features, ignore_index=True), dtype=np.float64)
    future_encoded = pd.get_dummies(future, dtype=np.float64).reindex(columns=encoded.columns, fill_value=0)
    x = np.column_stack([np.ones(len(encoded)), encoded.to_numpy(dtype=np.float64)])
    z = np.column_stack([np.ones(len(future_encoded)), future_encoded.to_numpy(dtype=np.float64)])
    y = np.concatenate(response)
    penalty = np.eye(x.shape[1]) * QUESTION["ridge_alpha"]
    penalty[0, 0] = 0
    parameters = np.linalg.solve(x.T @ x + penalty, x.T @ y)
    raw = np.expm1((z @ parameters).reshape(HORIZON, len(stores)) + level)
    assert np.isfinite(raw).all()
    return np.maximum(raw, 0)


def profiles(data, origin, candidates):
    assert origin <= len(data.history)
    observed = aggregates(data.history[:origin], data.stores)
    weekdays = data.calendar["wday"].to_numpy(dtype=np.int64)
    recent, annual, _ = date_profiles(observed, weekdays, origin)
    profiles = {"recent_weekday": recent, "year_ago": annual}
    if "calendar_ridge" in candidates:
        profiles["calendar_ridge"] = forecast_ridge(data, observed, weekdays, origin)
    return {name: profiles[name] for name in candidates}


def allocate_days(baseline, raw_profile, stores):
    a = baseline.copy()
    maximum_delta, fallback_weeks = 0.0, 0
    for index, item_positions in enumerate(stores):
        point = baseline[:, item_positions]
        by_day = point.sum(axis=1)
        by_week = by_day.reshape(-1, WEEK).sum(axis=1, keepdims=True)
        shape = raw_profile[:, index].reshape(-1, WEEK)
        shape_sum = shape.sum(axis=1, keepdims=True)
        goal = np.divide(shape * by_week, shape_sum, out=by_day.reshape(-1, WEEK).copy(), where=shape_sum > 0)
        goal = goal.ravel()
        if np.any((by_day == 0) & (goal > 0)):
            raise ValueError("Daily forecast has no item proportions for a positive new daily total")
        ratio = np.divide(goal, by_day, out=np.ones_like(by_day), where=by_day > 0)
        adjusted = point * ratio[:, None]
        observed = adjusted.sum(axis=1).reshape(-1, WEEK).sum(axis=1, keepdims=True)
        np.testing.assert_allclose(observed, by_week, rtol=1e-12, atol=1e-9)
        maximum_delta = max(maximum_delta, float(np.abs(observed - by_week).max()))
        fallback_weeks += int((shape_sum == 0).sum())
        a[:, item_positions] = adjusted
    assert np.isfinite(a).all() and (a >= 0).all()
    return a, {"max_absolute_store_week_total_change": maximum_delta, "fallback_weeks": fallback_weeks}


def identity(archive, workspace, baseline):
    prior = workspace / "round04"
    old = base.read_json(prior / "development.json")
    manifest = base.read_json(baseline / "manifest.json")
    assert base.digest(baseline / "submission.csv") == manifest["submission_sha256"]
    assert manifest["program_sha256"]["run_round04.py"] == base.digest(ROOT / "run_round04.py")
    assert old["selected"] == "seasonal" and base.read_json(prior / "confirmation.json")["promote"]
    assert old["source_signature"]["round01_environment"] == base.environment(archive)
    assert old["predictions_sha256"] == base.digest(prior / "development_predictions.npz")
    return old, {
        "question_sha256": base.digest(QUESTION_PATH), "code_sha256": base.digest(Path(__file__)),
        "archive_sha256": base.digest(archive), "baseline_submission_sha256": manifest["submission_sha256"],
        "round04_development_sha256": base.digest(prior / "development.json"),
        "round04_predictions_sha256": old["predictions_sha256"],
        "scoring_code_sha256": base.digest(ROOT / "score_round02_confirmation.py"),
    }


def perturb(data, origin, expected):
    original = data.history[origin:].copy()
    try:
        data.history[origin:] = 1000000
        rerun = profiles(data, origin, CANDIDATES)
        for name in expected:
            np.testing.assert_array_equal(expected[name], rerun[name])
    finally:
        data.history[origin:] = original


def choose(windows):
    summary = {}
    for name in CANDIDATES:
        gains = [case["scores"]["A"]["wrmsse"] - case["scores"][name]["wrmsse"] for case in windows]
        average = float(np.mean(gains))
        wins = sum(g > 0 for g in gains)
        stress_gain = next(g for case, g in zip(windows, gains, strict=True) if case["origin"] == QUESTION["stress_origin"])
        passes = (average >= QUESTION["minimum_mean_gain"] and wins >= QUESTION["minimum_window_wins"]
                  and stress_gain >= -QUESTION["maximum_stress_loss"])
        summary[name] = {"mean_gain": average, "gains": gains, "wins": wins, "stress_gain": stress_gain, "passes": passes}
    eligible = [name for name in CANDIDATES if summary[name]["passes"]]
    return max(eligible, key=lambda name: summary[name]["mean_gain"], default=None), summary


def develop(archive, workspace, baseline, output):
    result_path = output / "development.json"
    if result_path.exists():
        raise ValueError("Use a new result directory")
    reference, signatures = identity(archive, workspace, baseline)
    data = base.Data(archive)
    assert data.dates(QUESTION["confirmation_origin"]) == tuple(QUESTION["confirmation_dates"])
    windows, payload = [], {}
    with np.load(workspace / "round04/development_predictions.npz") as cache:
        for registered, old in zip(QUESTION["development_origins"], reference["windows"], strict=True):
            origin = old["origin"]
            assert registered == origin
            a = cache[f"d_{origin}_seasonal"]
            shape = profiles(data, origin, CANDIDATES)
            if not windows:
                perturb(data, origin, shape)
            forecasts, checks = {"A": a}, {}
            for name, raw in shape.items():
                forecasts[name], checks[name] = allocate_days(a, raw, data.stores)
                payload[f"d_{origin}_{name}"] = forecasts[name]
            scored = seasonal.score(archive, data, origin, forecasts)
            assert abs(scored["scores"]["A"]["wrmsse"] - old["scores"]["seasonal"]["wrmsse"]) < 1e-10
            scored["weekly_total_checks"] = checks
            windows.append(scored)
            print(origin, {name: round(s["wrmsse"], 8) for name, s in scored["scores"].items()}, flush=True)
    selected, summary = choose(windows)
    saved = output / "development_predictions.npz"
    np.savez_compressed(saved, **payload)
    base.write_json(result_path, {
        "signatures": signatures, "predictions_sha256": base.digest(saved), "windows": windows,
        "selected": selected, "selection": summary, "future_sales_perturbation_passed": True,
    })
    print(f"Selected: {selected}", flush=True)


def confirm(archive, workspace, baseline, output):
    result_path = output / "confirmation.json"
    if result_path.exists():
        raise ValueError("Confirmation already recorded")
    _, signatures = identity(archive, workspace, baseline)
    result = output / "development.json"
    dev = base.read_json(result)
    assert dev["signatures"] == signatures
    assert dev["predictions_sha256"] == base.digest(output / "development_predictions.npz")
    selected = dev["selected"]
    if selected is None:
        base.write_json(result_path, {"status": "no_eligible_candidate", "promote": False,
                                     "development_sha256": base.digest(result)})
        return
    origin = QUESTION["confirmation_origin"]
    data = base.Data(archive)
    a, _ = seasonal.fit_seasonal(data, origin)
    profile = profiles(data, origin, [selected])[selected]
    changed, checks = allocate_days(a, profile, data.stores)
    saved = output / "confirmation_predictions.npz"
    np.savez_compressed(saved, A=a, changed=changed)
    lock = output / "confirmation_lock.json"
    base.write_json(lock, {"development_sha256": base.digest(result), "predictions_sha256": base.digest(saved),
                           "candidate": selected})
    prepared, exclusions, _, _ = scoring_support(data, origin)
    truth = data.history[origin:origin + HORIZON]
    scores = {name: data.metrics.evaluate(prepared, truth, p) for name, p in (("A", a), (selected, changed))}
    gain = scores["A"]["wrmsse"] - scores[selected]["wrmsse"]
    base.write_json(result_path, {
        "status": "scored", "origin": origin, "dates": data.dates(origin), "candidate": selected,
        "scores": scores, "gain": gain, "promote": gain > QUESTION["minimum_confirmation_gain_exclusive"],
        "prediction_lock_sha256": base.digest(lock), "scoring_exclusions": exclusions, "weekly_total_checks": checks,
    })
    print(f"{selected} confirmation gain: {gain:+.8f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("develop", "confirm"))
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--baseline", type=Path, default=ROOT / "submission-a")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "store-day-profiles")
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    phases = {"develop": develop, "confirm": confirm}
    phases[args.phase](args.archive, args.workspace, args.baseline, args.out_dir)


if __name__ == "__main__":
    main()
