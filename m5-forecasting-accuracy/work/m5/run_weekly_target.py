"""Test direct weekly volume targets under the registered cross-year screen."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd

import run_experiment as base
import run_cross_year_screen as prior
import run_network_day as net
import run_round04 as seasonal
import run_store_day_profiles as daily


ROOT = Path(__file__).resolve().parent
QUESTION_PATH = ROOT / "weekly_target_question.json"
QUESTION = base.read_json(QUESTION_PATH)
SPLIT = prior.QUESTION
HORIZON = base.HORIZON
WEEK = daily.WEEK
CHOICES = QUESTION["order"]


def by_week(totals):
    return totals.reshape(-1, WEEK, totals.shape[1]).sum(axis=1)


def anchored_ratios(totals, origin):
    assert origin >= 364 + HORIZON and len(totals) >= origin
    recent = by_week(totals[origin - HORIZON:origin])
    level = recent.mean(axis=0)
    older = by_week(totals[origin - 364 - HORIZON:origin - 364]).mean(axis=0)
    matched = by_week(totals[origin - 364:origin - 364 + HORIZON])
    analog = np.divide(matched, older, out=np.ones_like(matched), where=older > 0)
    trend = np.divide(recent[-2:].mean(axis=0), recent[:2].mean(axis=0),
                      out=np.ones_like(level), where=recent[:2].mean(axis=0) > 0)
    return level, analog, trend


def rows(totals, calendar, snap, names, origin):
    level, annual, trend = anchored_ratios(totals, origin)
    days = calendar.iloc[origin:origin + HORIZON]
    stores = len(names)
    number_weeks = HORIZON // WEEK
    state = {
        "store": np.tile(names, number_weeks),
        "start_month": np.repeat(days["month"].iloc[::WEEK].astype(str).to_numpy(), stores),
        "forecast_week": np.repeat(np.arange(number_weeks) / (number_weeks - 1), stores),
        "annual_week_ratio": annual.ravel(),
        "recent_trend": np.tile(trend, number_weeks),
        "snap_fraction": snap[origin:origin + HORIZON].reshape(number_weeks, WEEK, stores).mean(axis=1).ravel(),
    }
    for event in QUESTION["event_types"]:
        flag = (days["event_type_1"] == event) | (days["event_type_2"] == event)
        state[f"event_{event}"] = np.repeat(flag.to_numpy(dtype=bool).reshape(-1, WEEK).sum(axis=1), stores)
    return pd.DataFrame(state), level


def fit_week(totals, data, snap, names, origin):
    frames, target = [], []
    for start in net.older_origins(origin):
        assert start + HORIZON <= origin
        frame, level = rows(totals[:start], data.calendar, snap, names, start)
        actual = by_week(totals[start:start + HORIZON])
        if (level <= 0).any():
            raise ValueError("Expected a positive recent weekly sales scale")
        frames.append(frame)
        target.append((actual / level).ravel())
    future, scale = rows(totals, data.calendar, snap, names, origin)
    training = pd.get_dummies(pd.concat(frames, ignore_index=True), dtype=np.float64)
    prediction = pd.get_dummies(future, dtype=np.float64).reindex(columns=training.columns, fill_value=0)
    x = np.column_stack([np.ones(len(training)), training.to_numpy(dtype=np.float64)])
    z = np.column_stack([np.ones(len(prediction)), prediction.to_numpy(dtype=np.float64)])
    penalty = np.eye(x.shape[1]) * QUESTION["ridge_penalty_per_row"] * len(x)
    penalty[0, 0] = 0
    beta = np.linalg.solve(x.T @ x + penalty, x.T @ np.concatenate(target))
    estimate = (z @ beta).reshape(-1, len(names)) * scale
    assert np.isfinite(estimate).all()
    return np.maximum(estimate, 0)


def apply_weekly(a, weeks, stores):
    recent = by_week(daily.aggregates(a, stores))
    goal = (1 - QUESTION["mix_share"]) * recent + QUESTION["mix_share"] * weeks
    if np.any((recent == 0) & (goal > 0)):
        raise ValueError("Missing item shares for a positive weekly total")
    ratio = np.divide(goal, recent, out=np.ones_like(goal), where=recent > 0)
    changed = a.copy()
    for index, columns in enumerate(stores):
        changed[:, columns] = a[:, columns] * np.repeat(ratio[:, index], WEEK)[:, None]
    np.testing.assert_allclose(by_week(daily.aggregates(changed, stores)), goal, rtol=1e-12, atol=1e-9)
    return changed


def forecast(data, origin, a, choices):
    known = daily.aggregates(data.history[:origin], data.stores)
    names = [data.panel["store_id"].iat[index[0]] for index in data.stores]
    states = [data.panel["state_id"].iat[index[0]] for index in data.stores]
    snap = data.calendar[[f"snap_{state}" for state in states]].to_numpy(dtype=np.float64)
    proposals = {}
    if "seasonal_ratio" in choices:
        level, analog, _ = anchored_ratios(known, origin)
        proposals["seasonal_ratio"] = level * analog
    if "store_week_ridge" in choices:
        proposals["store_week_ridge"] = fit_week(known, data, snap, names, origin)
    if "network_week_ridge" in choices:
        expected = fit_week(known.sum(axis=1, keepdims=True), data, snap.mean(axis=1, keepdims=True),
                            ["network"], origin)
        reference = by_week(daily.aggregates(a, data.stores))
        shares = reference / reference.sum(axis=1, keepdims=True)
        proposals["network_week_ridge"] = shares * expected
    return {name: apply_weekly(a, proposals[name], data.stores) for name in choices}


def choose(windows):
    rules = SPLIT
    results = {}
    for name in CHOICES:
        year_scores = {}
        for year, origins in rules["development_origins_by_year"].items():
            deltas = [w["scores"]["A"]["wrmsse"] - w["scores"][name]["wrmsse"]
                      for w in windows if w["origin"] in origins]
            assert len(deltas) == len(origins)
            year_scores[year] = float(np.mean(deltas))
        gain = float(np.mean(list(year_scores.values())))
        positive = sum(val > 0 for val in year_scores.values())
        results[name] = {
            "year_gains": year_scores, "year_macro_gain": gain, "improved_years": positive,
            "passes": gain >= rules["minimum_year_macro_gain"] and positive >= rules["minimum_improved_years"]
            and min(year_scores.values()) >= -rules["maximum_year_mean_loss"],
        }
    passing = [name for name in CHOICES if results[name]["passes"]]
    return max(passing, key=lambda name: results[name]["year_macro_gain"], default=None), results


def sources(archive, workspace, submission):
    refs, stamps = prior.stamp(archive, workspace, submission)
    stamps.update({"weekly_question_sha256": base.digest(QUESTION_PATH),
                   "weekly_code_sha256": base.digest(Path(__file__)),
                   "comparison_protocol_sha256": base.digest(ROOT / "cross_year_question.json")})
    return refs, stamps


def develop(archive, workspace, submission, output):
    report = output / "development.json"
    if report.exists():
        raise ValueError("Use a fresh run directory")
    refs, stamps = sources(archive, workspace, submission)
    data = base.Data(archive)
    assert data.dates(SPLIT["confirmation_origin"]) == tuple(SPLIT["confirmation_dates"])
    previous_dir = workspace / "cross-year"
    preceding = base.read_json(previous_dir / "development.json")
    assert stamps["current_submission_sha256"] == preceding["signatures"]["current_submission_sha256"]
    scores_a = {w["origin"]: w["scores"]["A"]["wrmsse"] for w in preceding["windows"]}
    results, cache_out = [], {}
    with ExitStack() as stack:
        cached = {name: stack.enter_context(np.load(workspace / ref["relative_path"])) for name, ref in refs.items()}
        for batch in SPLIT["development_origins_by_year"].values():
            for origin in batch:
                a = prior.saved_baseline(data, origin, cached)
                predictions = forecast(data, origin, a, CHOICES)
                if not results:
                    saved = data.history[origin:].copy()
                    try:
                        data.history[origin:] = 1000000
                        repeated = forecast(data, origin, a, CHOICES)
                        for name in CHOICES:
                            np.testing.assert_array_equal(predictions[name], repeated[name])
                    finally:
                        data.history[origin:] = saved
                score = prior.score(archive, data, origin, {"A": a, **predictions})
                assert abs(score["scores"]["A"]["wrmsse"] - scores_a[origin]) < 1e-10
                results.append(score)
                cache_out.update({f"d_{origin}_{name}": value for name, value in predictions.items()})
                print(origin, {n: round(v["wrmsse"], 8) for n, v in score["scores"].items()}, flush=True)
    selected, summary = choose(results)
    prediction_file = output / "development_predictions.npz"
    np.savez_compressed(prediction_file, **cache_out)
    base.write_json(report, {"sources": stamps, "refs": refs, "selected": selected,
                             "windows": results, "selection": summary,
                             "predictions_sha256": base.digest(prediction_file),
                             "reference_cross_year_development_sha256": base.digest(previous_dir / "development.json"),
                             "future_sales_perturbation_passed": True})
    print("Selected", selected, flush=True)


def confirm(archive, workspace, submission, output):
    target = output / "confirmation.json"
    if target.exists():
        raise ValueError("Confirmation already recorded")
    dev_path = output / "development.json"
    dev = base.read_json(dev_path)
    refs, stamps = sources(archive, workspace, submission)
    assert refs == dev["refs"] and stamps == dev["sources"]
    assert dev["predictions_sha256"] == base.digest(output / "development_predictions.npz")
    winner = dev["selected"]
    if winner is None:
        base.write_json(target, {"status": "no_eligible_candidate", "promote": False,
                                 "development_sha256": base.digest(dev_path)})
        print("Fresh window remains reserved", flush=True)
        return
    origin = SPLIT["confirmation_origin"]
    data = base.Data(archive)
    direct, _ = seasonal.fit_seasonal(data, origin)
    a, _ = daily.allocate_days(direct, daily.profiles(data, origin, ["calendar_ridge"])["calendar_ridge"], data.stores)
    alternative = forecast(data, origin, a, [winner])[winner]
    paired = {"A": a, winner: alternative}
    saved = output / "confirmation_predictions.npz"
    np.savez_compressed(saved, **paired)
    lock = output / "confirmation_lock.json"
    base.write_json(lock, {"development_sha256": base.digest(dev_path), "predictions_sha256": base.digest(saved),
                           "selected": winner})
    measure = prior.score(archive, data, origin, paired)
    gain = measure["scores"]["A"]["wrmsse"] - measure["scores"][winner]["wrmsse"]
    base.write_json(target, {"status": "scored", "gain": gain, "assessment": measure, "selected": winner,
                             "promote": gain >= SPLIT["minimum_confirmation_gain"], "lock_sha256": base.digest(lock)})
    print(f"Confirmation gain {gain:+.8f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("develop", "confirm"))
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--submission", type=Path, default=ROOT / "calendar-submission-a")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "weekly-target")
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    (develop if args.phase == "develop" else confirm)(args.archive, args.workspace, args.submission, args.out_dir)


if __name__ == "__main__":
    main()
