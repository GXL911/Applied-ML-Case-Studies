"""Screen two store-day timing hypotheses and their fixed blend."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import run_experiment as base
import run_round04 as seasonal
import run_store_day_profiles as daily
from score_round02_confirmation import scoring_support


ROOT = Path(__file__).resolve().parent
QUESTION_PATH = ROOT / "network_day_question.json"
QUESTION = base.read_json(QUESTION_PATH)
HORIZON = base.HORIZON
WEEK = daily.WEEK
CANDIDATES = QUESTION["order"]


def older_origins(origin):
    return list(range(origin - HORIZON, 364 + HORIZON - 1, -HORIZON))[::-1]


def fit_profile(totals, calendar, names, states, origin):
    weekdays = calendar["wday"].to_numpy(dtype=np.int64)
    training, responses = [], []
    anchors = older_origins(origin)
    if not anchors:
        raise ValueError("Insufficient historical snapshots")
    for anchor in anchors:
        assert anchor + HORIZON <= origin
        rows, level = daily.calendar_rows(totals, calendar, weekdays, names, states, anchor)
        training.append(rows)
        responses.append((np.log1p(totals[anchor:anchor + HORIZON]) - level).ravel())
    future, level = daily.calendar_rows(totals, calendar, weekdays, names, states, origin)
    train = pd.get_dummies(pd.concat(training, ignore_index=True), dtype=np.float64)
    predict = pd.get_dummies(future, dtype=np.float64).reindex(columns=train.columns, fill_value=0)
    x = np.column_stack([np.ones(len(train)), train.to_numpy(dtype=np.float64)])
    z = np.column_stack([np.ones(len(predict)), predict.to_numpy(dtype=np.float64)])
    # Keep loss-to-penalty scale proportional to the number of training windows.
    alpha = daily.QUESTION["ridge_alpha"] * len(anchors) / 6
    penalty = np.eye(x.shape[1]) * alpha
    penalty[0, 0] = 0
    model = np.linalg.solve(x.T @ x + penalty, x.T @ np.concatenate(responses))
    raw = np.expm1((z @ model).reshape(HORIZON, len(names)) + level)
    assert np.isfinite(raw).all()
    return np.maximum(raw, 0)


def align_network(store_day, network_day):
    """Match the national day shape and the original 10 store-week totals."""
    output = store_day.copy()
    max_store_error, max_network_error = 0.0, 0.0
    for start in range(0, HORIZON, WEEK):
        target_block = slice(start, start + WEEK)
        block = store_day[target_block].copy()
        margins = block.sum(axis=0)
        weights = network_day[target_block]
        if not weights.sum():
            continue
        if not (block > 0).all():
            raise ValueError("Expected positive store-day totals in the current submission model")
        target = weights * (margins.sum() / weights.sum())
        for _ in range(128):
            rows = block.sum(axis=1)
            block *= np.divide(target, rows, out=np.ones_like(rows), where=rows > 0)[:, None]
            block *= margins / block.sum(axis=0)
            if np.allclose(block.sum(axis=1), target, rtol=1e-12, atol=1e-9):
                break
        np.testing.assert_allclose(block.sum(axis=1), target, rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(block.sum(axis=0), margins, rtol=1e-12, atol=1e-9)
        max_store_error = max(max_store_error, float(np.abs(block.sum(axis=0) - margins).max()))
        max_network_error = max(max_network_error, float(np.abs(block.sum(axis=1) - target).max()))
        output[target_block] = block
    return output, {"max_store_week_error": max_store_error, "max_network_day_error": max_network_error}


def forecast(data, origin, a, choices):
    store = np.array([data.panel["store_id"].iat[pos[0]] for pos in data.stores], dtype=str)
    state = [data.panel["state_id"].iat[pos[0]] for pos in data.stores]
    observed = daily.aggregates(data.history[:origin], data.stores)
    needed = set(choices)
    if "equal_mix" in needed:
        needed.update(["long_calendar", "national_anchor"])
    preds, checks = {}, {}
    if "long_calendar" in needed:
        long = fit_profile(observed, data.calendar, store, state, origin)
        preds["long_calendar"], checks["long_calendar"] = daily.allocate_days(a, long, data.stores)
    if "national_anchor" in needed:
        snap_pattern = data.calendar[["snap_CA", "snap_TX", "snap_WI"]].to_numpy() @ [1, 2, 4]
        network_calendar = data.calendar.assign(snap_NETWORK=snap_pattern)
        network = fit_profile(observed.sum(axis=1, keepdims=True), network_calendar, np.array(["NETWORK"]),
                              ["NETWORK"], origin)
        totals, structural = align_network(daily.aggregates(a, data.stores), network[:, 0])
        preds["national_anchor"], checks["national_anchor"] = daily.allocate_days(a, totals, data.stores)
        checks["national_anchor"].update(structural)
    if "equal_mix" in needed:
        preds["equal_mix"] = (preds["long_calendar"] + preds["national_anchor"]) / 2
        checks["equal_mix"] = {"fixed_weights": [0.5, 0.5]}
    old = daily.aggregates(a, data.stores).reshape(-1, WEEK, len(store)).sum(axis=1)
    for name in choices:
        current = daily.aggregates(preds[name], data.stores).reshape(-1, WEEK, len(store)).sum(axis=1)
        np.testing.assert_allclose(current, old, rtol=1e-12, atol=1e-9)
        checks[name]["max_absolute_week_change"] = float(np.max(np.abs(current - old)))
    return {name: preds[name] for name in choices}, {name: checks[name] for name in choices}


def sources(archive, workspace, submission):
    prior = workspace / "store-day-profiles"
    dev = base.read_json(prior / "development.json")
    confirm = base.read_json(prior / "confirmation.json")
    lock = prior / "confirmation_lock.json"
    manifest = base.read_json(submission / "manifest.json")
    assert confirm["promote"] and dev["selected"] == confirm["candidate"] == "calendar_ridge"
    assert confirm["prediction_lock_sha256"] == base.digest(lock)
    assert base.read_json(lock)["development_sha256"] == base.digest(prior / "development.json")
    assert base.digest(submission / "submission.csv") == manifest["submission_sha256"]
    assert manifest["historical_confirmation_sha256"] == base.digest(prior / "confirmation.json")
    assert dev["signatures"]["archive_sha256"] == base.digest(archive)
    assert dev["signatures"]["code_sha256"] == base.digest(ROOT / "run_store_day_profiles.py")
    assert dev["predictions_sha256"] == base.digest(prior / "development_predictions.npz")
    return dev, {
        "archive_sha256": base.digest(archive), "baseline_predictions_sha256": dev["predictions_sha256"],
        "baseline_submission_sha256": manifest["submission_sha256"],
        "question_sha256": base.digest(QUESTION_PATH), "code_sha256": base.digest(Path(__file__)),
    }


def decision(windows):
    records = {}
    for name in CANDIDATES:
        gains = [w["scores"]["A"]["wrmsse"] - w["scores"][name]["wrmsse"] for w in windows]
        average = float(np.mean(gains))
        wins = sum(g > 0 for g in gains)
        stress = next(g for w, g in zip(windows, gains, strict=True) if w["origin"] == QUESTION["stress_origin"])
        records[name] = {"gains": gains, "average": average, "wins": wins, "stress_gain": stress,
                         "passes": average >= QUESTION["minimum_mean_gain"]
                         and wins >= QUESTION["minimum_winning_windows"] and stress >= -QUESTION["maximum_stress_loss"]}
    eligible = [name for name in CANDIDATES if records[name]["passes"]]
    return max(eligible, key=lambda name: records[name]["average"], default=None), records


def develop(archive, workspace, submission, directory):
    result = directory / "development.json"
    if result.exists():
        raise ValueError("Choose an empty output directory")
    old, stamps = sources(archive, workspace, submission)
    data = base.Data(archive)
    assert data.dates(QUESTION["confirmation_origin"]) == tuple(QUESTION["confirmation_dates"])
    windows, saved = [], {}
    with np.load(workspace / "store-day-profiles/development_predictions.npz") as prior:
        for origin, ref in zip(QUESTION["development_origins"], old["windows"], strict=True):
            assert origin == ref["origin"]
            a = prior[f"d_{origin}_calendar_ridge"]
            forecasts, checks = forecast(data, origin, a, CANDIDATES)
            if not windows:
                future = data.history[origin:].copy()
                try:
                    data.history[origin:] = 1000000
                    rerun, _ = forecast(data, origin, a, CANDIDATES)
                    for name in CANDIDATES:
                        np.testing.assert_array_equal(rerun[name], forecasts[name])
                finally:
                    data.history[origin:] = future
            scored = seasonal.score(archive, data, origin, {"A": a, **forecasts})
            assert abs(scored["scores"]["A"]["wrmsse"] - ref["scores"]["calendar_ridge"]["wrmsse"]) < 1e-10
            scored.update({"constraints": checks, "training_snapshots": len(older_origins(origin))})
            windows.append(scored)
            saved.update({f"d_{origin}_{name}": p for name, p in forecasts.items()})
            print(f"d_{origin}", {k: round(s["wrmsse"], 8) for k, s in scored["scores"].items()}, flush=True)
    predictions = directory / "development_predictions.npz"
    np.savez_compressed(predictions, **saved)
    selected, summary = decision(windows)
    base.write_json(result, {"sources": stamps, "windows": windows, "selected": selected, "selection": summary,
                             "predictions_sha256": base.digest(predictions), "future_sales_perturbation_passed": True})
    print("Selected", selected, flush=True)


def confirm(archive, workspace, submission, directory):
    output = directory / "confirmation.json"
    if output.exists():
        raise ValueError("Confirmation outcome already recorded")
    _, stamps = sources(archive, workspace, submission)
    dev_path = directory / "development.json"
    dev = base.read_json(dev_path)
    assert stamps == dev["sources"]
    assert base.digest(directory / "development_predictions.npz") == dev["predictions_sha256"]
    selected = dev["selected"]
    if selected is None:
        base.write_json(output, {"status": "no_eligible_candidate", "promote": False,
                                 "development_sha256": base.digest(dev_path)})
        return
    origin = QUESTION["confirmation_origin"]
    data = base.Data(archive)
    raw, _ = seasonal.fit_seasonal(data, origin)
    a, _ = daily.allocate_days(raw, daily.profiles(data, origin, ["calendar_ridge"])["calendar_ridge"], data.stores)
    fitted, checks = forecast(data, origin, a, [selected])
    predicted = {"A": a, selected: fitted[selected]}
    saved = directory / "confirmation_predictions.npz"
    np.savez_compressed(saved, **predicted)
    lock = directory / "confirmation_lock.json"
    base.write_json(lock, {"development_sha256": base.digest(dev_path), "predictions_sha256": base.digest(saved),
                           "selected": selected})
    support, exclusions, _, _ = scoring_support(data, origin)
    truth = data.history[origin:origin + HORIZON]
    scores = {name: data.metrics.evaluate(support, truth, p) for name, p in predicted.items()}
    gain = scores["A"]["wrmsse"] - scores[selected]["wrmsse"]
    base.write_json(output, {
        "status": "scored", "origin": origin, "dates": data.dates(origin), "selected": selected,
        "scores": scores, "gain": gain, "promote": gain >= QUESTION["minimum_confirmation_gain"],
        "lock_sha256": base.digest(lock), "exclusions": exclusions, "constraints": checks,
    })
    print(f"Confirmation gain {gain:+.8f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["develop", "confirm"])
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--submission", type=Path, default=ROOT / "calendar-submission-a")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "network-day")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (develop if args.phase == "develop" else confirm)(args.archive, args.workspace, args.submission, args.out_dir)


if __name__ == "__main__":
    main()
