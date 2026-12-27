"""Screen store volume changes on already observed years before a new holdback."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np

import run_experiment as base
import run_network_day as network
import run_round04 as seasonal
import run_store_day_profiles as daily
from run_bottleneck_audit import score_context
from score_round02_confirmation import scoring_support


ROOT = Path(__file__).resolve().parent
QUESTION_PATH = ROOT / "cross_year_question.json"
QUESTION = base.read_json(QUESTION_PATH)
HORIZON = base.HORIZON
WEEK = daily.WEEK
CHOICES = QUESTION["order"]


def weekly_shape(point):
    block = point.reshape(-1, WEEK, point.shape[1])
    return np.divide(block, block.sum(axis=1, keepdims=True),
                     out=np.full_like(block, 1 / WEEK), where=block.sum(axis=1, keepdims=True) > 0).reshape(point.shape)


def adaptive_weekdays(totals, data, names, states, origin):
    spec = QUESTION["adaptation"]
    weekdays = data.calendar["wday"].to_numpy(dtype=np.int64)
    true_share = np.zeros((WEEK, len(names)))
    fitted_share = np.zeros_like(true_share)
    for distance in spec["historical_holdbacks"]:
        anchor = origin - distance
        assert anchor + HORIZON <= origin
        estimate = network.fit_profile(totals[:anchor], data.calendar, names, states, anchor)
        actual = totals[anchor:anchor + HORIZON]
        dates = weekdays[anchor:anchor + HORIZON] - 1
        np.add.at(true_share, dates, weekly_shape(actual))
        np.add.at(fitted_share, dates, weekly_shape(estimate))
    ratio = np.divide(true_share, fitted_share, out=np.ones_like(true_share), where=fitted_share > 0)
    shrink = spec["ratio_share"]
    multiplier = (1 - shrink) + shrink * np.clip(ratio, *spec["ratio_clip"])
    return multiplier[weekdays[origin:origin + HORIZON] - 1]


def update_weekly_volume(a, profile, stores):
    updated = a.copy()
    blend = QUESTION["weekly_model_share"]
    for index, columns in enumerate(stores):
        current = a[:, columns]
        old = current.sum(axis=1).reshape(-1, WEEK).sum(axis=1)
        proposal = profile[:, index].reshape(-1, WEEK).sum(axis=1)
        target = (1 - blend) * old + blend * proposal
        if np.any((old == 0) & (target > 0)):
            raise ValueError("Cannot rescale a week without any predicted sales")
        ratio = np.divide(target, old, out=np.ones_like(old), where=old > 0)
        changed = current * np.repeat(ratio, WEEK)[:, None]
        np.testing.assert_allclose(changed.sum(axis=1).reshape(-1, WEEK).sum(axis=1),
                                   target, rtol=1e-12, atol=1e-9)
        updated[:, columns] = changed
    return updated


def candidate_forecasts(data, origin, a, names):
    output = {}
    if "network_day" in names:
        forecast, _ = network.forecast(data, origin, a, ["national_anchor"])
        output["network_day"] = forecast["national_anchor"]
    if set(names) - {"network_day"}:
        store = np.array([data.panel["store_id"].iat[positions[0]] for positions in data.stores], dtype=str)
        state = [data.panel["state_id"].iat[positions[0]] for positions in data.stores]
        totals = daily.aggregates(data.history[:origin], data.stores)
        long = network.fit_profile(totals, data.calendar, store, state, origin)
        if "long_day" in names:
            output["long_day"] = daily.allocate_days(a, long, data.stores)[0]
        if "adapted_day" in names:
            recency = adaptive_weekdays(totals, data, store, state, origin)
            output["adapted_day"] = daily.allocate_days(a, long * recency, data.stores)[0]
        if "weekly_volume" in names:
            output["weekly_volume"] = update_weekly_volume(a, long, data.stores)
    return {name: output[name] for name in names}


def stamp(archive, workspace, submission):
    profile = workspace / "store-day-profiles"
    ridge = base.read_json(profile / "development.json")
    prior = base.read_json(profile / "confirmation.json")
    manifest = base.read_json(submission / "manifest.json")
    assert prior["promote"] and prior["candidate"] == "calendar_ridge"
    assert prior["prediction_lock_sha256"] == base.digest(profile / "confirmation_lock.json")
    assert base.digest(submission / "submission.csv") == manifest["submission_sha256"]
    assert manifest["historical_confirmation_sha256"] == base.digest(profile / "confirmation.json")
    archive_hash = base.digest(archive)
    assert ridge["signatures"]["archive_sha256"] == archive_hash
    files = [
        ("store-day-profiles", "development_predictions.npz", ridge["predictions_sha256"]),
        ("store-day-profiles", "confirmation_predictions.npz",
         base.read_json(profile / "confirmation_lock.json")["predictions_sha256"]),
        ("network-day", "confirmation_predictions.npz",
         base.read_json(workspace / "network-day/confirmation_lock.json")["predictions_sha256"]),
        ("round04", "confirmation_predictions.npz",
         base.read_json(workspace / "round04/confirmation_lock.json")["prediction_sha256"]),
    ]
    keys = ("calendar_dev", "calendar_check", "network_check", "round04_check")
    refs = {}
    for key, (folder, file, expected) in zip(keys, files, strict=True):
        path = workspace / folder / file
        assert base.digest(path) == expected
        refs[key] = {"relative_path": f"{folder}/{file}", "sha256": expected}
    return refs, {
        "archive_sha256": archive_hash, "current_submission_sha256": manifest["submission_sha256"],
        "code_sha256": base.digest(Path(__file__)), "question_sha256": base.digest(QUESTION_PATH),
        "model_source_sha256": {name: base.digest(ROOT / name) for name in (
            "run_experiment.py", "m5_metrics.py", "run_round04.py", "run_store_day_profiles.py",
            "run_network_day.py", "score_round02_confirmation.py",
        )},
    }


def saved_baseline(data, origin, cached):
    if origin == 1185:
        return cached["network_check"]["A"]
    if origin == 1213:
        a = cached["round04_check"]["seasonal"]
        return daily.allocate_days(a, daily.profiles(data, origin, ["calendar_ridge"])["calendar_ridge"], data.stores)[0]
    if origin == 1521:
        return cached["calendar_check"]["changed"]
    return cached["calendar_dev"][f"d_{origin}_calendar_ridge"]


def score(archive, data, origin, predictions):
    exclusions = []
    if origin in (1185, 1213, 1521, QUESTION["confirmation_origin"]):
        prepared, exclusions, _, _ = scoring_support(data, origin)
    else:
        prepared, _ = score_context(archive, data, origin)
    target = data.history[origin:origin + HORIZON]
    scores = {}
    for key, point in predictions.items():
        assert point.shape == target.shape and np.isfinite(point).all() and (point >= 0).all()
        scores[key] = data.metrics.evaluate(prepared, target, point)
    return {"origin": origin, "dates": data.dates(origin), "scores": scores, "exclusions": exclusions}


def choose(windows):
    results = {}
    for name in CHOICES:
        year_gains = {}
        for year, origins in QUESTION["development_origins_by_year"].items():
            deltas = [case["scores"]["A"]["wrmsse"] - case["scores"][name]["wrmsse"]
                      for case in windows if case["origin"] in origins]
            assert len(deltas) == len(origins)
            year_gains[year] = float(np.mean(deltas))
        overall = float(np.mean(list(year_gains.values())))
        wins = sum(x > 0 for x in year_gains.values())
        results[name] = {
            "year_gains": year_gains, "year_macro_gain": overall, "improved_years": wins,
            "passes": overall >= QUESTION["minimum_year_macro_gain"] and wins >= QUESTION["minimum_improved_years"]
            and min(year_gains.values()) >= -QUESTION["maximum_year_mean_loss"],
        }
    eligible = [name for name in CHOICES if results[name]["passes"]]
    return max(eligible, key=lambda name: results[name]["year_macro_gain"], default=None), results


def develop(archive, workspace, submission, output):
    report = output / "development.json"
    if report.exists():
        raise ValueError("Use a fresh directory")
    refs, info = stamp(archive, workspace, submission)
    data = base.Data(archive)
    assert data.dates(QUESTION["confirmation_origin"]) == tuple(QUESTION["confirmation_dates"])
    windows, payload = [], {}
    with ExitStack() as resources:
        cached = {key: resources.enter_context(np.load(workspace / value["relative_path"])) for key, value in refs.items()}
        for origins in QUESTION["development_origins_by_year"].values():
            for origin in origins:
                a = saved_baseline(data, origin, cached)
                changed = candidate_forecasts(data, origin, a, CHOICES)
                if not windows:
                    original = data.history[origin:].copy()
                    try:
                        data.history[origin:] = 1000000
                        rerun = candidate_forecasts(data, origin, a, CHOICES)
                        for name in CHOICES:
                            np.testing.assert_array_equal(changed[name], rerun[name])
                    finally:
                        data.history[origin:] = original
                metrics = score(archive, data, origin, {"A": a, **changed})
                windows.append(metrics)
                payload.update({f"d_{origin}_{name}": point for name, point in changed.items()})
                print(f"d_{origin}", {name: round(s["wrmsse"], 7) for name, s in metrics["scores"].items()}, flush=True)
    selected, summary = choose(windows)
    predictions = output / "development_predictions.npz"
    np.savez_compressed(predictions, **payload)
    base.write_json(report, {"refs": refs, "signatures": info, "predictions_sha256": base.digest(predictions),
                             "windows": windows, "selected": selected, "selection": summary,
                             "future_sales_perturbation_passed": True})
    print("Selected", selected, flush=True)


def confirm(archive, workspace, submission, output):
    result = output / "confirmation.json"
    if result.exists():
        raise ValueError("Confirmation already recorded")
    dev_path = output / "development.json"
    dev = base.read_json(dev_path)
    refs, info = stamp(archive, workspace, submission)
    assert refs == dev["refs"] and info == dev["signatures"]
    assert dev["predictions_sha256"] == base.digest(output / "development_predictions.npz")
    selected = dev["selected"]
    if selected is None:
        base.write_json(result, {"status": "no_eligible_candidate", "promote": False,
                                 "development_sha256": base.digest(dev_path)})
        print("Fresh confirmation remains unused", flush=True)
        return
    data = base.Data(archive)
    origin = QUESTION["confirmation_origin"]
    raw, _ = seasonal.fit_seasonal(data, origin)
    a, _ = daily.allocate_days(raw, daily.profiles(data, origin, ["calendar_ridge"])["calendar_ridge"], data.stores)
    changed = candidate_forecasts(data, origin, a, [selected])[selected]
    frozen = output / "confirmation_predictions.npz"
    np.savez_compressed(frozen, A=a, **{selected: changed})
    lock = output / "confirmation_lock.json"
    base.write_json(lock, {"development_sha256": base.digest(dev_path),
                           "predictions_sha256": base.digest(frozen), "selected": selected})
    assessment = score(archive, data, origin, {"A": a, selected: changed})
    gain = assessment["scores"]["A"]["wrmsse"] - assessment["scores"][selected]["wrmsse"]
    base.write_json(result, {"status": "scored", "lock_sha256": base.digest(lock), "selected": selected,
                             "assessment": assessment, "gain": gain,
                             "promote": gain >= QUESTION["minimum_confirmation_gain"]})
    print(f"Confirmation gain: {gain:+.8f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["develop", "confirm"])
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--submission", type=Path, default=ROOT / "calendar-submission-a")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "cross-year")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (develop if args.phase == "develop" else confirm)(args.archive, args.workspace, args.submission, args.out_dir)


if __name__ == "__main__":
    main()
