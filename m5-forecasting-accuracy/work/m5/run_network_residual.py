"""Calibrate the incumbent forecast's national day shares with rolling residuals."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

import cache_network_residual_inputs as cache
import run_boosting_rounds as curve
import run_experiment as base
import run_same_event_calibration as event_trial
import run_store_day_mix as mix
from run_network_day import align_network
from run_network_gap_details import portions
from run_store_day_profiles import aggregates, allocate_days
from run_store_weekday_change import fitting_view
from run_tweedie_trial import save_predictions
from score_round02_confirmation import scoring_support


ROOT = Path(__file__).resolve().parent
QUESTION = cache.QUESTION
HORIZON = base.HORIZON
EVENT_TYPES = ("Cultural", "National", "Religious", "Sporting")


def stamps(archive, workspace, outputs):
    evidence = outputs / "M5-store-day-shape-audit.json"
    audit = base.read_json(evidence)
    receipt = outputs / "M5-store-day-mix-kaggle-result.json"
    assert audit["receipt_sha256"] == base.digest(receipt)
    return {"baseline": event_trial.stamp(archive, workspace, outputs),
            "cache": cache.signature(archive, workspace, outputs), "code_sha256": base.digest(Path(__file__)),
            "shape_diagnostic_sha256": base.digest(evidence),
            "reconciliation_sha256": base.digest(ROOT / "run_network_day.py")}


def features(data, origin, predicted_store):
    calendar = data.calendar
    window = calendar.iloc[origin:origin+HORIZON]
    day = window.date.str[-2:].astype(int).to_numpy()
    dow = window.wday.to_numpy(dtype=int)
    weekend = np.isin(dow, [1, 2])
    state = [data.panel.state_id.iloc[columns[0]] for columns in data.stores]
    snap = window[[f"snap_{name}" for name in state]].to_numpy(dtype=np.float64)
    volumes = predicted_store.reshape(-1, 7, len(state)).sum(axis=1)
    store_weights = volumes / volumes.sum(axis=1, keepdims=True)
    snap_coverage = (snap * np.repeat(store_weights, 7, axis=0)).sum(axis=1)
    columns = [np.ones(HORIZON), *(dow == index for index in range(1, 8)),
               *((day-1)//7 == index for index in range(5)), snap_coverage]
    day_index = np.arange(origin, origin + HORIZON)
    for offset in (-1, 0, 1):
        named = calendar.iloc[day_index + offset][["event_type_1", "event_type_2"]]
        for event in EVENT_TYPES:
            flag = named.eq(event).any(axis=1).to_numpy()
            columns.extend((flag, flag & weekend))
    return np.column_stack(columns)


def log_weekly_shares(daily):
    # One unit protects the log when the entire network is closed on a day.
    weeks = daily.reshape(-1, 7) + 1.0
    return np.log(weeks / weeks.sum(axis=1, keepdims=True)).ravel()


def fit_residual(data, origin, run, cache_stamp):
    assert data.history.shape[0] == origin
    anchors = cache.anchors(origin)
    design, response, sources = [], [], {}
    for anchor in anchors:
        assert anchor + HORIZON <= origin
        prediction, entry = cache.load_totals(run, anchor, cache_stamp)
        truth = data.history[anchor:anchor + HORIZON].sum(axis=1)
        design.append(features(data, anchor, prediction))
        response.append(log_weekly_shares(truth) - log_weekly_shares(prediction.sum(axis=1)))
        sources[str(anchor)] = entry["store_totals_sha256"]
    x = np.concatenate(design)
    y = np.concatenate(response)
    penalty = np.eye(x.shape[1]) * QUESTION["ridge_penalty"]
    penalty[0, 0] = 0
    coefficients = np.linalg.solve(x.T @ x + penalty, x.T @ y)
    return coefficients, {"anchors": sources, "training_days": len(y), "feature_count": x.shape[1]}


def capped_target(original, log_correction):
    limit = QUESTION["maximum_network_day_change"]
    ranges = [np.log1p(-limit), np.log1p(limit)]
    volumes = original.reshape(-1, 7)
    multiplier = np.exp(np.clip(log_correction, *ranges)).reshape(-1, 7)
    weekly_normalization = (volumes * multiplier).sum(axis=1) / volumes.sum(axis=1)
    offset = multiplier / weekly_normalization[:, None] - 1
    shrink = np.maximum(1.0, np.abs(offset).max(axis=1) / limit)
    target = volumes * (1 + offset / shrink[:, None])
    np.testing.assert_allclose(target.sum(axis=1), volumes.sum(axis=1), rtol=1e-12, atol=1e-9)
    assert np.max(np.abs(target / volumes - 1)) <= limit + 1e-12
    return target.ravel()


def calibrate(data, origin, baseline, run, cache_stamp):
    assert len(data.history) == origin
    original = aggregates(baseline, data.stores)
    model, checks = fit_residual(data, origin, run, cache_stamp)
    log_delta = features(data, origin, original) @ model
    target = capped_target(original.sum(axis=1), log_delta)
    adjusted, margins = align_network(original, target)
    candidate, preserved = allocate_days(baseline, adjusted, data.stores)
    result = aggregates(candidate, data.stores)
    np.testing.assert_allclose(result.sum(axis=1), target, rtol=1e-12, atol=1e-9)
    return candidate, {**checks, **margins, **preserved, "target_national": target.tolist(),
        "maximum_abs_national_day_change": float(np.max(np.abs(target / original.sum(axis=1) - 1))),
        "ridge_coefficients": model.tolist()}


def evaluate(data, origin, point):
    prepared, exclusions, _, _ = scoring_support(data, origin)
    actual = data.history[origin:origin + HORIZON]
    scores = {arm: data.metrics.evaluate(prepared, actual, prediction) for arm, prediction in point.items()}
    gain = scores["A"]["wrmsse"] - scores["B"]["wrmsse"]
    daily = portions(actual, point["A"], prepared) - portions(actual, point["B"], prepared)
    assert abs(float(daily.sum()) - gain) < 1e-12
    days = data.calendar.iloc[origin-1:origin+HORIZON+1]
    event = days[["event_name_1", "event_name_2"]].notna().any(axis=1).to_numpy()
    nearby = event[:-2] | event[1:-1] | event[2:]
    return {"origin": origin, "dates": data.dates(origin), "scores": scores, "gain": gain,
            "event_or_adjacent_gain": float(daily[nearby].sum()), "other_day_gain": float(daily[~nearby].sum()),
            "daily_gain": [{"date": date, "gain": float(value), "event_or_adjacent": bool(flag)}
                           for date, value, flag in zip(days.date.iloc[1:-1], daily, nearby, strict=True)],
            "excluded_undefined_scale": exclusions}


def develop(archive, workspace, outputs, run, signed):
    file = run / "development.json"
    if file.exists():
        raise ValueError("Development decision already frozen")
    data = base.Data(archive)
    source = workspace / "boosting-rounds"
    reversal = base.read_json(outputs / "M5-boosting-reversal-audit.json")
    refs = {row["origin"]: row["scores"]["001"]["wrmsse"] for row in reversal["windows"]}
    rows = []
    for origin in cache.DEVELOPMENT:
        path = source / f"d_{origin}_predictions.npz"
        locked = base.read_json(source / f"d_{origin}.json")
        assert locked["stamps"] == signed["cache"]["round_one"]
        assert base.digest(path) == locked["predictions_sha256"]
        with np.load(path) as initial:
            a = mix.daily_mix(initial, data.stores)
        b, details = calibrate(fitting_view(data, origin), origin, a, run, signed["cache"])
        points = {"A": a, "B": b}
        row = evaluate(data, origin, points)
        assert abs(row["scores"]["A"]["wrmsse"] - refs[origin]) < 1e-12
        checksum = save_predictions(run / f"d_{origin}_predictions.npz", points)
        row.update(calibration=details, predictions_sha256=checksum)
        rows.append(row)
        print(f"d{origin} {row['scores']['A']['wrmsse']:.8f} -> {row['scores']['B']['wrmsse']:.8f}; "
              f"gain {row['gain']:+.8f}", flush=True)
    primary = [row["gain"] for row in rows if row["origin"] in QUESTION["primary_origins"]]
    stress = next(row["gain"] for row in rows if row["origin"] == QUESTION["stress_origin"])
    advance = min(primary) > 0 and mean(primary) >= QUESTION["minimum_primary_mean_gain"] and stress >= -QUESTION["maximum_stress_loss"]
    base.write_json(file, {"question": QUESTION, "stamps": signed, "windows": rows,
        "primary_mean_gain": mean(primary), "stress_gain": stress, "advance": advance})
    print(f"Primary average {mean(primary):+.8f}; advance {advance}", flush=True)


def confirm(archive, run, signed):
    decision = run / "development.json"
    registered = base.read_json(decision)
    assert registered["advance"] and registered["stamps"] == signed
    for row in registered["windows"]:
        assert row["predictions_sha256"] == base.digest(run / f"d_{row['origin']}_predictions.npz")
    report = run / "confirmation.json"
    if report.exists():
        raise ValueError("Confirmation already scored")
    origin = QUESTION["confirmation_origin"]
    data = base.Data(archive)
    assert list(data.dates(origin)) == QUESTION["confirmation_dates"]
    lock = run / "confirmation_lock.json"
    forecast = run / "confirmation_predictions.npz"
    if lock.exists():
        sealed = base.read_json(lock)
        assert sealed["decision_sha256"] == base.digest(decision) and sealed["stamps"] == signed
        assert sealed["predictions_sha256"] == base.digest(forecast)
        with np.load(forecast) as saved:
            points = {arm: saved[arm] for arm in ("A", "B")}
    else:
        visible = fitting_view(data, origin)
        checks, timing = curve.forecast_checkpoints(visible, origin, [100, 200], 200)
        a = mix.daily_mix(checks, visible.stores)
        b, details = calibrate(visible, origin, a, run, signed["cache"])
        points = {"A": a, "B": b}
        checksum = save_predictions(forecast, points)
        sealed = {"decision_sha256": base.digest(decision), "stamps": signed,
                  "predictions_sha256": checksum, "calibration": details, "timing": timing}
        base.write_json(lock, sealed)
    row = evaluate(data, origin, points)
    row.update(calibration=sealed["calibration"], lock_sha256=base.digest(lock),
               promote=row["gain"] >= QUESTION["minimum_confirmation_gain"])
    base.write_json(report, row)
    print(f"d{origin} confirmation gain {row['gain']:+.8f}; promote {row['promote']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("develop", "confirm"))
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "network-residual")
    parser.add_argument("--outputs", type=Path, required=True)
    args = parser.parse_args()
    run = args.out_dir
    run.mkdir(exist_ok=True, parents=True)
    signed = stamps(args.archive, args.workspace, args.outputs)
    if args.phase == "develop":
        develop(args.archive, args.workspace, args.outputs, run, signed)
    else:
        confirm(args.archive, run, signed)


if __name__ == "__main__":
    main()
