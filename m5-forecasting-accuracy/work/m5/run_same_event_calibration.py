"""Test a single forecast-time same-event calibration for store-day volume."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np
import run_boosting_rounds as curve
import run_experiment as base
import run_store_day_mix as mix
import run_store_weekday_change as historical
from run_network_gap_details import portions
from run_store_day_profiles import aggregates, allocate_days
from run_tweedie_trial import save_predictions
from score_round02_confirmation import scoring_support


ROOT = Path(__file__).resolve().parent
QUESTION_FILE = ROOT / "same_event_calibration_question.json"
QUESTION = base.read_json(QUESTION_FILE)
ORIGINS = [*QUESTION["primary_origins"], QUESTION["stress_origin"]]
HORIZON = base.HORIZON


def stamp(archive, workspace, outputs):
    receipt_file = outputs / "M5-store-day-mix-kaggle-result.json"
    receipt = base.read_json(receipt_file)
    assert receipt["submission"]["privateScore"] == "0.62908"
    assert base.digest(outputs / receipt["submission"]["fileName"]) == receipt["submission_sha256"]
    signed = mix.stamps(archive, workspace, outputs)
    assert base.read_json(workspace / "store-day-mix/decision.json")["stamps"] == signed
    return {"baseline": signed, "receipt_sha256": base.digest(receipt_file), "code_sha256": base.digest(Path(__file__)),
            "question_sha256": base.digest(QUESTION_FILE),
            "source_code": {name: base.digest(ROOT / name) for name in ("run_store_day_profiles.py",
                            "run_network_gap_details.py", "score_round02_confirmation.py")}}


def event_profile(calendar, observed, forecast, origin):
    assert len(observed) == origin and len(forecast) == HORIZON
    names = calendar[["event_name_1", "event_name_2"]]
    weekdays = calendar["wday"].to_numpy()
    ordinary = names.isna().all(axis=1).to_numpy()
    window_days = np.arange(origin, origin + HORIZON)
    adjustment = forecast.copy()
    records = []
    for lead, day in enumerate(window_days):
        if ordinary[day]:
            continue
        events = sorted(set(names.iloc[day].dropna()))
        anchor = ordinary[window_days] & (weekdays[window_days] == weekdays[day])
        record = {"date": calendar.date.iloc[day], "events": events, "history": {}, "applied_stores": 0}
        records.append(record)
        if not anchor.any():
            continue
        ratios = []
        for name in events:
            matches = names.iloc[:origin].eq(name).any(axis=1).to_numpy()
            occurrences = np.flatnonzero(matches)[-QUESTION["historical_occurrences"]:]
            if len(occurrences) < QUESTION["historical_occurrences"]:
                continue
            record["history"][name] = calendar.date.iloc[occurrences].tolist()
            history_ratios = []
            for occurrence in occurrences:
                reference = np.flatnonzero(ordinary[:occurrence] & (weekdays[:occurrence] == weekdays[occurrence]))
                reference = reference[-QUESTION["ordinary_weekdays_before_each_occurrence"]:]
                if len(reference) < QUESTION["ordinary_weekdays_before_each_occurrence"]:
                    break
                normal = np.median(observed[reference], axis=0)
                history_ratios.append(np.divide(observed[occurrence], normal,
                                               out=np.full_like(normal, np.nan), where=normal > 0))
            if len(history_ratios) == len(occurrences):
                ratios.append(np.median(history_ratios, axis=0))
        if not ratios:
            continue
        ratios = np.asarray(ratios)
        valid_counts = np.isfinite(ratios).sum(axis=0)
        valid = valid_counts > 0
        event_multiplier = np.divide(np.nansum(ratios, axis=0), valid_counts,
                                     out=np.ones_like(forecast[lead]), where=valid)
        reference = np.median(forecast[anchor], axis=0)
        weight = QUESTION["event_adjustment_share"]
        adjustment[lead, valid] = (1 - weight) * forecast[lead, valid] + weight * (
            reference[valid] * event_multiplier[valid])
        record["applied_stores"] = int(valid.sum())
    return adjustment, records


def calibrate(data, origin, baseline):
    totals = aggregates(baseline, data.stores)
    observed = aggregates(data.history[:origin], data.stores)
    shape, records = event_profile(data.calendar, observed, totals, origin)
    candidate, checks = allocate_days(baseline, shape, data.stores)
    uses_adjustment = np.any(shape != totals, axis=1).reshape(-1, 7).any(axis=1)
    unmodified = ~np.repeat(uses_adjustment, 7)
    candidate[unmodified] = baseline[unmodified]
    corrected = aggregates(candidate, data.stores)
    np.testing.assert_allclose(corrected.reshape(-1, 7, len(data.stores)).sum(axis=1),
                               totals.reshape(-1, 7, len(data.stores)).sum(axis=1), rtol=1e-12, atol=1e-9)
    return candidate, {"event_dates": records, "changed_weeks": int(uses_adjustment.sum()), **checks}


def observe(archive, workspace, outputs, run, signed):
    destination = run / "development.json"
    if destination.exists():
        raise ValueError("Development decision already frozen")
    data = base.Data(archive)
    source = workspace / "boosting-rounds"
    audit = base.read_json(outputs / "M5-boosting-reversal-audit.json")
    references = {row["origin"]: row["scores"]["001"]["wrmsse"] for row in audit["windows"]}
    rows = []
    for origin in ORIGINS:
        recorded = base.read_json(source / f"d_{origin}.json")
        assert recorded["stamps"] == signed["baseline"]["initial_curve_stamps"]
        path = source / f"d_{origin}_predictions.npz"
        assert recorded["predictions_sha256"] == base.digest(path)
        with np.load(path) as forecast:
            baseline = mix.daily_mix(forecast, data.stores)
        changed, details = calibrate(data, origin, baseline)
        if origin == ORIGINS[0]:
            visible = historical.fitting_view(data, origin)
            replay, _ = calibrate(visible, origin, baseline)
            np.testing.assert_array_equal(changed, replay)
        prepared, exclusions, _, _ = scoring_support(data, origin)
        actual = data.history[origin:origin + HORIZON]
        scores = {name: data.metrics.evaluate(prepared, actual, point)
                  for name, point in (("A", baseline), ("B", changed))}
        assert abs(scores["A"]["wrmsse"] - references[origin]) < 1e-12
        gain = scores["A"]["wrmsse"] - scores["B"]["wrmsse"]
        contribution = portions(actual, baseline, prepared) - portions(actual, changed, prepared)
        assert abs(contribution.sum() - gain) < 1e-12
        dates = data.calendar.date.iloc[origin:origin+HORIZON].tolist()
        event_dates = {event["date"] for event in details["event_dates"]}
        details["daily_contribution_to_gain"] = [{"date": day, "gain": float(value), "event": day in event_dates}
                                                for day, value in zip(dates, contribution, strict=True)]
        checksum = save_predictions(run / f"d_{origin}_predictions.npz", {"A": baseline, "B": changed})
        rows.append({"origin": origin, "dates": data.dates(origin), "gain": gain, "scores": scores,
                     "details": details, "excluded_undefined_scale": exclusions, "prediction_sha256": checksum})
        print(f"d{origin} WRMSSE {scores['A']['wrmsse']:.8f} -> {scores['B']['wrmsse']:.8f}; gain {gain:+.8f}", flush=True)
    primary = [row["gain"] for row in rows if row["origin"] in QUESTION["primary_origins"]]
    stress = next(row["gain"] for row in rows if row["origin"] == QUESTION["stress_origin"])
    advance = min(primary) > 0 and mean(primary) >= QUESTION["minimum_primary_mean_gain"] and stress >= -QUESTION["maximum_stress_loss"]
    base.write_json(destination, {"stamps": signed, "question": QUESTION, "windows": rows,
        "primary_mean_gain": mean(primary), "stress_gain": stress, "advance": advance,
        "forecast_invariance_when_actuals_after_origin_removed": True})
    print(f"Primary mean gain {mean(primary):+.8f}; advance {advance}", flush=True)


def confirm(archive, run, signed):
    decision_file = run / "development.json"
    decision = base.read_json(decision_file)
    assert decision["stamps"] == signed and decision["advance"]
    for row in decision["windows"]:
        assert row["prediction_sha256"] == base.digest(run / f"d_{row['origin']}_predictions.npz")
    report = run / "confirmation.json"
    lock = run / "confirmation_lock.json"
    predictions = run / "confirmation_predictions.npz"
    if report.exists():
        raise ValueError("Confirmation already scored")
    data = base.Data(archive)
    origin = QUESTION["confirmation_origin"]
    assert list(data.dates(origin)) == QUESTION["confirmation_dates"]
    if lock.exists():
        locked = base.read_json(lock)
        assert locked["stamps"] == signed and locked["development_sha256"] == base.digest(decision_file)
        assert locked["prediction_sha256"] == base.digest(predictions)
        with np.load(predictions) as saved:
            points = {arm: saved[arm] for arm in ("A", "B")}
    else:
        visible = historical.fitting_view(data, origin)
        checkpoint, timing = curve.forecast_checkpoints(visible, origin, [100, 200], 200)
        a = mix.daily_mix(checkpoint, visible.stores)
        b, details = calibrate(visible, origin, a)
        assert sorted({name for record in details["event_dates"] for name in record["events"]}) == QUESTION["confirmation_events"]
        points = {"A": a, "B": b}
        checksum = save_predictions(predictions, points)
        locked = {"prediction_sha256": checksum, "development_sha256": base.digest(decision_file),
                  "stamps": signed, "details": details, "timing": timing}
        base.write_json(lock, locked)
    scores, exclusions, _ = historical.score(archive, data, origin, points)
    gain = scores["A"]["wrmsse"] - scores["B"]["wrmsse"]
    promote = gain >= QUESTION["minimum_confirmation_gain"]
    base.write_json(report, {"origin": origin, "dates": data.dates(origin), "scores": scores, "gain": gain,
        "details": locked["details"], "excluded_undefined_scale": exclusions, "promote": promote,
        "lock_sha256": base.digest(lock)})
    print(f"d{origin} confirmation gain {gain:+.8f}; promote {promote}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("develop", "confirm"))
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "same-event-calibration")
    parser.add_argument("--outputs", type=Path, required=True)
    args = parser.parse_args()
    run = args.out_dir
    run.mkdir(exist_ok=True, parents=True)
    signature = stamp(args.archive, args.workspace, args.outputs)
    if args.phase == "develop":
        observe(args.archive, args.workspace, args.outputs, run, signature)
    else:
        confirm(args.archive, run, signature)


if __name__ == "__main__":
    main()
