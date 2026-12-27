"""Test independent aggregate day forecasts on the 13-snapshot incumbent."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

import run_experiment as base
import run_history_extension as history
import run_independent_store_volume as upper
import run_store_day_mix as mix
import run_target_relative_lags as reference
from run_store_day_profiles import aggregates
from run_store_weekday_change import fitting_view
from run_tweedie_trial import save_predictions


ROOT = Path(__file__).resolve().parent
ARMS = ("timing", "volume_and_timing")
CONFIRMATION_ORIGIN = 1787
CONFIRMATION_DATES = ("2015-12-21", "2016-01-17")
RULES = {"primary_origins": [1213, 1577], "stress_origins": [1605, 1675],
         "minimum_primary_mean_gain": 0.005, "maximum_stress_loss": 0.010,
         "minimum_confirmation_gain": 0.005, "confirmation_origin": CONFIRMATION_ORIGIN,
         "confirmation_dates": CONFIRMATION_DATES, "blend_share": upper.Q["blend_share"],
         "selection": "among eligible arms, highest primary mean gain, then timing in a tie"}


def signature(archive, outputs):
    return {"incumbent": reference.stamp(archive, outputs), "code_sha256": base.digest(Path(__file__)),
            "aggregate_model": upper.stamp(archive, ROOT, outputs)}


def apply_correction(point, totals, stores, arm):
    if arm == "volume_and_timing":
        return upper.blend(point, totals, stores)
    if arm != "timing":
        raise ValueError(f"Unknown correction {arm}")
    store_totals = aggregates(point, stores)
    weekly = store_totals.reshape(4, 7, -1).sum(axis=1, keepdims=True)
    by_week = totals.reshape(4, 7, -1)
    aligned = by_week * (weekly / by_week.sum(axis=1, keepdims=True))
    result = upper.blend(point, aligned.reshape(totals.shape), stores)
    np.testing.assert_allclose(aggregates(result, stores).reshape(4, 7, -1).sum(axis=1, keepdims=True),
                               weekly, rtol=1e-12, atol=1e-9)
    return result


def develop(archive, outputs, signed):
    result = outputs / "M5-incumbent-store-timing-results.json"
    if result.exists():
        raise ValueError("Selection already frozen")
    data = base.Data(archive)
    rows = []
    for origin in [*RULES["primary_origins"], *RULES["stress_origins"]]:
        point, expected, checksum = reference.archived_baseline(origin, signed["incumbent"])
        totals, timing = upper.fit_upper(fitting_view(data, origin), origin)
        forecasts = {"A": point, **{arm: apply_correction(point, totals, data.stores, arm) for arm in ARMS}}
        row = history.assess(archive, data, origin, forecasts)
        assert abs(row["scores"]["A"]["wrmsse"] - expected) < 1e-12
        rows.append({**row, "aggregate_timing": timing, "baseline_predictions_sha256": checksum})
    summary = {}
    for arm in ARMS:
        gains = [row["gain"][arm] for row in rows]
        primary = gains[:len(RULES["primary_origins"])]
        stress = gains[len(primary):]
        qualified = (min(primary) > 0 and mean(primary) >= RULES["minimum_primary_mean_gain"]
                     and min(stress) >= -RULES["maximum_stress_loss"])
        summary[arm] = {"primary_mean_gain": mean(primary), "stress_gains": stress, "qualified": qualified}
    selected = max((arm for arm in ARMS if summary[arm]["qualified"]),
                   key=lambda arm: summary[arm]["primary_mean_gain"], default=None)
    base.write_json(result, {"rules": RULES, "stamps": signed, "windows": rows, "summary": summary,
                             "selected": selected})
    print(f"Selected {selected}; {summary}", flush=True)


def confirm(archive, outputs, run, signed):
    selection = outputs / "M5-incumbent-store-timing-results.json"
    result = outputs / "M5-incumbent-store-timing-confirmation.json"
    decision = base.read_json(selection)
    arm = decision["selected"]
    assert arm in ARMS and decision["stamps"] == signed
    if result.exists():
        raise ValueError("Confirmation already scored")
    origin = CONFIRMATION_ORIGIN
    assert origin >= max(RULES["stress_origins"]) + base.HORIZON
    data = base.Data(archive)
    assert data.dates(origin) == CONFIRMATION_DATES
    visible = fitting_view(data, origin)
    points, baseline_time = history.fit_span(visible, origin, reference.QUESTION["snapshots"])
    totals, upper_time = upper.fit_upper(visible, origin)
    point = mix.daily_mix(points, data.stores)
    forecasts = {"A": point, arm: apply_correction(point, totals, data.stores, arm)}
    checksum = save_predictions(run / "confirmation_predictions.npz", forecasts)
    lock = run / "confirmation_lock.json"
    base.write_json(lock, {"predictions_sha256": checksum, "selection_sha256": base.digest(selection),
                           "stamps": signed, "arm": arm})
    row = history.assess(archive, data, origin, forecasts)
    promote = row["gain"][arm] >= RULES["minimum_confirmation_gain"]
    base.write_json(result, {**row, "promote": promote, "lock_sha256": base.digest(lock),
                             "baseline_timing": baseline_time, "aggregate_timing": upper_time})
    print(f"Promote {promote}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("develop", "confirm"))
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "incumbent-store-timing")
    parser.add_argument("--outputs", type=Path, required=True)
    args = parser.parse_args()
    signed = signature(args.archive, args.outputs)
    if args.phase == "develop":
        develop(args.archive, args.outputs, signed)
    else:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        confirm(args.archive, args.outputs, args.out_dir, signed)


if __name__ == "__main__":
    main()
