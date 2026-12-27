"""Explain the independent store-volume result on its already scored holdout."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import run_experiment as base
import run_incumbent_store_timing as trial
import run_independent_store_volume as upper
from run_network_gap_details import portions
from run_store_day_profiles import aggregates
from run_store_timing_diagnostic import adjust_store_totals
from run_store_weekday_change import fitting_view
from score_round02_confirmation import scoring_support


def audit(archive, outputs):
    result_file = outputs / "M5-incumbent-store-timing-confirmation.json"
    result = base.read_json(result_file)
    run = trial.ROOT / "incumbent-store-timing"
    lock = run / "confirmation_lock.json"
    frozen = base.read_json(lock)
    path = run / "confirmation_predictions.npz"
    assert result["lock_sha256"] == base.digest(lock)
    assert frozen["predictions_sha256"] == base.digest(path)
    assert frozen["selection_sha256"] == base.digest(outputs / "M5-incumbent-store-timing-results.json")
    arm = frozen["arm"]
    origin = result["origin"]
    with np.load(path) as saved:
        baseline, blend = saved["A"], saved[arm]

    data = base.Data(archive)
    totals, _ = upper.fit_upper(fitting_view(data, origin), origin)
    np.testing.assert_array_equal(blend, trial.apply_correction(baseline, totals, data.stores, arm))
    timing = trial.apply_correction(baseline, totals, data.stores, "timing")
    volume = adjust_store_totals(baseline, blend, data.stores, width=7)
    forecasts = {"A": baseline, "frozen_blend": blend, "timing_only": timing, "weekly_volume_only": volume}
    actual = data.history[origin:origin + base.HORIZON]
    prepared, exclusions, _, _ = scoring_support(data, origin)
    assert exclusions == result["excluded_undefined_scale"]
    scores = {name: data.metrics.evaluate(prepared, actual, point) for name, point in forecasts.items()}
    assert scores["A"] == result["scores"]["A"] and scores["frozen_blend"] == result["scores"][arm]
    loss = portions(actual, blend, prepared) - portions(actual, baseline, prepared)
    assert abs(loss.sum() + result["gain"][arm]) < 1e-12
    daily = []
    for lead, day in enumerate(data.calendar.iloc[origin:origin + base.HORIZON].itertuples(index=False)):
        events = [event for event in (day.event_name_1, day.event_name_2) if pd.notna(event)]
        current = baseline[lead].sum()
        modified = blend[lead].sum()
        qty = int(actual[lead].sum())
        daily.append({"date": day.date, "lead": lead + 1, "events": events, "actual_network_sales": qty,
                      "baseline_error_units": float(current - qty), "blend_error_units": float(modified - qty),
                      "frozen_blend_loss_contribution": float(loss[lead])})
    store_day = {name: float(np.abs(aggregates(point - actual, data.stores)).mean())
                 for name, point in forecasts.items()}
    base.write_json(outputs / "M5-incumbent-store-timing-postmortem.json", {
        "scope": "Retrospective diagnosis of an already scored holdout. The extra arms are explanatory only.",
        "origin": origin, "confirmation_sha256": base.digest(result_file), "scores": scores,
        "store_day_mae_units": store_day, "days": daily,
        "loss_by_week": loss.reshape(4, 7).sum(axis=1).tolist(),
    })
    print({name: row["wrmsse"] for name, row in scores.items()}, flush=True)
    for day in sorted(daily, key=lambda day: day["frozen_blend_loss_contribution"], reverse=True)[:5]:
        print(day, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=trial.ROOT / "data/m5.zip")
    parser.add_argument("--outputs", type=Path, required=True)
    args = parser.parse_args()
    audit(args.archive, args.outputs)


if __name__ == "__main__":
    main()
