"""Attribute the frozen Tweedie confirmation error to dates and weekly means."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import run_experiment as base
from run_network_gap_details import portions
from score_round02_confirmation import scoring_support


ROOT = Path(__file__).resolve().parent


def weekly_total_error(truth, prediction):
    residual = (prediction - truth).sum(axis=1).reshape(-1, 7)
    means = residual.mean(axis=1, keepdims=True)
    level_mse = float(np.mean(means ** 2))
    shape_mse = float(np.mean((residual - means) ** 2))
    assert np.isclose(level_mse + shape_mse, np.mean(residual ** 2))
    return {"mean_forecast_minus_actual_units_per_day": float(residual.mean()),
            "week_mean_level_mse": level_mse, "within_week_centered_mse": shape_mse}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--run", type=Path, default=ROOT / "tweedie")
    args = parser.parse_args()
    evidence = args.run / "confirmation.json"
    result = base.read_json(evidence)
    lock_file = args.run / "confirmation_lock.json"
    lock = base.read_json(lock_file)
    prediction_file = args.run / "confirmation_predictions.npz"
    assert result["lock_sha256"] == base.digest(lock_file)
    assert lock["predictions_sha256"] == base.digest(prediction_file)
    assert lock["selection_sha256"] == base.digest(args.run / "cross_year.json")
    assert base.digest(args.archive) == base.CONFIG["dataset_sha256"]
    row = result["assessment"]
    origin = row["origin"]
    data = base.Data(args.archive)
    prepared, exclusions, _, _ = scoring_support(data, origin)
    assert exclusions == row["exclusions"]
    truth = data.history[origin:origin + base.HORIZON]
    with np.load(prediction_file) as source:
        forecasts = {name: source[name] for name in row["scores"]}
    daily = {name: portions(truth, point, prepared) for name, point in forecasts.items()}
    for name, values in daily.items():
        assert np.isclose(values.sum(), row["scores"][name]["wrmsse"], rtol=0, atol=1e-12)
    movement = daily["tweedie"] - daily["A"]
    dates = data.calendar.iloc[origin:origin + base.HORIZON]
    entries = [{"date": day.date, "event": None if pd.isna(day.event_name_1) else day.event_name_1,
                "tweedie_minus_poisson_wrmsse_contribution": float(delta),
                "actual_units": int(actual.sum()), "poisson_units": float(poisson.sum()),
                "tweedie_units": float(tweedie.sum())}
               for day, delta, actual, poisson, tweedie in zip(
                   dates.itertuples(index=False), movement, truth, forecasts["A"], forecasts["tweedie"],
                   strict=True)]
    weeks = [entries[start:start + 7] for start in range(0, len(entries), 7)]
    by_week = [{"dates": [week[0]["date"], week[-1]["date"]],
                "tweedie_minus_poisson_wrmsse_contribution": sum(
                    day["tweedie_minus_poisson_wrmsse_contribution"] for day in week)}
               for week in weeks]
    upper = ("Total", "State", "Store", "Category")
    upper_delta = -sum(row["gain_by_level"][name] for name in upper) / len(row["gain_by_level"])
    training_days = pd.concat([data.calendar.iloc[start:start + base.HORIZON]
                               for start in row["training_origins"]])
    events = sorted({entry["event"] for entry in entries if entry["event"] is not None})
    event_support = {name: int((training_days.event_name_1.eq(name)
                               | training_days.event_name_2.eq(name)).sum()) for name in events}
    base.write_json(args.run / "confirmation_diagnostics.json", {
        "scope": "Retrospective allocation of the already scored confirmation error.",
        "confirmation_sha256": base.digest(evidence), "week_contributions": by_week, "days": entries,
        "upper_layers": upper, "upper_layer_contribution_to_score_increase": upper_delta,
        "training_target_date_range": [training_days.date.iloc[0], training_days.date.iloc[-1]],
        "training_target_days_per_confirmation_event": event_support,
        "total_error_by_weekly_mean_and_shape": {name: weekly_total_error(truth, point)
                                                for name, point in forecasts.items()},
    })
    print("Week score changes", by_week, flush=True)


if __name__ == "__main__":
    main()
