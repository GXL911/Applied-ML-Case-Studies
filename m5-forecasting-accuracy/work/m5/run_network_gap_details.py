"""Attribute the already observed confirmation loss to forecast days."""

from pathlib import Path

import numpy as np
import pandas as pd

import run_experiment as base
from score_round02_confirmation import scoring_support


def portions(truth, prediction, prepared):
    residual = (truth - prediction).T
    all_levels = []
    for _, aggregation, multiplier in prepared:
        squared = (aggregation @ residual) ** 2
        divisor = len(truth) * np.sqrt(squared.mean(axis=1))
        contribution = np.divide(squared, divisor[:, None], out=np.zeros_like(squared),
                                 where=divisor[:, None] > 0)
        all_levels.append(multiplier @ contribution)
    return np.mean(all_levels, axis=0)


def main():
    root = Path(__file__).resolve().parent
    run = root / "network-day"
    result = base.read_json(run / "confirmation.json")
    lock_file = run / "confirmation_lock.json"
    lock = base.read_json(lock_file)
    assert result["lock_sha256"] == base.digest(lock_file)
    forecast_file = run / "confirmation_predictions.npz"
    assert lock["predictions_sha256"] == base.digest(forecast_file)
    origin = result["origin"]
    data = base.Data(root / "data/m5.zip")
    prepared, _, _, _ = scoring_support(data, origin)
    target = data.history[origin:origin + base.HORIZON]
    selected = result["selected"]
    with np.load(forecast_file) as frozen:
        baseline = portions(target, frozen["A"], prepared)
        candidate = portions(target, frozen[selected], prepared)
    assert np.isclose(baseline.sum(), result["scores"]["A"]["wrmsse"], atol=1e-12)
    assert np.isclose(candidate.sum(), result["scores"][selected]["wrmsse"], atol=1e-12)
    movement = candidate - baseline
    dates = data.calendar.iloc[origin:origin + base.HORIZON]
    entries = [{"date": row.date, "event": None if pd.isna(row.event_name_1) else row.event_name_1,
                "candidate_minus_a": float(change)}
               for row, change in zip(dates.itertuples(index=False), movement, strict=True)]
    base.write_json(run / "confirmation_diagnostics.json", {
        "scope": "Retrospective allocation of the already scored confirmation error. No model selection.",
        "confirmation_sha256": base.digest(run / "confirmation.json"),
        "days": entries, "week_contributions": movement.reshape(4, 7).sum(axis=1).tolist(),
        "largest_losses": sorted(entries, key=lambda row: row["candidate_minus_a"], reverse=True)[:5],
    })
    print("Weekly contributions", movement.reshape(4, 7).sum(axis=1), flush=True)


if __name__ == "__main__":
    main()
