"""Attribute the latest frozen M5 model's day-shape errors on seen windows."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

import audit_store_day_shape as audit
import run_department_volume_shares as model
import run_experiment as base
import run_store_closure_guard as closure
from run_bottleneck_audit import StoreDecomposition
from run_store_weekday_change import fitting_view


def run(archive, outputs):
    signed = model.stamp(archive, outputs)
    receipt = outputs / "M5-department-volume-shares-kaggle-result.json"
    registered = base.read_json(receipt)
    assert registered["submission"]["privateScore"] == "0.59519"
    assert registered["submission_sha256"] == base.digest(outputs / registered["submission"]["fileName"])
    decision_path = outputs / "M5-department-volume-shares-results.json"
    selection = base.read_json(decision_path)
    assert selection["stamps"] == signed and selection["selected"] == "share_50"
    arm = selection["selected"]
    rows = {row["origin"]: row for row in selection["windows"]}
    confirmed = base.read_json(outputs / "M5-department-volume-shares-confirmation.json")
    rows[confirmed["origin"]] = confirmed
    cache = model.ROOT / "department-volume-shares" / "confirmation_predictions.npz"
    lock = cache.parent / "confirmation_lock.json"
    assert confirmed["lock_sha256"] == base.digest(lock)
    assert base.read_json(lock)["predictions_sha256"] == base.digest(cache)

    data = base.Data(archive)
    decomposition = StoreDecomposition(data.panel)
    results = []
    for origin in (1213, 1577, 1605, 1675, 1759, 1815):
        visible = fitting_view(data, origin)
        assert not closure.closure_targets(visible, origin)
        if origin == confirmed["origin"]:
            with np.load(cache) as points:
                point = points[arm]
        else:
            dep = model.fit_department_volumes(visible, origin, decomposition)
            volume, _ = model.baseline_for_window(visible, origin, dep, decomposition, signed, outputs)
            point = model.allocate(volume, dep, decomposition, model.WEIGHTS[arm], [])
        result = audit.calculate(archive, data, origin, point, rows[origin]["scores"][arm]["wrmsse"])
        results.append(result)
        print(origin, result["shape_increments"], flush=True)
    increments = {key: mean(row["shape_increments"][key] for row in results)
                  for key in results[0]["shape_increments"]}
    print(increments, flush=True)
    base.write_json(outputs / "M5-latest-store-day-shape-audit.json", {
        "scope": "Retrospective corrections with true shape. Every intervention preserves forecast store-week totals and product shares.",
        "baseline_receipt_sha256": base.digest(receipt), "baseline_decision_sha256": base.digest(decision_path),
        "code_sha256": base.digest(Path(__file__)), "windows": results, "mean_shape_increments": increments,
        "mean_total_shape_gain": mean(row["within_week_shape_gain"] for row in results),
        "mean_event_related_gain": mean(row["event_or_adjacent_contribution"] for row in results),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=model.ROOT / "data/m5.zip")
    parser.add_argument("--outputs", type=Path, required=True)
    args = parser.parse_args()
    run(args.archive, args.outputs)
