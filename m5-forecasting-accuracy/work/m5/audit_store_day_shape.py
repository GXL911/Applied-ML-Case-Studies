"""Measure the error from shared and local day shapes on seen M5 windows."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

import run_experiment as base
import run_store_day_mix as mix
from run_bottleneck_audit import score_context
from run_network_day import align_network
from run_network_gap_details import portions
from run_store_day_profiles import aggregates, allocate_days
from run_store_timing_diagnostic import adjust_store_totals
from score_round02_confirmation import scoring_support


ROOT = Path(__file__).resolve().parent
HORIZON = base.HORIZON


def cached_windows(workspace, outputs, data):
    audit = base.read_json(outputs / "M5-boosting-reversal-audit.json")
    previous = workspace / "boosting-rounds"
    assert audit["source_sha256"] == base.digest(previous / "decision.json")
    for entry in audit["windows"]:
        origin = entry["origin"]
        path = previous / f"d_{origin}_predictions.npz"
        stamp = base.read_json(previous / f"d_{origin}.json")
        assert base.digest(path) == stamp["predictions_sha256"]
        with np.load(path) as saved:
            point = mix.daily_mix(saved, data.stores)
        yield origin, point, entry["scores"]["001"]["wrmsse"]
    confirmation = workspace / "store-day-mix"
    row = base.read_json(confirmation / "confirmation.json")
    lock = confirmation / "confirmation_lock.json"
    path = confirmation / "confirmation_predictions.npz"
    assert row["lock_sha256"] == base.digest(lock)
    assert base.read_json(lock)["predictions_sha256"] == base.digest(path)
    with np.load(path) as forecasts:
        point = forecasts["mix"]
    yield row["origin"], point, row["scores"]["mix"]["wrmsse"]


def calculate(archive, data, origin, point, expected):
    truth = data.history[origin:origin + HORIZON]
    original = aggregates(point, data.stores)
    actual = aggregates(truth, data.stores)
    states = np.asarray([data.panel.state_id.iloc[positions[0]] for positions in data.stores])
    ideal, _ = allocate_days(point, actual, data.stores)
    target = aggregates(ideal, data.stores)
    national, _ = align_network(original, target.sum(axis=1))
    aligned_state = np.empty_like(original)
    for state in np.unique(states):
        indexes = states == state
        aligned_state[:, indexes], _ = align_network(original[:, indexes], target[:, indexes].sum(axis=1))
    points = {"baseline": point, "network_shape": allocate_days(point, national, data.stores)[0],
              "state_shape": allocate_days(point, aligned_state, data.stores)[0], "store_shape": ideal,
              "store_week_volume": adjust_store_totals(point, truth, data.stores, 7)}
    if origin == 1913:
        prepared, _ = score_context(archive, data, origin)
    else:
        prepared, _, _, _ = scoring_support(data, origin)
    scores = {arm: data.metrics.evaluate(prepared, truth, prediction) for arm, prediction in points.items()}
    values = {arm: score["wrmsse"] for arm, score in scores.items()}
    assert abs(values["baseline"] - expected) < 1e-12
    increments = {"shared_national": values["baseline"] - values["network_shape"],
                  "state_beyond_national": values["network_shape"] - values["state_shape"],
                  "store_beyond_state": values["state_shape"] - values["store_shape"]}
    week_gain = values["baseline"] - values["store_week_volume"]
    daily_gain = portions(truth, point, prepared) - portions(truth, ideal, prepared)
    assert abs(daily_gain.sum() - sum(increments.values())) < 1e-12
    calendar = data.calendar.iloc[origin-1:origin+HORIZON+1]
    event = calendar[["event_name_1", "event_name_2"]].notna().any(axis=1).to_numpy()
    adjacent = event[:-2] | event[1:-1] | event[2:]
    return {"origin": origin, "dates": data.dates(origin), "scores": scores, "shape_increments": increments,
            "weekly_scale_gain": week_gain, "within_week_shape_gain": float(daily_gain.sum()),
            "event_or_adjacent_days": int(adjacent.sum()),
            "event_or_adjacent_contribution": float(daily_gain[adjacent].sum()),
            "other_day_contribution": float(daily_gain[~adjacent].sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--outputs", type=Path, required=True)
    args = parser.parse_args()
    receipt = args.outputs / "M5-store-day-mix-kaggle-result.json"
    checked = base.read_json(receipt)
    assert checked["submission"]["privateScore"] == "0.62908"
    assert base.digest(args.outputs / checked["submission"]["fileName"]) == checked["submission_sha256"]
    env = base.environment(args.archive)
    data = base.Data(args.archive)
    rows = []
    for origin, point, expected in cached_windows(args.workspace, args.outputs, data):
        assert origin not in (1675, base.CONFIG["final_origin"])
        row = calculate(args.archive, data, origin, point, expected)
        rows.append(row)
        print(origin, row["shape_increments"], row["event_or_adjacent_contribution"],
              row["other_day_contribution"], row["weekly_scale_gain"], flush=True)
    base.write_json(args.outputs / "M5-store-day-shape-audit.json", {
        "scope": "Hindsight contrasts on five already scored windows. All three day shape arms keep forecast "
                 "store-week totals and within-store day item shares. National/state targets are the matching sums "
                 "of the true-store-shape arm with baseline store-week totals. No actionable forecast gain is estimated.",
        "dataset_sha256": env["dataset_sha256"], "receipt_sha256": base.digest(receipt),
        "code_sha256": base.digest(Path(__file__)), "windows": rows,
        "mean_shape_increments": {key: mean(row["shape_increments"][key] for row in rows)
                                  for key in rows[0]["shape_increments"]},
        "mean_weekly_scale_gain": mean(row["weekly_scale_gain"] for row in rows),
        "mean_event_or_adjacent_contribution": mean(row["event_or_adjacent_contribution"] for row in rows),
        "mean_other_day_contribution": mean(row["other_day_contribution"] for row in rows)})


if __name__ == "__main__":
    main()
