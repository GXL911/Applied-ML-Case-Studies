"""Attribute the frozen recent-only baseline's error on already scored M5 windows."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

import run_experiment as base
from run_bottleneck_audit import score_context
from run_store_day_profiles import aggregates, allocate_days, date_profiles
from run_store_timing_diagnostic import adjust_store_totals
from score_round02_confirmation import scoring_support


ROOT = Path(__file__).resolve().parent
VOLUME_WINDOWS = {"store_28_day": 28, "store_week": 7, "store_day": 1}
BANDS = {"upper": slice(0, 3), "middle": slice(3, 9), "item": slice(9, 12)}


def audit(archive, evidence, output):
    selection_file = evidence / "decision.json"
    selection = base.read_json(selection_file)
    environment = base.environment(archive)
    assert environment == selection["stamps"]["prior"]["environment"]
    data = base.Data(archive)
    store_totals = aggregates(data.history, data.stores)
    weekdays = data.calendar["wday"].to_numpy(dtype=np.int64)
    summary = {}
    for group, split in selection["groups"].items():
        records = [*(f"d_{row['origin']}" for row in split["windows"]), f"confirmation_{group}"]
        windows = []
        for name in records:
            record = base.read_json(evidence / f"{name}.json")
            assert record["stamps"] == selection["stamps"]
            origin = record["origin"]
            assert origin != base.CONFIG["final_origin"]
            cache = evidence / f"{name}_predictions.npz"
            assert base.digest(cache) == record["predictions_sha256"]
            with np.load(cache) as saved:
                forecast = saved["0"]
            target = data.history[origin:origin + base.HORIZON]
            if origin == 1913:
                prepared, _ = score_context(archive, data, origin)
            else:
                prepared, exclusions, _, _ = scoring_support(data, origin)
                assert exclusions == record["excluded_undefined_scale"]
            baseline = data.metrics.evaluate(prepared, target, forecast)
            assert abs(baseline["wrmsse"] - record["scores"]["0"]["wrmsse"]) < 1e-10
            scores = {"baseline": baseline}
            for scenario, width in VOLUME_WINDOWS.items():
                corrected = adjust_store_totals(forecast, target, data.stores, width)
                scores[scenario] = data.metrics.evaluate(prepared, target, corrected)
            totals = {key: score["wrmsse"] for key, score in scores.items()}
            gain = {"match_28_day_total": totals["baseline"] - totals["store_28_day"],
                    "match_each_week_beyond_28_days": totals["store_28_day"] - totals["store_week"],
                    "match_each_day_beyond_weeks": totals["store_week"] - totals["store_day"]}
            assert abs(sum(gain.values()) - (totals["baseline"] - totals["store_day"])) < 1e-12
            recent, annual, _ = date_profiles(store_totals[:origin], weekdays, origin)
            profiles = {}
            for label, profile in (("recent_weekday", recent), ("last_year_aligned", annual)):
                candidate, checks = allocate_days(forecast, profile, data.stores)
                score = data.metrics.evaluate(prepared, target, candidate)
                profiles[label] = {"gain": totals["baseline"] - score["wrmsse"],
                                   "score": score, "weekly_total_check": checks}
            windows.append({"origin": origin, "dates": record["dates"], "scores": scores,
                            "incremental_gain": gain, "historical_day_profiles": profiles,
                            "reference_predictions_sha256": record["predictions_sha256"]})
            print(f"{group} d{origin} {gain}; historical profiles "
                  f"{ {label: row['gain'] for label, row in profiles.items()} }", flush=True)
        summary[group] = {"windows": windows, "mean_incremental_gain": {
            key: mean(row["incremental_gain"][key] for row in windows) for key in gain},
            "mean_gain_with_true_day_total_by_layer_band": {
                key: mean(mean(list(row["scores"]["baseline"]["by_level"].values())[part])
                          - mean(list(row["scores"]["store_day"]["by_level"].values())[part])
                          for row in windows) for key, part in BANDS.items()},
            "mean_gain_from_historical_profiles": {name: mean(row["historical_day_profiles"][name]["gain"]
                for row in windows) for name in profiles}}
    base.write_json(output, {"scope": "Retrospective. True totals are used only in the oracle runs. Historical day profiles read only pre-origin sales and keep baseline store-week totals. The eight scored windows were previously used. No selection or submission.",
        "baseline": "first-round recent-only global direct Poisson", "archive_sha256": environment["dataset_sha256"],
        "selection_sha256": base.digest(selection_file), "code_sha256": base.digest(Path(__file__)),
        "groups": summary})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--evidence", type=Path, default=ROOT / "snapshot-replacement")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit(args.archive, args.evidence, args.out)


if __name__ == "__main__":
    main()
