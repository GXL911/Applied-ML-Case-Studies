"""Attribute changes in frozen submissions and measure remaining historical errors."""

import argparse
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np
import pandas as pd

import run_department_volume_shares as model
import run_experiment as base
import run_store_closure_guard as closure
from run_bottleneck_audit import StoreDecomposition, score_context
from run_network_gap_details import portions
from run_store_weekday_change import fitting_view
from run_winner_gap import ARCHIVE_WINNER_SHA256, BANDS, load_prediction
from score_round02_confirmation import scoring_support


ROOT = Path(__file__).resolve().parent
H = base.HORIZON


def frozen_artifacts(outputs):
    previous = base.read_json(outputs / "M5-model-repair-kaggle-results.json")["candidates"]["history-extension"]
    volume = base.read_json(outputs / "M5-store-closure-guard-submission-manifest.json")
    share = base.read_json(outputs / "M5-department-volume-shares-submission-manifest.json")
    expected = {"history_13": (previous["receipt"]["fileName"], previous["submission_sha256"]),
                "volume_25": (volume["file_name"], volume["submission_sha256"]),
                "volume_25_share_50": (share["file_name"], share["submission_sha256"])}
    points = {}
    for arm, (name, digest) in expected.items():
        path = outputs / name
        assert base.digest(path) == digest
        points[arm] = pd.read_csv(path)
    assert share["baseline_csv_sha256"] == volume["submission_sha256"]
    return points, {arm: digest for arm, (_, digest) in expected.items()}


def archived_scores(archive, winner_archive, data, frames):
    assert base.digest(winner_archive) == ARCHIVE_WINNER_SHA256
    with ZipFile(winner_archive) as zipped, zipped.open("0001 YJ_STU.csv") as source:
        winner = pd.read_csv(source)
    results = {}
    for block, origin in (("validation", 1913), ("evaluation", 1941)):
        ids = data.panel["item_id"] + "_" + data.panel["store_id"] + "_" + block
        forecasts = {arm: load_prediction(frame, ids) for arm, frame in frames.items()}
        if block == "evaluation":
            actual = base.final_truth(archive, data, origin)
            forecasts["winner"] = load_prediction(winner, ids)
        else:
            actual = data.history[origin:origin + H]
        prepared, weight_error = score_context(archive, data, origin)
        scores = {arm: data.metrics.evaluate(prepared, actual, point) for arm, point in forecasts.items()}
        before = scores["volume_25"]["by_level"]
        updated = scores["volume_25_share_50"]["by_level"]
        changes = {key: before[key] - updated[key] for key in updated}
        assert max(abs(changes[key]) for key in ("Total", "State", "Store")) < 1e-9
        result = {"dates": data.dates(origin), "scores": scores, "weight_max_error": weight_error,
                  "department_allocation_gain_by_level": changes,
                  "department_allocation_gain": mean(changes.values())}
        if block == "evaluation":
            gap = {level: value - scores["winner"]["by_level"][level] for level, value in updated.items()}
            result["remaining_gap_by_level"] = gap
            result["remaining_gap_bands"] = {key: sum(list(gap.values())[idx]) / 12 for key, idx in BANDS.items()}
            by_day = portions(actual, forecasts["volume_25_share_50"], prepared) - portions(actual, forecasts["winner"], prepared)
            result["remaining_gap_by_week"] = by_day.reshape(4, 7).sum(axis=1).tolist()
        results[block] = result
        print(block, {arm: round(row["wrmsse"], 8) for arm, row in scores.items()}, flush=True)
    return results


def historical_opportunities(archive, data, outputs, outcome, signed):
    hierarchy = StoreDecomposition(data.panel)
    arm = outcome["selected"]
    confirmation = base.read_json(outputs / "M5-department-volume-shares-confirmation.json")
    windows = {row["origin"]: row for row in outcome["windows"]}
    windows[confirmation["origin"]] = confirmation
    rows = []
    for origin in (1213, 1577, 1605, model.CONFIRMATION, 1815):
        if origin == model.CONFIRMATION:
            run = ROOT / "department-volume-shares"
            lock_path = run / "confirmation_lock.json"
            p = run / "confirmation_predictions.npz"
            assert confirmation["lock_sha256"] == base.digest(lock_path)
            assert base.read_json(lock_path)["predictions_sha256"] == base.digest(p)
            with np.load(p) as frozen:
                point = frozen[arm]
        else:
            visible = fitting_view(data, origin)
            upper = model.fit_department_volumes(visible, origin, hierarchy)
            baseline, _ = model.baseline_for_window(visible, origin, upper, hierarchy, signed, outputs)
            point = model.allocate(baseline, upper, hierarchy, model.WEIGHTS[arm], list(closure.closure_targets(visible, origin)))
        actual = data.history[origin:origin + H]
        prepared, _, _, _ = scoring_support(data, origin)
        initial = data.metrics.evaluate(prepared, actual, point)["wrmsse"]
        assert abs(initial - windows[origin]["scores"][arm]["wrmsse"]) < 1e-12
        factors = hierarchy.components(point)
        observed = hierarchy.components(actual, factors)
        store = factors[0].reshape(4, 7, -1)
        truth = observed[0].reshape(4, 7, -1)
        expected_week, actual_week = store.sum(axis=1, keepdims=True), truth.sum(axis=1, keepdims=True)
        true_day_shape = np.divide(truth, actual_week, out=store / expected_week, where=actual_week > 0)
        fixed_day_shape = (expected_week * true_day_shape).reshape(factors[0].shape)
        fixed_week_total = (store * (actual_week / expected_week)).reshape(factors[0].shape)
        diagnostics = {"store_day": (0, observed[0]), "store_within_week_day_shape": (0, fixed_day_shape),
                       "store_week_total": (0, fixed_week_total), "department_share": (1, observed[1]),
                       "item_share": (2, observed[2])}
        gains = {}
        for label, (index, replacement) in diagnostics.items():
            factors_repaired = list(factors)
            factors_repaired[index] = replacement
            score = data.metrics.evaluate(prepared, actual, hierarchy.combine(factors_repaired))["wrmsse"]
            gains[label] = initial - score
        rows.append({"origin": origin, "dates": data.dates(origin), "wrmsse": initial, "gain": gains})
        print(f"d{origin}", {key: round(value, 6) for key, value in gains.items()}, flush=True)
    return {"windows": rows, "mean_gain": {key: mean(row["gain"][key] for row in rows) for key in rows[0]["gain"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--winner-archive", type=Path, default=ROOT / "data/winner.zip")
    parser.add_argument("--outputs", type=Path, required=True)
    args = parser.parse_args()
    signed = model.stamp(args.archive, args.outputs)
    outcome = base.read_json(args.outputs / "M5-department-volume-shares-results.json")
    assert outcome["stamps"] == signed
    data = base.Data(args.archive)
    frames, digests = frozen_artifacts(args.outputs)
    original = archived_scores(args.archive, args.winner_archive, data, frames)
    historical = historical_opportunities(args.archive, data, args.outputs, outcome, signed)
    base.write_json(args.outputs / "M5-department-volume-shares-audit.json", {
        "scope": "Frozen forecasts only. Original windows are retrospective. True-outcome repairs are diagnostic.",
        "archive_sha256": base.digest(args.archive), "code_sha256": base.digest(Path(__file__)),
        "submissions_sha256": digests, "original_windows": original, "historical_opportunity": historical})


if __name__ == "__main__":
    main()
