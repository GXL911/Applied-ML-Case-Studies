"""Audit the submitted 13-snapshot incumbent and its already scored windows."""

import argparse
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np
import pandas as pd

import run_experiment as base
from run_bottleneck_audit import StoreDecomposition
from run_network_gap_details import portions
from run_store_timing_diagnostic import adjust_store_totals
from run_winner_gap import ARCHIVE_WINNER_SHA256, BANDS, load_prediction
from score_round02_confirmation import scoring_support


ROOT = Path(__file__).resolve().parent
H = base.HORIZON


def private_gap(archive, winner_archive, data, receipt, outputs):
    origin = base.CONFIG["final_origin"]
    truth = base.final_truth(archive, data, origin)
    ids = data.panel["item_id"] + "_" + data.panel["store_id"] + "_evaluation"
    candidate = receipt["candidates"]["history-extension"]
    assert candidate["receipt"] == receipt["best_project_private_receipt"]
    assert candidate["receipt"]["privateScore"] == "0.60269"
    csv = outputs / candidate["receipt"]["fileName"]
    assert base.digest(csv) == candidate["submission_sha256"]
    assert base.digest(winner_archive) == ARCHIVE_WINNER_SHA256
    a = load_prediction(pd.read_csv(csv), ids)
    with ZipFile(winner_archive) as zipped, zipped.open("0001 YJ_STU.csv") as file:
        winner = load_prediction(pd.read_csv(file), ids)
    with ZipFile(archive) as zipped, zipped.open("weights_evaluation.csv") as file:
        official = pd.read_csv(file)
    prepared, checked = data.metrics.prepare(data.history[:origin], data.prices(slice(origin-28,origin)), official)
    scores = {name: data.metrics.evaluate(prepared, truth, point) for name, point in (("incumbent", a), ("winner", winner))}
    for name, value in (("incumbent", 0.60269), ("winner", 0.52043)):
        assert abs(scores[name]["wrmsse"] - value) < 1e-4
    levels = {key: score - scores["winner"]["by_level"][key] for key, score in scores["incumbent"]["by_level"].items()}
    bands = {name: sum(list(levels.values())[indices])/12 for name, indices in BANDS.items()}
    total = scores["incumbent"]["wrmsse"] - scores["winner"]["wrmsse"]
    by_day = portions(truth, a, prepared) - portions(truth, winner, prepared)
    by_week = by_day.reshape(-1, 7).sum(1)
    assert abs(sum(bands.values())-total) < 1e-12 and abs(by_week.sum()-total) < 1e-12
    calendar = data.calendar.iloc[origin:origin + H]
    actual_total = truth.sum(axis=1)
    incumbent_total = a.sum(axis=1)
    winner_total = winner.sum(axis=1)
    daily = []
    for lead, day in enumerate(calendar.itertuples(index=False)):
        events = [event for event in (day.event_name_1, day.event_name_2) if pd.notna(event)]
        daily.append({"date": day.date, "lead": lead + 1, "events": events,
                      "snap_states": [state for state in ("CA", "TX", "WI") if getattr(day, f"snap_{state}")],
                      "gap_contribution": float(by_day[lead]), "actual_network_sales": int(actual_total[lead]),
                      "incumbent_network_error": float(incumbent_total[lead] - actual_total[lead]),
                      "winner_network_error": float(winner_total[lead] - actual_total[lead])})
    return {"dates": data.dates(origin), "scores": scores, "gap_by_level": levels, "gap_bands": bands,
            "gap_contribution_by_lead_week": by_week.tolist(), "daily_gap": daily,
            "official_weight_max_error": checked}


def historical(data, workspace):
    source = workspace / "history-extension"
    development = base.read_json(source / "decision.json")
    confirmation = base.read_json(source / "confirmation.json")
    hierarchy = StoreDecomposition(data.panel)
    rows = []
    for row in [*development["windows"], confirmation]:
        origin = row["origin"]
        if row is confirmation:
            lock = source / "confirmation_lock.json"
            assert row["lock_sha256"] == base.digest(lock)
            signed = base.read_json(lock)
            path = source / "confirmation_predictions.npz"
        else:
            signed = row
            path = source / f"d_{origin}_predictions.npz"
        assert signed["predictions_sha256"] == base.digest(path)
        with np.load(path) as saved:
            forecast = saved["B"]
        actual = data.history[origin:origin+H]
        components = hierarchy.components(forecast)
        truth = hierarchy.components(actual, components)
        prepared, exclusions, _, _ = scoring_support(data, origin)
        assert exclusions == row["excluded_undefined_scale"]
        initial = data.metrics.evaluate(prepared, actual, forecast)["wrmsse"]
        assert abs(initial-row["scores"]["B"]["wrmsse"]) < 1e-12
        gains = {}
        for label, factor in (("store_day", 0), ("department_share", 1), ("item_share", 2)):
            altered = list(components)
            altered[factor] = truth[factor]
            score = data.metrics.evaluate(prepared, actual, hierarchy.combine(altered))["wrmsse"]
            gains[label] = initial-score
        weekly = adjust_store_totals(forecast, actual, data.stores, width=7)
        gains["store_week"] = initial - data.metrics.evaluate(prepared, actual, weekly)["wrmsse"]
        gains["within_week_extra"] = gains["store_day"] - gains["store_week"]
        rows.append({"origin": origin, "dates": row["dates"], "diagnostic_gain": gains,
                     "baseline_score": initial})
        print(origin, gains, flush=True)
    return {"windows": rows, "mean_diagnostic_gain": {k: mean(row["diagnostic_gain"][k] for row in rows)
                                                        for k in rows[0]["diagnostic_gain"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--winner-archive", type=Path, default=ROOT / "data/winner.zip")
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--outputs", type=Path, required=True)
    args = parser.parse_args()
    receipt = args.outputs / "M5-model-repair-kaggle-results.json"
    env = base.environment(args.archive)
    data = base.Data(args.archive)
    gap = private_gap(args.archive, args.winner_archive, data, base.read_json(receipt), args.outputs)
    print("Final bands", gap["gap_bands"], "lead weeks", gap["gap_contribution_by_lead_week"], flush=True)
    diagnostic = historical(data, args.workspace)
    base.write_json(args.outputs / "M5-full-history-bottleneck.json", {"dataset_sha256": env["dataset_sha256"],
        "code_sha256": base.digest(Path(__file__)), "receipt_sha256": base.digest(receipt), "private_gap": gap,
        "scope": "Retrospective private comparison of frozen submissions. True volume/share corrections are on previously scored historical windows only and are not models.",
        "historical": diagnostic})


if __name__ == "__main__":
    main()
