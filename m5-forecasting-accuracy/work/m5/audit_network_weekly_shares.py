"""Audit all-day shape changes and screen a correction around known events."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

import run_experiment as base
import run_network_weekly_shares as trial
from run_network_gap_details import portions
from score_round02_confirmation import scoring_support


WEIGHT = trial.WEIGHTS["share_25"]


def event_neighborhood(data, origin):
    dates = data.calendar.iloc[origin - 1:origin + trial.H + 1]
    event = dates[["event_name_1", "event_name_2"]].notna().any(axis=1).to_numpy()
    return event[:-2] | event[1:-1] | event[2:]


def open_network_shares(point, stores, closed):
    sold = trial.daily.aggregates(point, stores).sum(axis=1)
    sold[closed] = 0
    by_week = sold.reshape(-1, trial.WEEK)
    return by_week / by_week.sum(axis=1, keepdims=True)


def event_only_shape(point, shares, stores, closed, event):
    ordinary = open_network_shares(point, stores, closed)
    active = np.ones(trial.H, dtype=bool)
    active[closed] = False
    available = np.where(active.reshape(-1, trial.WEEK), shares, 0)
    mass = available.sum(axis=1, keepdims=True)
    available = np.divide(available, mass, out=ordinary.copy(), where=mass > 0)
    nearby = (event & active).reshape(-1, trial.WEEK)
    target = np.where(nearby, (1 - WEIGHT) * ordinary + WEIGHT * available, ordinary)
    outside = np.where(nearby, 0, ordinary)
    outside_mass = outside.sum(axis=1, keepdims=True)
    factor = np.divide(1 - np.where(nearby, target, 0).sum(axis=1, keepdims=True), outside_mass,
                       out=np.ones_like(outside_mass), where=outside_mass > 0)
    target = np.where(nearby, target, outside * factor)
    return target / target.sum(axis=1, keepdims=True)


def run(archive, outputs):
    result_path = outputs / "M5-network-weekly-shares-results.json"
    result = base.read_json(result_path)
    signed = trial.signature(archive, outputs)
    assert result["stamps"] == signed
    source = base.read_json(outputs / "M5-department-volume-shares-results.json")
    data = base.Data(archive)
    hierarchy = trial.StoreDecomposition(data.panel)
    rows = []
    for window in result["windows"]:
        origin = window["origin"]
        visible = trial.fitting_view(data, origin)
        department = trial.model.fit_department_volumes(visible, origin, hierarchy)
        before, _ = trial.model.baseline_for_window(visible, origin, department, hierarchy, source["stamps"], outputs)
        closed = list(trial.closure.closure_targets(visible, origin))
        assert closed == window["closure_leads"]
        incumbent = trial.model.allocate(before, department, hierarchy, trial.model.WEIGHTS["share_50"], closed)
        shares, _ = trial.fit_shares(visible, origin)
        all_days, _ = trial.apply_shares(incumbent, shares, data.stores, WEIGHT, closed)
        event = event_neighborhood(data, origin)
        target = event_only_shape(incumbent, shares, data.stores, closed, event)
        targeted, _ = trial.apply_shares(incumbent, target, data.stores, 1.0, closed)
        actual = data.history[origin:origin + trial.H]
        prepared, _, _, _ = scoring_support(data, origin)
        candidates = {"A": incumbent, "all_days": all_days, "event_only": targeted}
        scores = {arm: data.metrics.evaluate(prepared, actual, point)["wrmsse"] for arm, point in candidates.items()}
        assert abs(scores["A"] - window["scores"]["A"]["wrmsse"]) < 1e-12
        assert abs(scores["all_days"] - window["scores"]["share_25"]["wrmsse"]) < 1e-12
        contribution = portions(actual, incumbent, prepared) - portions(actual, all_days, prepared)
        assert abs(contribution.sum() - (scores["A"] - scores["all_days"])) < 1e-12
        true_share = open_network_shares(actual, data.stores, closed)
        shape_rmse = {arm: float(np.sqrt(np.mean((open_network_shares(point, data.stores, closed) - true_share) ** 2)))
                      for arm, point in candidates.items()}
        row = {"origin": origin, "dates": window["dates"], "scores": scores,
               "all_days_event_contribution": float(contribution[event].sum()),
               "all_days_ordinary_contribution": float(contribution[~event].sum()),
               "event_only_gain": scores["A"] - scores["event_only"], "open_day_network_share_rmse": shape_rmse}
        rows.append(row)
        print(row, flush=True)
    main = [row["event_only_gain"] for row in rows if row["origin"] in trial.timing.PRIMARY]
    stress = [row["event_only_gain"] for row in rows if row["origin"] in trial.timing.STRESS]
    passed = (min(main) > 0 and mean(main) >= trial.RULES["minimum_primary_mean_gain"]
              and min(stress) >= -trial.RULES["maximum_stress_loss"])
    base.write_json(outputs / "M5-network-weekly-shares-event-audit.json", {
        "scope": "Retrospective error attribution and event-only development screen. The confirmation window is unscored.",
        "development_sha256": base.digest(result_path), "code_sha256": base.digest(Path(__file__)),
        "event_only_weight": WEIGHT, "windows": rows, "event_only_primary_mean_gain": mean(main),
        "event_only_six_window_mean_gain": mean(row["event_only_gain"] for row in rows), "passed": passed,
    })
    print(f"Event-only primary mean gain {mean(main):+.8f}; advance {passed}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=trial.ROOT / "data/m5.zip")
    parser.add_argument("--outputs", type=Path, required=True)
    args = parser.parse_args()
    run(args.archive, args.outputs)
