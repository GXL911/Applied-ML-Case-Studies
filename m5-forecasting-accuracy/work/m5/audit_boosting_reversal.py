"""Recombine the frozen 100- and 200-tree forecasts on already scored windows."""

import argparse
from itertools import permutations, product
from pathlib import Path
from statistics import mean

import numpy as np

import run_experiment as base
from diagnose_tweedie_confirmation import weekly_total_error
from run_bottleneck_audit import score_context
from score_round02_confirmation import scoring_support


ROOT = Path(__file__).resolve().parent
FACTORS = ("store_week_volume", "within_week_day_share", "within_store_day_item_share")
CASES = tuple("".join(bits) for bits in product("01", repeat=len(FACTORS)))


def store_components(point):
    values = point.reshape(-1, 7, point.shape[1])
    daily = values.sum(axis=2, keepdims=True)
    weekly = daily.sum(axis=1, keepdims=True)
    assert (daily > 0).all() and (weekly > 0).all()
    return weekly, daily / weekly, values / daily


def recombine(forecasts, store_indices):
    out = {case: np.empty_like(forecasts[0]) for case in CASES}
    for store in store_indices:
        sources = [store_components(point[:, store]) for point in forecasts]
        for case, prediction in out.items():
            weekly, day_share, item_share = (sources[int(arm)][column] for column, arm in enumerate(case))
            result = (weekly * day_share) * item_share
            np.testing.assert_allclose(result.sum(axis=2, keepdims=True), weekly * day_share, rtol=1e-12, atol=1e-9)
            prediction[:, store] = result.reshape(base.HORIZON, len(store))
    for case, saved in zip(("000", "111"), forecasts, strict=True):
        np.testing.assert_allclose(out[case], saved, rtol=1e-12, atol=1e-12)
        out[case] = saved
    return out


def average_marginal_gains(scores):
    marginal = {factor: [] for factor in FACTORS}
    for order in permutations(range(len(FACTORS))):
        state = ["0"] * len(FACTORS)
        for position in order:
            before = scores["".join(state)]
            state[position] = "1"
            marginal[FACTORS[position]].append(before - scores["".join(state)])
    attribution = {factor: mean(values) for factor, values in marginal.items()}
    assert abs(sum(attribution.values()) - (scores["000"] - scores["111"])) < 1e-12
    return attribution


def audit(archive, run, destination):
    source = run / "decision.json"
    decision = base.read_json(source)
    environment = base.environment(archive)
    assert environment == decision["stamps"]["upstream"]["round_one_environment"]
    assert decision["selected"] is None
    data = base.Data(archive)
    windows = []
    for row in decision["windows"]:
        origin = row["origin"]
        path = run / f"d_{origin}_predictions.npz"
        assert row["predictions_sha256"] == base.digest(path) and row["stamps"] == decision["stamps"]
        with np.load(path) as predictions:
            original, longer = predictions["100"], predictions["200"]
        points = recombine([original, longer], data.stores)
        points["mean_forecast"] = (original + longer) / 2
        if origin == 1913:
            prepared, _ = score_context(archive, data, origin)
        else:
            prepared, exclusions, _, _ = scoring_support(data, origin)
            assert exclusions == row["excluded_undefined_scale"]
        actual = data.history[origin:origin + base.HORIZON]
        scores = {case: data.metrics.evaluate(prepared, actual, forecast) for case, forecast in points.items()}
        totals = {name: score["wrmsse"] for name, score in scores.items()}
        assert abs(totals["000"] - row["scores"]["100"]["wrmsse"]) < 1e-10
        assert abs(totals["111"] - row["scores"]["200"]["wrmsse"]) < 1e-10
        attribution = average_marginal_gains(totals)
        record = {"origin": origin, "dates": row["dates"], "scores": scores,
                  "gain_vs_100": {case: totals["000"] - score for case, score in totals.items()},
                  "average_marginal_gain_of_switch_to_200": attribution}
        if origin == 1605:
            days = data.calendar.date.iloc[origin:origin + base.HORIZON].to_numpy()
            retained = days != "2015-07-04"
            assert retained.sum() == base.HORIZON - 1
            record["wrmsse_without_july_4_using_same_weights"] = {
                case: data.metrics.evaluate(prepared, actual[retained], points[case][retained])["wrmsse"]
                for case in ("000", "111")}
            record["network_week_level_and_within_week_mse"] = {
                case: weekly_total_error(actual, points[case]) for case in ("000", "111")}
        windows.append(record)
        print(origin, totals, attribution, flush=True)
    base.write_json(destination, {
        "scope": "Exploratory recombination and score attribution on the four previously scored windows only. Forecast components are derived solely from the two frozen model predictions. No new holdout scores or candidate selection.",
        "source_sha256": base.digest(source), "code_sha256": base.digest(Path(__file__)),
        "factor_order": FACTORS, "case_definition": "Each 0 uses 100 trees, each 1 uses 200 trees, in factor order.",
        "windows": windows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--run", type=Path, default=ROOT / "boosting-rounds")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit(args.archive, args.run, args.out)


if __name__ == "__main__":
    main()
