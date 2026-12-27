"""Separate the current M5 scoring gap into store volume and two allocation steps."""

import argparse
from itertools import permutations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

import run_experiment as base
from run_round02 import GROUPS, bottom_contribution, group_state


ROOT = Path(__file__).resolve().parent
CONTRACT_PATH = ROOT / "bottleneck_question.json"
CONTRACT = base.read_json(CONTRACT_PATH)
FACTORS = CONTRACT["factors"]
CASES = ("000", "100", "010", "001", "110", "101", "011", "111")
HORIZON = base.HORIZON


def membership(codes):
    return csr_matrix(
        (np.ones(len(codes), dtype=np.int32), (codes, np.arange(len(codes)))),
        shape=(int(codes.max()) + 1, len(codes)),
    )


class StoreDecomposition:
    def __init__(self, panel):
        self.store_codes, _ = pd.factorize(panel["store_id"], sort=True)
        keys = pd.MultiIndex.from_frame(panel[["store_id", "dept_id"]])
        self.department_codes, department_keys = keys.factorize(sort=True)
        store_index = pd.Index(panel["store_id"].unique()).sort_values()
        self.department_store = store_index.get_indexer(department_keys.get_level_values(0))
        assert (self.department_store[self.department_codes] == self.store_codes).all()
        self.by_store = membership(self.store_codes)
        self.by_store_department = membership(self.department_codes)
        self.default_department_share = 1 / np.bincount(self.department_store)[self.department_store]
        self.default_item_share = 1 / np.bincount(self.department_codes)[self.department_codes]

    def components(self, values, fallback=None):
        store = (self.by_store @ values.T).T
        department = (self.by_store_department @ values.T).T
        store_parent = store[:, self.department_store]
        department_parent = department[:, self.department_codes]
        default_dep = np.broadcast_to(self.default_department_share, department.shape)
        default_item = np.broadcast_to(self.default_item_share, values.shape)
        if fallback is not None:
            _, default_dep, default_item = fallback
        department_share = np.divide(department, store_parent, out=default_dep.copy(), where=store_parent > 0)
        item_share = np.divide(values, department_parent, out=default_item.copy(), where=department_parent > 0)
        return store, department_share, item_share

    def combine(self, factors):
        store, department_share, item_share = factors
        return store[:, self.store_codes] * department_share[:, self.department_codes] * item_share


def decompose(score_by_case):
    single = {factor: score_by_case["000"] - score_by_case[single_case]
              for factor, single_case in zip(FACTORS, CASES[1:4], strict=True)}
    marginal = {factor: [] for factor in FACTORS}
    for order in permutations(range(len(FACTORS))):
        state = ["0"] * len(FACTORS)
        for index in order:
            before = score_by_case["".join(state)]
            state[index] = "1"
            marginal[FACTORS[index]].append(before - score_by_case["".join(state)])
    apportioned = {name: float(np.mean(values)) for name, values in marginal.items()}
    assert np.isclose(sum(apportioned.values()), score_by_case["000"] - score_by_case["111"], atol=1e-12)
    return single, apportioned


def score_context(archive, data, origin):
    weights = None
    if origin == 1913:
        with ZipFile(archive) as bundle, bundle.open("weights_validation.csv") as source:
            weights = pd.read_csv(source)
    prepared, weight_delta = data.metrics.prepare(
        data.history[:origin], data.prices(slice(origin - 28, origin)), weights,
    )
    return prepared, weight_delta if weights is not None else None


def leaf_breakdown(data, origin, prepared, truth, baseline, repaired):
    frequency, weight, _ = group_state(data, origin)
    old = bottom_contribution(prepared, truth, baseline)
    new = bottom_contribution(prepared, truth, repaired)
    groups = {}
    for index, group in enumerate(GROUPS):
        mask = frequency == index
        groups[group] = {
            "series": int(mask.sum()), "metric_weight": float(weight[mask].sum()),
            "baseline_contribution": float(old[mask].sum()),
            "share_repair_contribution": float(new[mask].sum()),
            "single_factor_gain": float((old[mask] - new[mask]).sum()),
        }
    assert np.isclose(sum(g["single_factor_gain"] for g in groups.values()), float((old - new).sum()),
                      atol=1e-12)
    return groups


def audit_window(archive, data, hierarchy, origin, baseline, expected):
    truth = data.history[origin:origin + HORIZON].astype(np.float64)
    assert baseline.shape == truth.shape and np.isfinite(baseline).all() and (baseline >= 0).all()
    forecast_state = hierarchy.components(baseline)
    actual_state = hierarchy.components(truth, forecast_state)
    prepared, archived_delta = score_context(archive, data, origin)
    scores, predictions = {}, {}
    for case in CASES:
        values = hierarchy.combine(tuple(actual_state[i] if chosen == "1" else forecast_state[i]
                                        for i, chosen in enumerate(case)))
        scores[case] = data.metrics.evaluate(prepared, truth, values)
        predictions[case] = values
    np.testing.assert_allclose(predictions["000"], baseline, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(predictions["111"], truth, rtol=1e-12, atol=1e-10)
    assert abs(scores["000"]["wrmsse"] - expected) < 1e-10 and scores["111"]["wrmsse"] < 1e-10

    # Their parents are held fixed by construction in the single-factor experiments.
    for level in ("Total", "State", "Store"):
        for case in ("010", "001"):
            assert abs(scores[case]["by_level"][level] - scores["000"]["by_level"][level]) < 1e-10
    for level in list(scores["000"]["by_level"])[:9]:
        assert abs(scores["001"]["by_level"][level] - scores["000"]["by_level"][level]) < 1e-10
    single, apportioned = decompose({name: result["wrmsse"] for name, result in scores.items()})
    group = leaf_breakdown(data, origin, prepared, truth, baseline, predictions["001"])
    assert np.isclose(sum(g["single_factor_gain"] for g in group.values()),
                      scores["000"]["by_level"]["Store × item"] - scores["001"]["by_level"]["Store × item"])
    return {
        "origin": origin, "dates": data.dates(origin), "scores": scores,
        "single_factor_gain": single, "mean_marginal_gain_across_all_orders": apportioned,
        "groups_for_item_share_repair": group,
        "archived_weight_max_error": archived_delta,
        "observed_zero_store_days": int((actual_state[0] == 0).sum()),
        "observed_zero_department_days": int(((hierarchy.by_store_department @ truth.T) == 0).sum()),
    }


def run(archive, workspace, output):
    if output.exists():
        raise ValueError("Use a new output file")
    prior = workspace / "round04"
    report = base.read_json(prior / "development.json")
    assert report["selected"] == "seasonal"
    assert base.read_json(prior / "confirmation.json")["promote"]
    assert report["source_signature"]["round01_environment"] == base.environment(archive)
    predictions_path = prior / "development_predictions.npz"
    assert report["predictions_sha256"] == base.digest(predictions_path)
    baseline_dir = workspace / "submission-a"
    manifest = base.read_json(baseline_dir / "manifest.json")
    assert base.digest(baseline_dir / "submission.csv") == manifest["submission_sha256"]
    assert manifest["program_sha256"]["run_round04.py"] == report["source_signature"]["round04_code_sha256"]
    data = base.Data(archive)
    hierarchy = StoreDecomposition(data.panel)
    results = []
    with np.load(predictions_path) as predictions:
        for origin, season in zip(CONTRACT["development_origins"], report["windows"], strict=True):
            assert origin == season["origin"]
            result = audit_window(archive, data, hierarchy, origin,
                                  predictions[f"d_{origin}_seasonal"], season["scores"]["seasonal"]["wrmsse"])
            results.append(result)
            print(origin, result["single_factor_gain"], flush=True)
    names = ("single_factor_gain", "mean_marginal_gain_across_all_orders")
    summary = {name: {factor: float(np.mean([result[name][factor] for result in results]))
                      for factor in FACTORS} for name in names}
    winners = {factor: sum(all(max(result[name], key=result[name].get) == factor for name in names)
                           for result in results) for factor in FACTORS}
    supported = [factor for factor, count in winners.items() if count >= CONTRACT["minimum_joint_leading_windows"]]
    base.write_json(output, {
        "contract": CONTRACT, "contract_sha256": base.digest(CONTRACT_PATH), "code_sha256": base.digest(Path(__file__)),
        "archive_sha256": base.digest(archive), "baseline_submission_sha256": manifest["submission_sha256"],
        "baseline_development_predictions_sha256": report["predictions_sha256"],
        "baseline_development_sha256": base.digest(prior / "development.json"),
        "development_windows": results, "mean_baseline": float(np.mean([r["scores"]["000"]["wrmsse"] for r in results])),
        "development_means": summary, "joint_leading_windows": winners,
        "supported_main_scoring_gap": supported[0] if supported else None,
    })
    print(summary, winners, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=ROOT / "volume-gap/audit.json")
    args = parser.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    run(args.archive, args.workspace, args.out)


if __name__ == "__main__":
    main()
