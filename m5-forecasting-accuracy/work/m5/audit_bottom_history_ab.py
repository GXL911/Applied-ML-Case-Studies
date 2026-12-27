"""Attribute the frozen bottom-history A/B to forecast volume and allocation."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

import run_bottom_history_ab as trial
import run_experiment as base
from run_bottleneck_audit import CASES, FACTORS, StoreDecomposition, decompose
from score_round02_confirmation import scoring_support


def run(archive, outputs, origins):
    evidence = trial.ROOT / "bottom-history-ab"
    protocol = evidence / "protocol_lock.json"
    assert base.read_json(protocol)["stamps"] == trial.signature(archive, outputs)
    data = base.Data(archive)
    hierarchy = StoreDecomposition(data.panel)
    rows = []
    for origin in origins:
        record = base.read_json(evidence / f"d_{origin}.json")
        lock = evidence / f"d_{origin}_prediction_lock.json"
        frozen = base.read_json(lock)
        path = evidence / f"d_{origin}_predictions.npz"
        assert record["prediction_lock_sha256"] == base.digest(lock)
        assert frozen["predictions_sha256"] == base.digest(path) and frozen["protocol_sha256"] == base.digest(protocol)
        with np.load(path) as predictions:
            a = hierarchy.components(predictions["A"])
            b = hierarchy.components(predictions["B"], fallback=a)
        prepared, _, _, _ = scoring_support(data, origin)
        actual = data.history[origin:origin + trial.H]
        scores = {}
        for case in CASES:
            point = hierarchy.combine([(b if flag == "1" else a)[i] for i, flag in enumerate(case)])
            scores[case] = data.metrics.evaluate(prepared, actual, point)["wrmsse"]
        for case, arm in (("000", "A"), ("111", "B")):
            assert abs(scores[case] - record["scores"][arm]["wrmsse"]) < 1e-12
        single, apportioned = decompose(scores)
        rows.append({"origin": origin, "dates": record["dates"], "score_gains_by_factor": apportioned,
                     "single_factor_gains": single, "scores_by_case": scores})
        print(f"d{origin} {apportioned}", flush=True)
    if set(origins) == set((*trial.PRIMARY, *trial.STRESS)):
        base.write_json(outputs / "M5-bottom-history-ab-attribution.json", {
            "scope": "Attribution of frozen forecast changes in the development windows.", "protocol_sha256": base.digest(protocol),
            "windows": rows, "mean_gain_by_factor": {f: mean(row["score_gains_by_factor"][f] for row in rows) for f in FACTORS},
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=trial.ROOT / "data/m5.zip")
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--origins", type=int, nargs="+", choices=(*trial.PRIMARY, *trial.STRESS),
                        default=[*trial.PRIMARY, *trial.STRESS])
    args = parser.parse_args()
    run(args.archive, args.outputs, args.origins)
