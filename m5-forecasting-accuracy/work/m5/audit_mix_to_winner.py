"""Compare frozen final submissions and probe allocation on seen historical windows."""

import argparse
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np
import pandas as pd

import run_experiment as base
import run_store_weekday_change as historical
from run_bottleneck_audit import StoreDecomposition
from run_winner_gap import ARCHIVE_WINNER_SHA256, BANDS, load_prediction


ROOT = Path(__file__).resolve().parent


def final_comparison(archive, winner_archive, outputs, data):
    origin = base.CONFIG["final_origin"]
    truth = base.final_truth(archive, data, origin)
    with ZipFile(archive) as bundle, bundle.open("weights_evaluation.csv") as file:
        official = pd.read_csv(file)
    prepared, weight_error = data.metrics.prepare(
        data.history[:origin], data.prices(slice(origin - 28, origin)), official,
    )
    source = outputs / "M5-store-day-mix-kaggle-result.json"
    receipts = base.read_json(source)
    ids = data.panel["item_id"] + "_" + data.panel["store_id"] + "_evaluation"
    mix_file = outputs / receipts["submission"]["fileName"]
    assert base.digest(mix_file) == receipts["submission_sha256"]
    assert receipts["submission"]["status"] == "SubmissionStatus.COMPLETE"
    assert base.digest(winner_archive) == ARCHIVE_WINNER_SHA256
    mix = load_prediction(pd.read_csv(mix_file), ids)
    with ZipFile(winner_archive) as bundle, bundle.open("0001 YJ_STU.csv") as file:
        winner = load_prediction(pd.read_csv(file), ids)
    official_scores = {"mix": float(receipts["submission"]["privateScore"]), "winner": 0.52043}
    scores = {name: data.metrics.evaluate(prepared, truth, point)
              for name, point in (("mix", mix), ("winner", winner))}
    for name, value in official_scores.items():
        assert abs(scores[name]["wrmsse"] - value) < 1e-4
    layers = {name: val - scores["winner"]["by_level"][name] for name, val in scores["mix"]["by_level"].items()}
    old_file = outputs / "M5-winner-gap-results.json"
    old = base.read_json(old_file)
    np.testing.assert_allclose(list(old["scores"]["winner"]["by_level"].values()),
                               list(scores["winner"]["by_level"].values()), rtol=0, atol=1e-12)
    old_gap = {level: old["scores"]["direct"]["by_level"][level] - scores["winner"]["by_level"][level]
               for level in layers}
    bands = {name: {"remaining": sum(list(layers.values())[positions])/12,
                    "old": sum(list(old_gap.values())[positions])/12} for name, positions in BANDS.items()}
    assert np.isclose(sum(band["remaining"] for band in bands.values()),
                      scores["mix"]["wrmsse"] - scores["winner"]["wrmsse"], rtol=0, atol=1e-12)
    return {"dates": data.dates(origin), "scores": scores, "receipt_scores": official_scores,
            "gap_by_level": layers, "gap_contribution_bands": bands, "evaluation_weight_max_error": weight_error,
            "receipt_sha256": base.digest(source), "earlier_gap_report_sha256": base.digest(old_file)}


def development_probes(archive, workspace, outputs, data):
    curve = workspace / "boosting-rounds"
    frozen = base.read_json(curve / "decision.json")
    audit = base.read_json(outputs / "M5-boosting-reversal-audit.json")
    assert audit["source_sha256"] == base.digest(curve / "decision.json")
    cached = {row["origin"]: row["scores"]["001"]["wrmsse"] for row in audit["windows"]}
    hierarchy = StoreDecomposition(data.panel)
    result = []
    for row in frozen["windows"]:
        origin = row["origin"]
        file = curve / f"d_{origin}_predictions.npz"
        assert row["predictions_sha256"] == base.digest(file)
        with np.load(file) as forecast:
            volumes = hierarchy.components(forecast["100"])[0]
            _, department, item = hierarchy.components(forecast["200"])
            _, new_department, new_item = hierarchy.components(forecast["400"])
        actual = data.history[origin:origin+base.HORIZON]
        actual_volume, actual_department, actual_item = hierarchy.components(actual, (volumes, department, item))
        points = {name: hierarchy.combine(components) for name, components in {
            "baseline": (volumes, department, item), "department_400": (volumes, new_department, item),
            "item_400": (volumes, department, new_item), "all_shares_400": (volumes, new_department, new_item),
            "known_store_volume": (actual_volume, department, item),
            "known_department_share": (volumes, actual_department, item),
            "known_item_share": (volumes, department, actual_item),
        }.items()}
        for candidate in ("department_400", "item_400", "all_shares_400", "known_department_share", "known_item_share"):
            np.testing.assert_allclose((hierarchy.by_store @ points[candidate].T).T, volumes, rtol=1e-12, atol=1e-9)
        scores, _, _ = historical.score(archive, data, origin, points)
        baseline = scores["baseline"]["wrmsse"]
        assert abs(baseline - cached[origin]) < 1e-12
        gain = {arm: baseline - value["wrmsse"] for arm, value in scores.items() if arm != "baseline"}
        result.append({"origin": origin, "dates": row["dates"], "scores": scores, "gain_vs_mix": gain})
        print(origin, gain, flush=True)
    return {"windows": result, "mean_gain_vs_mix": {name: mean(row["gain_vs_mix"][name] for row in result)
                                                     for name in result[0]["gain_vs_mix"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--winner-archive", type=Path, default=ROOT / "data/winner.zip")
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--outputs", type=Path, required=True)
    args = parser.parse_args()
    environment = base.environment(args.archive)
    data = base.Data(args.archive)
    final = final_comparison(args.archive, args.winner_archive, args.outputs, data)
    print("Final", final["gap_contribution_bands"], flush=True)
    probes = development_probes(args.archive, args.workspace, args.outputs, data)
    output = args.outputs / "M5-store-day-mix-winner-gap.json"
    base.write_json(output, {"scope": "Final uses frozen submitted predictions for retrospective comparison only. "
        "Development uses four previously scored historical windows. True factors are hindsight diagnostics only.",
        "dataset_sha256": environment["dataset_sha256"], "code_sha256": base.digest(Path(__file__)),
        "winner_archive_sha256": ARCHIVE_WINNER_SHA256, "final": final, "historical_probes": probes})
    print(output, flush=True)


if __name__ == "__main__":
    main()
