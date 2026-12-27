"""Compare frozen M5 submissions with the released winning forecast."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

import run_experiment as base


ROOT = Path(__file__).resolve().parent
ARCHIVE_WINNER_SHA256 = "760cea75b23e7e2877308254f926427687349258326102ba7caa0030facde8ce"
HORIZON_COLUMNS = [f"F{horizon}" for horizon in range(1, 29)]
BANDS = {
    "levels_1_to_3_total_state_store": slice(0, 3),
    "levels_4_to_9_category_department": slice(3, 9),
    "levels_10_to_12_item": slice(9, 12),
}


def load_prediction(table, ids):
    if table.columns.tolist() != ["id", *HORIZON_COLUMNS] or not table["id"].is_unique:
        raise ValueError("Unexpected forecast IDs or columns")
    point = table.set_index("id").reindex(ids)[HORIZON_COLUMNS].to_numpy(dtype=np.float64).T
    assert point.shape == (28, 30_490) and np.isfinite(point).all() and (point >= 0).all()
    return point


def compare(archive, winner_archive, submissions_dir, output):
    origin = base.CONFIG["final_origin"]
    settings = base.environment(archive)
    data = base.Data(archive)
    truth = base.final_truth(archive, data, origin)
    ids = data.panel["item_id"] + "_" + data.panel["store_id"] + "_evaluation"
    with ZipFile(archive) as bundle, bundle.open("weights_evaluation.csv") as source:
        official = pd.read_csv(source)
    prepared, weight_difference = data.metrics.prepare(
        data.history[:origin], data.prices(slice(origin - 28, origin)), official,
    )
    receipts = base.read_json(submissions_dir / "M5-Kaggle-late-results.json")
    predictions, evidence = {}, {}
    for item in receipts["submissions"]:
        file = submissions_dir / item["file_name"]
        assert base.digest(file) == item["submission_sha256"]
        predictions[item["candidate"]] = load_prediction(pd.read_csv(file), ids)
        evidence[item["candidate"]] = {
            "submission_ref": item["submission_ref"], "csv_sha256": item["submission_sha256"],
            "official_wrmsse": float(item["kaggle_private_wrmsse"]),
        }
    champ_sha = base.digest(winner_archive)
    if champ_sha != ARCHIVE_WINNER_SHA256:
        raise ValueError("Winner archive differs from the pinned reference")
    with ZipFile(winner_archive) as bundle, bundle.open("0001 YJ_STU.csv") as source:
        predictions["winner"] = load_prediction(pd.read_csv(source), ids)
    evidence["winner"] = {
        "archive_sha256": champ_sha, "official_wrmsse": 0.52043,
        "archive_source": "https://github.com/Nixtla/m5-forecasts/raw/72b8e7fd3b565b3c538adcb1d1a05117d8562d7e/forecasts/0001%20YJ_STU.zip",
    }
    result = {}
    totals = truth.sum(axis=0).sum()
    for key, forecast in predictions.items():
        scored = data.metrics.evaluate(prepared, truth, forecast)
        score_difference = scored["wrmsse"] - evidence[key]["official_wrmsse"]
        assert abs(score_difference) < 1e-4
        scored.update(evidence[key])
        scored["local_minus_official"] = score_difference
        scored["aggregate_unit_bias"] = float(forecast.sum() / totals - 1.0)
        result[key] = scored
    ordered_layers = list(result["direct"]["by_level"])
    bands = {}
    for group, sl in BANDS.items():
        levels = ordered_layers[sl]
        contributions = {key: sum(scores["by_level"][layer] for layer in levels) / 12
                         for key, scores in result.items()}
        bands[group] = {
            "levels": levels,
            "contribution_to_total_by_forecast": contributions,
            "direct_minus_winner": contributions["direct"] - contributions["winner"],
            "calendar_minus_direct": contributions["calendar"] - contributions["direct"],
        }
    assert np.isclose(sum(x["direct_minus_winner"] for x in bands.values()),
                      result["direct"]["wrmsse"] - result["winner"]["wrmsse"], atol=1e-12)
    assert np.isclose(sum(x["calendar_minus_direct"] for x in bands.values()),
                      result["calendar"]["wrmsse"] - result["direct"]["wrmsse"], atol=1e-12)
    output.parent.mkdir(parents=True, exist_ok=True)
    base.write_json(output, {
        "scope": "One retrospective comparison on the original published final window, after submissions were frozen and scored. Neither the winning forecast nor these labels are training or feature inputs.",
        "origin": origin, "dates": data.dates(origin), "environment": settings,
        "receipts_sha256": base.digest(submissions_dir / "M5-Kaggle-late-results.json"),
        "evaluation_weight_max_error": weight_difference, "scores": result, "bands": bands,
    })
    for key, line in result.items():
        print(key, line["wrmsse"], line["official_wrmsse"], line["aggregate_unit_bias"], flush=True)
    for name, block in bands.items():
        print(name, block["direct_minus_winner"], block["calendar_minus_direct"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--winner", type=Path, default=ROOT / "data/winner.zip")
    parser.add_argument("--submissions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    compare(args.archive, args.winner, args.submissions, args.out)


if __name__ == "__main__":
    main()
