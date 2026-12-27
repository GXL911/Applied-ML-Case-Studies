"""Replay the confirmed store-day model from the original Kaggle archive."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import run_experiment as base
import run_store_day_profiles as experiment
from run_round04 import fit_seasonal
from run_submission import BLOCKS, FORECAST_COLUMNS, load_inputs


ROOT = Path(__file__).resolve().parent


def approval(evidence):
    development = evidence / "development.json"
    confirmation = evidence / "confirmation.json"
    lock_path = evidence / "confirmation_lock.json"
    scores = base.read_json(development)
    check = base.read_json(confirmation)
    lock = base.read_json(lock_path)
    selected = scores["selected"]
    assert check["promote"] and selected == lock["candidate"] == check["candidate"]
    assert scores["selection"][selected]["passes"]
    assert scores["signatures"]["code_sha256"] == base.digest(ROOT / "run_store_day_profiles.py")
    assert scores["signatures"]["question_sha256"] == base.digest(ROOT / "store_day_question.json")
    assert scores["signatures"]["scoring_code_sha256"] == base.digest(ROOT / "score_round02_confirmation.py")
    assert check["prediction_lock_sha256"] == base.digest(lock_path)
    assert lock["development_sha256"] == base.digest(development)
    return selected, base.digest(confirmation)


def build(archive, evidence, output):
    destination = output / "submission.csv"
    manifest = output / "manifest.json"
    if destination.exists() or manifest.exists():
        raise ValueError("Use a fresh output directory")
    selected, confirmation_digest = approval(evidence)
    blocks, template_ids, member_digests = load_inputs(archive)
    frames, sources = [], {}
    for (block, origin), (name, data, identifiers) in zip(BLOCKS, blocks, strict=True):
        assert block == name and data.history.shape == (origin, len(identifiers))
        a, training = fit_seasonal(data, origin)
        changed, checks = experiment.allocate_days(
            a, experiment.profiles(data, origin, [selected])[selected], data.stores,
        )
        frames.append(pd.DataFrame(changed.T, index=identifiers, columns=FORECAST_COLUMNS))
        sources[block] = {
            "last_observed_sales_day": f"d_{origin}", "training_origins": training["origins"],
            "dates": data.dates(origin), "store_week_total_checks": checks,
        }
        print(f"{block}: {len(identifiers)} rows from d_{origin}", flush=True)
    forecast = pd.concat(frames, verify_integrity=True)
    if set(forecast.index) != set(template_ids):
        raise ValueError("Forecast IDs differ from the Kaggle template")
    forecast = forecast.reindex(template_ids)
    forecast.index.name = "id"
    temporary = output / "submission.csv.tmp"
    forecast.to_csv(temporary, float_format="%.10f", lineterminator="\n", encoding="utf-8")
    back = pd.read_csv(temporary)
    assert back["id"].tolist() == template_ids.tolist() and back.columns.tolist() == ["id", *FORECAST_COLUMNS]
    np.testing.assert_allclose(back[FORECAST_COLUMNS].to_numpy(), forecast.to_numpy(), atol=5.1e-11, rtol=0)
    temporary.replace(destination)
    base.write_json(manifest, {
        "recipe": selected, "historical_confirmation_sha256": confirmation_digest,
        "archive_sha256": base.digest(archive), "archive_member_sha256": member_digests,
        "submission_sha256": base.digest(destination), "shape": list(back.shape), "blocks": sources,
        "code_sha256": base.digest(Path(__file__)),
    })
    print(base.digest(destination), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, default=ROOT / "store-day-profiles")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    build(args.archive, args.evidence, args.out_dir)


if __name__ == "__main__":
    main()
