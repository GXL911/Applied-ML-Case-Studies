"""Rebuild the confirmed store-day mixture from the official Kaggle files."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import run_boosting_rounds as curve
import run_experiment as base
import run_store_day_mix as trial
import run_submission as kaggle


ROOT = Path(__file__).resolve().parent
FILENAME = "M5-store-day-mix-submission.csv"


def build(workspace, evidence, outputs, archive, destination):
    decision = evidence / "decision.json"
    report = evidence / "confirmation.json"
    lock_file = evidence / "confirmation_lock.json"
    confirmation = base.read_json(report)
    lock = base.read_json(lock_file)
    signature = trial.stamps(workspace / "data/m5.zip", workspace, outputs)
    assert confirmation["promote"] and lock["stamps"] == base.read_json(decision)["stamps"] == signature
    assert confirmation["lock_sha256"] == base.digest(lock_file)
    assert lock["selection_sha256"] == base.digest(decision)
    assert lock["predictions_sha256"] == base.digest(evidence / "confirmation_predictions.npz")
    csv = destination / FILENAME
    manifest = destination / "manifest.json"
    if csv.exists() or manifest.exists():
        raise ValueError("Choose a fresh output directory")

    registered = base.read_json(workspace / "submission-a/manifest.json")
    archive_digest = base.digest(archive)
    assert registered["archive_sha256"] == archive_digest
    blocks, template_ids, member_hashes = kaggle.load_inputs(archive)
    assert member_hashes == registered["archive_member_sha256"]
    history = workspace / "boosting-rounds"
    pressure_path = history / "d_1913_predictions.npz"
    pressure = base.read_json(history / "d_1913.json")
    assert pressure["stamps"] == signature["initial_curve_stamps"]
    assert pressure["predictions_sha256"] == base.digest(pressure_path)

    frames, sources = [], {}
    for (name, origin), (block, data, ids) in zip(kaggle.BLOCKS, blocks, strict=True):
        assert block == name and data.history.shape == (origin, len(ids))
        assert not data.history.flags.writeable
        point, timing = curve.forecast_checkpoints(data, origin, [100, 200], 200)
        if name == "validation":
            with np.load(pressure_path) as frozen:
                for arm in point:
                    np.testing.assert_array_equal(point[arm], frozen[arm])
        mix = trial.daily_mix(point, data.stores)
        frames.append(pd.DataFrame(mix.T, index=ids, columns=kaggle.FORECAST_COLUMNS))
        sources[name] = {"sales_cutoff": f"d_{origin}", "forecast_dates": data.dates(origin),
                         "training_origins": base.training_origins(origin), "timing": timing}
        print(f"{name}: checkpoint forecasts from d{origin} for {len(ids):,} series", flush=True)

    combined = pd.concat(frames, verify_integrity=True)
    assert set(combined.index) == set(template_ids)
    ordered = combined.reindex(template_ids)
    ordered.index.name = "id"
    temporary = csv.with_suffix(".tmp")
    ordered.to_csv(temporary, float_format="%.10f", lineterminator="\n", encoding="utf-8")
    check = pd.read_csv(temporary)
    assert check["id"].tolist() == template_ids.tolist()
    assert check.columns.tolist() == ["id", *kaggle.FORECAST_COLUMNS]
    values = check[kaggle.FORECAST_COLUMNS].to_numpy()
    assert np.isfinite(values).all() and (values >= 0).all()
    np.testing.assert_allclose(values, ordered.to_numpy(), rtol=0, atol=5.1e-11)
    temporary.replace(csv)
    base.write_json(manifest, {"file_name": FILENAME, "submission_sha256": base.digest(csv),
        "archive_sha256": archive_digest, "archive_member_sha256": member_hashes,
        "decision_sha256": base.digest(decision), "confirmation_sha256": base.digest(report),
        "builder_sha256": base.digest(Path(__file__)), "official_reader_sha256": base.digest(Path(kaggle.__file__)),
        "shape": list(check.shape), "blocks": sources, "template_order_match": True,
        "validation_both_checkpoints_bitwise_match": True})
    print(f"Saved {csv} SHA-256 {base.digest(csv)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--evidence", type=Path, default=ROOT / "store-day-mix")
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=ROOT / "official/m5-forecasting-accuracy.zip")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    build(args.workspace, args.evidence, args.outputs, args.archive, args.out_dir)


if __name__ == "__main__":
    main()
