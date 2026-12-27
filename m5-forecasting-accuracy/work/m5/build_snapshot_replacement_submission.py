"""Generate the Kaggle submission for the frozen one-replacement Poisson model."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import run_experiment as base
import run_snapshot_replacement as experiment
import run_submission as kaggle


ROOT = Path(__file__).resolve().parent
CANDIDATE = "1"


def build(workspace, outputs, archive, out_dir):
    evidence = workspace / "snapshot-replacement"
    decision_file = evidence / "decision.json"
    confirmation_file = evidence / "confirmation_summer.json"
    lock_file = evidence / "confirmation_summer_lock.json"
    decision = base.read_json(decision_file)
    confirmation = base.read_json(confirmation_file)
    lock = base.read_json(lock_file)
    signature = experiment.stamp(workspace / "data/m5.zip", workspace, outputs)
    assert decision["stamps"] == confirmation["stamps"] == lock["stamps"] == signature
    assert decision["groups"]["summer"]["selected"] == confirmation["selected"] == CANDIDATE
    assert confirmation["confirmed"] and lock["selection_sha256"] == base.digest(decision_file)
    assert confirmation["lock_sha256"] == base.digest(lock_file)
    assert lock["predictions_sha256"] == base.digest(evidence / "confirmation_summer_predictions.npz")

    destination = out_dir / "M5-one-snapshot-submission.csv"
    manifest = out_dir / "manifest.json"
    if destination.exists() or manifest.exists():
        raise ValueError("Choose a fresh submission output directory")
    registered = base.read_json(workspace / "submission-a/manifest.json")
    archive_digest = base.digest(archive)
    assert archive_digest == registered["archive_sha256"]
    blocks, template_ids, digests = kaggle.load_inputs(archive)
    assert digests == registered["archive_member_sha256"]

    validation = evidence / "d_1913_predictions.npz"
    validation_record = base.read_json(evidence / "d_1913.json")
    assert validation_record["stamps"] == signature
    assert validation_record["predictions_sha256"] == base.digest(validation)
    with np.load(validation) as file:
        frozen_validation = file[CANDIDATE]

    frames, metadata = [], {}
    for (name, origin), (block, data, ids) in zip(kaggle.BLOCKS, blocks, strict=True):
        assert name == block and data.history.shape == (origin, len(ids))
        assert not data.history.flags.writeable
        forecast, timing = experiment.fit(data, origin, CANDIDATE)
        if name == "validation":
            np.testing.assert_array_equal(forecast, frozen_validation)
        frames.append(pd.DataFrame(forecast.T, index=ids, columns=kaggle.FORECAST_COLUMNS))
        metadata[name] = {"sales_cutoff": f"d_{origin}", "forecast_dates": data.dates(origin),
                          "training_origins": [origin - 364, *base.training_origins(origin)[1:]],
                          "training_rows": len(ids) * base.HORIZON * len(base.training_origins(origin)),
                          "timing": timing}
        print(f"{name}: {len(ids):,} series through d{origin}, fit {timing['fit_seconds']:.1f}s", flush=True)

    combined = pd.concat(frames, verify_integrity=True)
    assert set(combined.index) == set(template_ids)
    ordered = combined.reindex(template_ids)
    ordered.index.name = "id"
    temporary = destination.with_suffix(".tmp")
    ordered.to_csv(temporary, float_format="%.10f", lineterminator="\n", encoding="utf-8")
    check = pd.read_csv(temporary)
    assert check["id"].tolist() == template_ids.tolist()
    assert check.columns.tolist() == ["id", *kaggle.FORECAST_COLUMNS]
    values = check[kaggle.FORECAST_COLUMNS].to_numpy()
    assert np.isfinite(values).all() and (values >= 0).all()
    np.testing.assert_allclose(values, ordered.to_numpy(), rtol=0, atol=5.1e-11)
    temporary.replace(destination)
    base.write_json(manifest, {"recipe": "replace one training snapshot with the previous year",
        "official_archive_sha256": archive_digest, "archive_member_sha256": digests,
        "decision_sha256": base.digest(decision_file), "confirmation_sha256": base.digest(confirmation_file),
        "builder_sha256": base.digest(Path(__file__)), "official_reader_sha256": base.digest(Path(kaggle.__file__)),
        "environment": signature, "parameters": base.CONFIG["lightgbm"], "rounds": base.CONFIG["boost_rounds"],
        "shape": list(check.shape), "blocks": metadata, "validation_bitwise_match": True,
        "validation_replay_wrmsse": validation_record["scores"][CANDIDATE]["wrmsse"],
        "template_order_match": True, "submission_sha256": base.digest(destination)})
    print(f"Saved {destination} SHA-256 {base.digest(destination)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=ROOT / "official/m5-forecasting-accuracy.zip")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    build(args.workspace, args.outputs, args.archive, args.out_dir)


if __name__ == "__main__":
    main()
