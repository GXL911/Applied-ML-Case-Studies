"""Rebuild the confirmed independent upper-volume model from the official Kaggle archive."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import run_experiment as base
import run_history_extension as history
import run_independent_store_volume as trial
import run_store_day_mix as mix
import run_submission as kaggle


ROOT = Path(__file__).resolve().parent
FILENAME = "M5-independent-store-volume-submission.csv"


def build(workspace, evidence, outputs, archive, destination):
    selection = evidence / "decision.json"
    confirmation = evidence / "confirmation.json"
    lock_file = evidence / "confirmation_lock.json"
    holdout = base.read_json(confirmation)
    lock = base.read_json(lock_file)
    stamp = trial.stamp(workspace / "data/m5.zip", workspace, outputs)
    assert holdout["promote"] and lock["stamps"] == base.read_json(selection)["stamps"] == stamp
    assert holdout["lock_sha256"] == base.digest(lock_file) and lock["selection_sha256"] == base.digest(selection)
    assert lock["predictions_sha256"] == base.digest(evidence / "confirmation_predictions.npz")
    csv = destination / FILENAME
    manifest = destination / "manifest.json"
    if csv.exists() or manifest.exists():
        raise ValueError("Choose a fresh output directory")

    registered = base.read_json(workspace / "submission-a/manifest.json")
    archive_sha = base.digest(archive)
    assert archive_sha == registered["archive_sha256"]
    blocks, template, member_hashes = kaggle.load_inputs(archive)
    assert registered["archive_member_sha256"] == member_hashes
    frames, details = [], {}
    for (name, origin), (block, data, ids) in zip(kaggle.BLOCKS, blocks, strict=True):
        assert name == block and data.history.shape == (origin, len(ids)) and not data.history.flags.writeable
        checkpoints, timing = history.fit_span(data, origin, 6)
        baseline = mix.daily_mix(checkpoints, data.stores)
        totals, upper_timing = trial.fit_upper(data, origin)
        prediction = trial.blend(baseline, totals, data.stores)
        assert prediction.shape == (28, len(ids)) and np.isfinite(prediction).all() and (prediction >= 0).all()
        frames.append(pd.DataFrame(prediction.T.copy(), index=ids, columns=kaggle.FORECAST_COLUMNS))
        details[name] = {"sales_cutoff": f"d_{origin}", "forecast_dates": data.dates(origin),
                         "baseline_timing": timing, "upper_timing": upper_timing}
        print(f"{name} through d{origin}: {len(ids):,} series; {timing['fit_seconds']:.1f}s fit", flush=True)
    joined = pd.concat(frames, verify_integrity=True)
    assert set(joined.index) == set(template)
    ordered = joined.reindex(template)
    ordered.index.name = "id"
    temporary = csv.with_suffix(".tmp")
    ordered.to_csv(temporary, float_format="%.10f", lineterminator="\n", encoding="utf-8")
    checked = pd.read_csv(temporary)
    assert checked["id"].tolist() == template.tolist()
    assert checked.columns.tolist() == ["id", *kaggle.FORECAST_COLUMNS]
    values = checked[kaggle.FORECAST_COLUMNS].to_numpy()
    assert np.isfinite(values).all() and (values >= 0).all()
    np.testing.assert_allclose(values, ordered.to_numpy(), rtol=0, atol=5.1e-11)
    temporary.replace(csv)
    base.write_json(manifest, {"file_name": FILENAME, "shape": list(checked.shape), "archive_sha256": archive_sha,
        "archive_member_sha256": member_hashes, "submission_sha256": base.digest(csv),
        "selection_sha256": base.digest(selection), "confirmation_sha256": base.digest(confirmation),
        "builder_sha256": base.digest(Path(__file__)), "blocks": details, "template_order_match": True})
    print(f"Saved {csv}; SHA-256 {base.digest(csv)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--evidence", type=Path, default=ROOT / "independent-store-volume")
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=ROOT / "official/m5-forecasting-accuracy.zip")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    build(args.workspace, args.evidence, args.outputs, args.archive, args.out_dir)


if __name__ == "__main__":
    main()
