"""Build the confirmed guarded mixture using the incumbent CSV and a longer fit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

import run_experiment as base
import run_guarded_history_extension as trial
import run_history_extension as history
import run_store_day_mix as mix
import run_submission as kaggle
from run_winner_gap import load_prediction


ROOT = Path(__file__).resolve().parent
FILENAME = "M5-guarded-history-submission.csv"


def forecast_block(archive, incumbent, index, registered):
    loaded, _, member_hashes = kaggle.load_inputs(archive)
    assert member_hashes == registered
    name, origin = kaggle.BLOCKS[index]
    block, data, ids = loaded[index]
    assert block == name and data.history.shape == (origin, len(ids)) and not data.history.flags.writeable
    existing = load_prediction(pd.read_csv(incumbent), ids)
    checkpoints, timing = history.fit_span(data, origin, 13)
    prediction = trial.guarded(existing, mix.daily_mix(checkpoints, data.stores), data.stores)
    assert prediction.shape == (28, len(ids)) and np.isfinite(prediction).all() and (prediction >= 0).all()
    print(f"{name} through d{origin}: {timing['fit_seconds']:.1f}s fit", flush=True)
    return name, pd.DataFrame(prediction.T.copy(), index=ids, columns=kaggle.FORECAST_COLUMNS), {
        "sales_cutoff": f"d_{origin}", "forecast_dates": data.dates(origin), "timing": timing}


def build(workspace, evidence, outputs, archive, destination):
    decision = evidence / "decision.json"
    confirmation = evidence / "confirmation.json"
    lock_path = evidence / "confirmation_lock.json"
    holdout = base.read_json(confirmation)
    lock = base.read_json(lock_path)
    stamps = trial.stamp(workspace / "data/m5.zip", workspace, outputs)
    assert holdout["promote"] and lock["stamps"] == base.read_json(decision)["stamps"] == stamps
    assert holdout["lock_sha256"] == base.digest(lock_path) and lock["selection_sha256"] == base.digest(decision)
    assert lock["predictions_sha256"] == base.digest(evidence / "confirmation_predictions.npz")
    csv = destination / FILENAME
    manifest = destination / "manifest.json"
    if csv.exists() or manifest.exists():
        raise ValueError("Choose a fresh output directory")
    registered = base.read_json(workspace / "submission-a/manifest.json")
    archive_sha = base.digest(archive)
    assert archive_sha == registered["archive_sha256"]
    receipt = base.read_json(outputs / "M5-store-day-mix-kaggle-result.json")
    incumbent = outputs / receipt["submission"]["fileName"]
    assert base.digest(incumbent) == receipt["submission_sha256"]
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(forecast_block, archive, incumbent, index, registered["archive_member_sha256"])
                for index in range(len(kaggle.BLOCKS))]
        blocks = [job.result() for job in jobs]
    with ZipFile(archive) as bundle, bundle.open("sample_submission.csv") as source:
        template = pd.read_csv(source, usecols=["id"])["id"]
    frames = [frame for _, frame, _ in blocks]
    joined = pd.concat(frames, verify_integrity=True)
    assert set(template) == set(joined.index) and len(template) == len(joined)
    ordered = joined.reindex(template)
    ordered.index.name = "id"
    temporary = csv.with_suffix(".tmp")
    ordered.to_csv(temporary, float_format="%.10f", lineterminator="\n", encoding="utf-8")
    check = pd.read_csv(temporary)
    assert check["id"].tolist() == template.tolist()
    assert check.columns.tolist() == ["id", *kaggle.FORECAST_COLUMNS]
    values = check[kaggle.FORECAST_COLUMNS].to_numpy()
    assert values.shape == (60980, 28) and np.isfinite(values).all() and (values >= 0).all()
    np.testing.assert_allclose(values, ordered.to_numpy(), rtol=0, atol=5.1e-11)
    temporary.replace(csv)
    base.write_json(manifest, {"file_name": FILENAME, "shape": list(check.shape), "template_order_match": True,
        "archive_sha256": archive_sha, "archive_member_sha256": registered["archive_member_sha256"],
        "incumbent_submission_sha256": receipt["submission_sha256"], "submission_sha256": base.digest(csv),
        "selection_sha256": base.digest(decision), "confirmation_sha256": base.digest(confirmation),
        "builder_sha256": base.digest(Path(__file__)), "blocks": {name: metadata for name, _, metadata in blocks}})
    print(f"Saved {csv}; SHA-256 {base.digest(csv)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--evidence", type=Path, default=ROOT / "guarded-history")
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=ROOT / "official/m5-forecasting-accuracy.zip")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    build(args.workspace, args.evidence, args.outputs, args.archive, args.out_dir)


if __name__ == "__main__":
    main()
