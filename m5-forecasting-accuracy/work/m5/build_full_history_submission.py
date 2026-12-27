"""Replay the original 13-snapshot model as a comparison submission."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

import run_experiment as base
import run_history_extension as history
import run_store_day_mix as mix
import run_submission as kaggle


ROOT = Path(__file__).resolve().parent
FILENAME = "M5-history-extension-submission.csv"


def build_block(archive, index, registered):
    blocks, _, member_hashes = kaggle.load_inputs(archive)
    assert member_hashes == registered
    block, data, ids = blocks[index]
    name, origin = kaggle.BLOCKS[index]
    assert name == block and data.history.shape == (origin, len(ids)) and not data.history.flags.writeable
    points, timing = history.fit_span(data, origin, history.QUESTION["candidate_snapshots"])
    prediction = mix.daily_mix(points, data.stores)
    assert prediction.shape == (28, len(ids)) and np.isfinite(prediction).all() and (prediction >= 0).all()
    frame = pd.DataFrame(prediction.T.copy(), index=ids, columns=kaggle.FORECAST_COLUMNS)
    print(f"{name} through d{origin}: {timing['fit_seconds']:.1f}s fit", flush=True)
    return name, frame, {"sales_cutoff": f"d_{origin}", "forecast_dates": data.dates(origin), "timing": timing}


def build(workspace, outputs, archive, destination):
    evidence = workspace / "history-extension"
    choice = evidence / "decision.json"
    confirmation = evidence / "confirmation.json"
    lock_path = evidence / "confirmation_lock.json"
    lock = base.read_json(lock_path)
    outcome = base.read_json(confirmation)
    signature = history.stamp(workspace / "data/m5.zip", workspace, outputs)
    assert base.read_json(choice)["stamps"] == lock["stamps"] == signature
    assert lock["selection_sha256"] == base.digest(choice) and outcome["lock_sha256"] == base.digest(lock_path)
    assert lock["predictions_sha256"] == base.digest(evidence / "confirmation_predictions.npz")
    csv = destination / FILENAME
    manifest = destination / "manifest.json"
    if csv.exists() or manifest.exists():
        raise ValueError("Choose a fresh submission output directory")

    source = base.read_json(workspace / "submission-a/manifest.json")
    archive_sha = base.digest(archive)
    assert source["archive_sha256"] == archive_sha
    member_hashes = source["archive_member_sha256"]
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(build_block, archive, index, member_hashes) for index in range(len(kaggle.BLOCKS))]
        blocks = [job.result() for job in jobs]
    with ZipFile(archive) as bundle, bundle.open("sample_submission.csv") as file:
        template = pd.read_csv(file, usecols=["id"])["id"]
    joined = pd.concat([frame for _, frame, _ in blocks], verify_integrity=True)
    assert len(template) == len(joined) and set(template) == set(joined.index)
    ordered = joined.reindex(template)
    ordered.index.name = "id"
    temporary = csv.with_suffix(".tmp")
    ordered.to_csv(temporary, float_format="%.10f", lineterminator="\n", encoding="utf-8")
    check = pd.read_csv(temporary)
    assert check["id"].tolist() == template.tolist()
    assert check.columns.tolist() == ["id", *kaggle.FORECAST_COLUMNS] and check.shape == (60980, 29)
    values = check[kaggle.FORECAST_COLUMNS].to_numpy()
    assert np.isfinite(values).all() and (values >= 0).all()
    np.testing.assert_allclose(values, ordered.to_numpy(), rtol=0, atol=5.1e-11)
    temporary.replace(csv)
    base.write_json(manifest, {"file_name": FILENAME, "shape": list(check.shape), "role": "comparison",
        "historical_confirmation_passed": outcome["promote"], "archive_sha256": archive_sha,
        "archive_member_sha256": member_hashes, "submission_sha256": base.digest(csv),
        "selection_sha256": base.digest(choice), "confirmation_sha256": base.digest(confirmation),
        "builder_sha256": base.digest(Path(__file__)), "template_order_match": True,
        "blocks": {name: data for name, _, data in blocks}})
    print(f"Saved {csv}; SHA-256 {base.digest(csv)}", flush=True)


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
