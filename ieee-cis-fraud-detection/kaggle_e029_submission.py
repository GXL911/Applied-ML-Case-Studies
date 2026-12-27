"""Replay official E014 and score its unsupported-peer candidate E029."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from baseline import ID, TARGET, TIME, aligned_transactions, digest, encode, proxy_groups, read_core
from d3_chain_experiment import CHAIN, d3_links
from kaggle_batch_submission import make_submission, read_test_features
from parallel_experiments import UID_KEYS
from proxy_behavior_experiment import FEATURES, entity_statistics, feature_labels
from rolling_validation import DAY, GAP, frozen_setup, read_json, save_json, save_parquet

CONTROL = Path("reports/kaggle_batch_e014_e017_scores.json")
CHAIN_STUDY = Path("reports/d3_chain_results.json")
REPLAY_STUDY = Path("reports/D3_UNSUPPORTED_PEERS_REPLAY.md")
CSV_SCHEMA = {ID: pl.Int64, TARGET: pl.Float64}
EXPECTED_MASK_ROWS = 64_148


def unsupported_w(stream: pl.DataFrame, is_test: np.ndarray, coarse: pl.DataFrame) -> np.ndarray:
    if not stream[ID].equals(coarse[ID]):
        raise ValueError("Coarse features do not match the transaction stream")
    fit, test = (stream.filter(pl.Series(mask)) for mask in (~is_test, is_test))
    links = d3_links(stream)
    keys = stream.select(TIME).hstack(links.select(CHAIN))
    peers = keys.select((pl.col(TIME).n_unique().over(CHAIN) > 1) & pl.col(CHAIN).is_not_null()).to_series()
    original_peer = coarse[feature_labels("batch")[0]].fill_null(0).to_numpy()[is_test] > 0
    unseen = proxy_groups(fit, test, UID_KEYS)["unseen_complete"]
    w = test["ProductCD"].fill_null("").to_numpy() == "W"
    return w & unseen & original_peer & ~peers.to_numpy()[is_test]


def build(data: Path, out: Path) -> None:
    prior, files = frozen_setup(data)
    control = read_json(CONTROL)
    receipt = control["submissions"]["e014"]
    run = Path(control["run_directory"])
    control_manifest = run / "manifest.json"
    reference = read_json(control_manifest)
    old_csv, model_path = run / receipt["fileName"], run / "e014.txt"
    chain = read_json(CHAIN_STUDY)
    sources = {p: digest(Path(p)) for p in (
        "baseline.py", "d3_chain_experiment.py", "kaggle_batch_submission.py", "parallel_experiments.py",
        "proxy_behavior_experiment.py", "rolling_validation.py",
    )}
    if (
        digest(control_manifest) != control["manifest_sha256"]
        or digest(old_csv) != receipt["csv_sha256"]
        or digest(model_path) != receipt["model_sha256"]
        or reference["driver_sha256"] != sources["kaggle_batch_submission.py"]
        or any(sources[p] != sha for p, sha in reference["related_source_hashes"].items())
        or reference["arms"]["e014"] != list(UID_KEYS)
        or chain["status"] != "D3_CHAIN_COMPLETE"
        or chain["manifest"]["driver_sha256"] != sources["d3_chain_experiment.py"]
        or any(reference[k] != prior[k] for k in ("data_files", "model", "versions"))
    ):
        raise ValueError("The scored model or the frozen chain definition changed")

    train, test = read_core(data, labelled=True), read_core(data, labelled=False)
    gap = int(test[TIME].min() - train[TIME].max())
    if (gap != GAP or train[ID].is_in(test[ID].implode()).any()
            or (train.height, test.height) != (reference["train_rows"], reference["test_rows"])):
        raise ValueError("Official E014 row boundary changed")
    base = aligned_transactions(data, train)
    base = pl.concat([base, read_test_features(data, test, base.columns)], rechunk=False)
    fields = [*base.columns, *FEATURES]
    if fields != reference["features"]:
        raise ValueError("Official E014 model fields changed")
    stream = pl.concat([p.select(ID, TIME, "card1", "addr1") for p in (train, test)])
    stream = stream.hstack(base.select("D1", "D3", "TransactionAmt", "C13", "ProductCD"))
    stream = stream.with_columns((pl.col(TIME) / DAY - pl.col("D1").cast(pl.Float64))
                                 .floor().cast(pl.Int32).alias(UID_KEYS[-1]))
    is_test = np.arange(base.height) >= train.height
    fit, query, _, unknown = encode(base, is_test)
    del base, fit
    if unknown != reference["test_unseen_categories"]:
        raise ValueError("E014 category encoding changed")

    coarse = entity_statistics(stream, UID_KEYS)
    mask = unsupported_w(stream, is_test, coarse)
    if int(mask.sum()) != EXPECTED_MASK_ROWS:
        raise ValueError("Eligibility no longer matches the official unlabeled audit")
    block = coarse.select(feature_labels("batch")).to_numpy()[is_test]
    booster = lgb.Booster(model_file=str(model_path))
    threads = prior["model"]["n_jobs"]
    if booster.feature_name() != fields:
        raise ValueError("Saved E014 booster has different model fields")
    original = booster.predict(np.column_stack((query, block)), num_threads=threads)
    template = pl.read_csv(data / "sample_submission.csv", schema_overrides=CSV_SCHEMA)
    old = make_submission(template, test[ID], original)
    if not old.equals(pl.read_csv(old_csv, schema_overrides=CSV_SCHEMA)):
        raise ValueError("Official feature matrix did not reproduce the scored E014 file")
    print(f"Exactly replayed {len(original):,} archived E014 scores", flush=True)
    replacement = np.full((int(mask.sum()), len(FEATURES)), np.nan, dtype=np.float32)
    replacement[:, 0] = 0
    predicted = original.copy()
    predicted[mask] = booster.predict(np.column_stack((query[mask], replacement)), num_threads=threads)
    changed = predicted != original
    if np.any(changed & ~mask) or not changed.any():
        raise ValueError("The inference-only adjustment changed the wrong rows")
    result = make_submission(template, test[ID], predicted)
    csv_path = out / "e029.csv"
    temp = csv_path.with_suffix(".tmp")
    result.write_csv(temp)
    if not result.equals(pl.read_csv(temp, schema_overrides=CSV_SCHEMA)):
        raise ValueError("Candidate CSV failed round-trip validation")
    temp.replace(csv_path)
    selection = out / "eligible.parquet"
    save_parquet(selection, test.select(ID).filter(pl.Series(mask)))
    run_report = {
        "status": "READY_FOR_KAGGLE", "candidate": "e029", "run_directory": out.as_posix(),
        "driver_sha256": digest(Path(__file__)), "related_source_sha256": sources, "data_files": files,
        "versions": prior["versions"], "control_submission_ref": receipt["ref"],
        "control_score_receipt_sha256": digest(CONTROL), "control_manifest_sha256": digest(control_manifest),
        "control_model_sha256": digest(model_path), "control_csv_sha256": digest(old_csv),
        "chain_study_sha256": digest(CHAIN_STUDY), "local_replay_sha256": digest(REPLAY_STUDY),
        "candidate_csv_sha256": digest(csv_path), "eligible_ids_sha256": digest(selection),
        "train_rows": train.height, "test_rows": test.height, "eligible_rows": int(mask.sum()),
        "changed_rows": int(changed.sum()), "increased_scores": int((predicted > original).sum()),
        "decreased_scores": int((predicted < original).sum()), "outside_mask_changed": int((changed & ~mask).sum()),
    }
    save_json(out / "report.json", run_report)
    print(f"Validated {csv_path} with {int(changed.sum()):,} changed scores", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    args = parser.parse_args()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    out = Path("artifacts/experiments") / f"kaggle-e029-{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    print(f"Kaggle E029 candidate: {out}", flush=True)
    build(args.data, out)


if __name__ == "__main__":
    main()
