"""Fit full-data E031 with the frozen training-only card1 frequency definition."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from baseline import CATEGORIES, ID, TARGET, TIME, aligned_transactions, digest, encode, read_core
from card1_frequency_experiment import ARMS, FREQUENCY, HISTORICAL, RAW, frequency_features
from kaggle_batch_submission import make_arm, make_submission, read_test_features
from parallel_experiments import UID_KEYS
from proxy_behavior_experiment import FEATURES, entity_statistics, feature_labels
from rolling_validation import DAY, GAP, frozen_setup, read_json, save_json

CONTROL = Path("reports/kaggle_batch_e014_e017_scores.json")
STUDY = Path("reports/card1_frequency_results.json")
CSV_SCHEMA = {ID: pl.Int64, TARGET: pl.Float64}


def build(data: Path, out: Path) -> None:
    prior, files = frozen_setup(data)
    control, study = read_json(CONTROL), read_json(STUDY)
    control_run = Path(control["run_directory"])
    control_manifest = control_run / "manifest.json"
    reference = read_json(control_manifest)
    baseline = control["submissions"]["e014"]
    baseline_model, baseline_csv = control_run / "e014.txt", control_run / baseline["fileName"]
    sources = {name: digest(Path(name)) for name in ("card1_frequency_experiment.py", "kaggle_batch_submission.py")}
    if (
        digest(control_manifest) != control["manifest_sha256"]
        or digest(baseline_model) != baseline["model_sha256"]
        or digest(baseline_csv) != baseline["csv_sha256"]
        or reference["arms"]["e014"] != list(UID_KEYS)
        or reference["driver_sha256"] != sources["kaggle_batch_submission.py"]
        or study["status"] != "CARD1_FREQUENCY_COMPLETE"
        or study["candidate"] != "e031" or study["confirmation"] is None
        or study["manifest"]["driver_sha256"] != sources["card1_frequency_experiment.py"]
        or study["manifest"]["arms"]["e031"] != list(ARMS["e031"])
        or ARMS["e031"] != (HISTORICAL, False)
    ):
        raise ValueError("The archived E014 control or confirmed E031 recipe changed")
    for spec, key in ((reference, "related_source_hashes"), (study["manifest"], "related_source_sha256")):
        if any(spec[k] != prior[k] for k in ("data_files", "model", "versions")):
            raise ValueError("E014 and E031 use different official data, software or training settings")
        for name, expected in spec[key].items():
            if digest(Path(name)) != expected:
                raise ValueError(f"Archived source changed: {name}")
            sources[name] = expected

    train, test = read_core(data, labelled=True), read_core(data, labelled=False)
    gap = int(test[TIME].min() - train[TIME].max())
    positives = int(train[TARGET].sum())
    if (gap != GAP or train[ID].is_in(test[ID].implode()).any()
            or (train.height, test.height, positives)
            != (reference["train_rows"], reference["test_rows"], reference["train_positives"])):
        raise ValueError("Official E014 training and test boundary changed")
    template = pl.read_csv(data / "sample_submission.csv", schema_overrides=CSV_SCHEMA)
    base = aligned_transactions(data, train)
    base = pl.concat([base, read_test_features(data, test, base.columns)], rechunk=False)
    inherited_names = [*base.columns, *FEATURES]
    if inherited_names != reference["features"]:
        raise ValueError("Unexpected E014 feature set")
    stream = pl.concat([part.select(ID, TIME, RAW, "addr1") for part in (train, test)])
    stream = stream.hstack(base.select("D1", "TransactionAmt", "C13"))
    stream = stream.with_columns((pl.col(TIME) / DAY - pl.col("D1").cast(pl.Float64))
                                 .floor().cast(pl.Int32).alias(UID_KEYS[-1]))
    is_test = np.arange(base.height) >= train.height
    fit, query, _, unknown = encode(base, is_test)
    del base
    if unknown != reference["test_unseen_categories"]:
        raise ValueError("E014 category encoding changed")
    anchor = entity_statistics(stream, UID_KEYS)
    frequency = frequency_features(stream, is_test)
    if not anchor[ID].equals(stream[ID]) or not frequency[ID].equals(stream[ID]):
        raise ValueError("E031 features changed official transaction order")
    shared = anchor.select(feature_labels("batch")).to_numpy()
    count = frequency[HISTORICAL].to_numpy()
    control_query = np.column_stack((query, shared[is_test]))
    e014 = lgb.Booster(model_file=str(baseline_model))
    replay = e014.predict(control_query, num_threads=prior["model"]["n_jobs"])
    if not make_submission(template, test[ID], replay).equals(pl.read_csv(baseline_csv, schema_overrides=CSV_SCHEMA)):
        raise ValueError("Unchanged inputs failed to reproduce every submitted E014 score")
    print(f"Exactly replayed {test.height:,} archived E014 scores", flush=True)

    keep = [i for i, name in enumerate(inherited_names) if name != RAW]
    fields = [inherited_names[i] for i in keep] + [FREQUENCY]
    categories = [i for i, name in enumerate(fields) if name in CATEGORIES]
    fit = np.column_stack((fit, shared[~is_test]))
    manifest = {
        "driver_sha256": digest(Path(__file__)), "related_source_sha256": sources,
        "local_study_sha256": digest(STUDY), "control_score_receipt_sha256": digest(CONTROL),
        "control_manifest_sha256": digest(control_manifest), "control_submission_ref": baseline["ref"],
        "control_csv_sha256": digest(baseline_csv), "control_model_sha256": digest(baseline_model),
        "data_files": files, "versions": prior["versions"], "model": prior["model"],
        "official_gap_seconds": gap, "train_rows": train.height, "train_positives": positives, "test_rows": test.height,
        "features": fields, "removed_field": RAW, "added_field": FREQUENCY, "frequency_scope": HISTORICAL,
        "test_rows_with_training_card1": int((count[is_test] > 0).sum()),
    }
    path = out / "manifest.json"
    save_json(path, manifest)
    manifest_sha = digest(path)
    arm = make_arm(
        out, "e031", np.column_stack((fit[:, keep], count[~is_test])),
        np.column_stack((control_query[:, keep], count[is_test])), train[TARGET].to_numpy(),
        fields, categories, prior["model"], manifest_sha, template, test[ID],
    )
    if arm["csv_sha256"] == manifest["control_csv_sha256"]:
        raise ValueError("E031 and E014 yielded identical submission files")
    save_json(out / "report.json", {"status": "READY_FOR_KAGGLE", "run_directory": out.as_posix(),
                                     "manifest_sha256": manifest_sha, "e031": arm})
    print(f"Saved {out / 'report.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.resume:
        out = args.resume
        if not out.is_dir() or not out.name.startswith("kaggle-e031-"):
            parser.error("--resume expects an existing kaggle-e031 directory")
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        out = Path("artifacts/experiments") / f"kaggle-e031-{stamp}"
        out.mkdir(parents=True, exist_ok=False)
    print(f"Kaggle E031 run: {out}", flush=True)
    build(args.data, out)


if __name__ == "__main__":
    main()
