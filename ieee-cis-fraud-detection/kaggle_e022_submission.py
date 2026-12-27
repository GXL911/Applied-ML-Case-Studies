"""Build the IEEE-CIS E022 late-submission file on the same basis as E014."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

import kaggle_batch_submission as batch_submission
import proxy_group_features as group_features
from baseline import ID, TARGET, TIME, aligned_transactions, digest, encode, read_core
from parallel_experiments import UID_KEYS
from proxy_behavior_experiment import FEATURES, entity_statistics, feature_labels
from rolling_validation import DAY, GAP, frozen_setup, read_json, save_json

CONTROL_SCORE = Path("reports/kaggle_batch_e014_e017_scores.json")
LOCAL_STUDY = Path("reports/proxy_group_features_results.json")
CSV_SCHEMA = {ID: pl.Int64, TARGET: pl.Float64}


def build(data: Path, out: Path) -> None:
    prior, files = frozen_setup(data)
    local = read_json(LOCAL_STUDY)
    control = read_json(CONTROL_SCORE)
    control_run = Path(control["run_directory"])
    control_manifest = control_run / "manifest.json"
    reference = read_json(control_manifest)
    control_arm = control["submissions"]["e014"]
    control_csv = control_run / control_arm["fileName"]
    control_model = control_run / "e014.txt"
    sources = {str(Path(module.__file__).name): digest(Path(module.__file__)) for module in (
        batch_submission, group_features,
    )}
    added_fields = list(group_features.ARMS["e022"])
    if (
        digest(control_manifest) != control["manifest_sha256"]
        or digest(control_csv) != control_arm["csv_sha256"]
        or digest(control_model) != control_arm["model_sha256"]
        or reference["driver_sha256"] != sources["kaggle_batch_submission.py"]
        or reference["arms"]["e014"] != list(UID_KEYS)
        or local["status"] != "PROXY_GROUP_FEATURES_COMPLETE"
        or local["manifest"]["driver_sha256"] != sources["proxy_group_features.py"]
        or local["manifest"]["arms"]["e022"] != added_fields
    ):
        raise ValueError("The archived Kaggle control or local E022 definition changed")
    for spec, source_key in ((reference, "related_source_hashes"),
                             (local["manifest"], "related_source_sha256")):
        if any(spec[key] != value for key, value in (("model", prior["model"]),
                                                     ("versions", prior["versions"]), ("data_files", files))):
            raise ValueError("The compared runs use different official inputs or model settings")
        for name, expected in spec[source_key].items():
            if digest(Path(name)) != expected:
                raise ValueError(f"The archived implementation changed: {name}")
            sources[name] = expected

    train, test = read_core(data, labelled=True), read_core(data, labelled=False)
    gap = int(test[TIME].min() - train[TIME].max())
    positives = int(train[TARGET].sum())
    if (gap != GAP or train[ID].is_in(test[ID].implode()).any()
            or (train.height, test.height, positives)
            != (reference["train_rows"], reference["test_rows"], reference["train_positives"])):
        raise ValueError("The official train and test boundary differs from E014")
    template = pl.read_csv(data / "sample_submission.csv", schema_overrides=CSV_SCHEMA)
    base = aligned_transactions(data, train)
    base = pl.concat([base, batch_submission.read_test_features(data, test, base.columns)],
                     how="vertical", rechunk=False)
    fields = [*base.columns, *FEATURES]
    if fields != reference["features"]:
        raise ValueError("The 396 inherited E014 fields changed")
    stream = pl.concat([part.select(ID, TIME, "card1", "addr1") for part in (train, test)])
    stream = stream.hstack(base.select("D1", "TransactionAmt", "C13", "C14", "V314", "V307", "ProductCD"))
    stream = stream.with_columns((pl.col(TIME) / DAY - pl.col("D1").cast(pl.Float64))
                                 .floor().cast(pl.Int32).alias(UID_KEYS[-1]))
    is_test = np.arange(base.height) >= train.height
    fit, query, categories, unknown = encode(base, is_test)
    del base
    if unknown != reference["test_unseen_categories"]:
        raise ValueError("Official test category encoding changed")
    common = entity_statistics(stream, UID_KEYS)
    amount = group_features.amount_reference(stream)
    consistency = group_features.consistency(stream)
    if any(not block[ID].equals(stream[ID]) for block in (common, amount, consistency)):
        raise ValueError("Batch features do not match the official transaction order")
    inherited = common.select(feature_labels("batch")).to_numpy()
    extras = amount.hstack(consistency.drop(ID)).select(added_fields)
    added = extras.to_numpy()

    query = np.column_stack((query, inherited[is_test]))
    e014 = lgb.Booster(model_file=str(control_model))
    replay = batch_submission.make_submission(template, test[ID], e014.predict(query, num_threads=8))
    original = pl.read_csv(control_csv, schema_overrides=CSV_SCHEMA)
    if not replay.equals(original):
        raise ValueError("The archived E014 model did not reproduce its submitted scores")
    print("Reproduced every submitted E014 score", flush=True)

    manifest = {
        "driver_sha256": digest(Path(__file__)), "related_source_sha256": sources,
        "control_score_receipt_sha256": digest(CONTROL_SCORE), "control_manifest_sha256": digest(control_manifest),
        "control_submission_ref": control_arm["ref"], "control_csv_sha256": digest(control_csv),
        "local_study_sha256": digest(LOCAL_STUDY), "data_files": files, "model": prior["model"],
        "versions": prior["versions"], "train_rows": train.height, "train_positives": positives,
        "test_rows": test.height, "train_to_test_gap_seconds": gap,
        "features": [*fields, *added_fields], "added_fields": added_fields,
        "test_non_null_counts": {s.name: test.height - s.null_count() for s in extras.slice(train.height)},
        "test_unseen_categories": unknown,
    }
    path = out / "manifest.json"
    save_json(path, manifest)
    manifest_sha = digest(path)
    arm = batch_submission.make_arm(
        out, "e022", np.column_stack((fit, inherited[~is_test], added[~is_test])),
        np.column_stack((query, added[is_test])), train[TARGET].to_numpy(), manifest["features"],
        categories, prior["model"], manifest_sha, template, test[ID],
    )
    if arm["csv_sha256"] == manifest["control_csv_sha256"]:
        raise ValueError("E022 and E014 yielded identical submission files")
    save_json(out / "report.json", {"status": "READY_FOR_KAGGLE", "manifest_sha256": manifest_sha,
                                     "run_directory": out.as_posix(), "e022": arm})
    print(f"Saved {out / 'report.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.resume:
        out = args.resume
        if not out.is_dir() or not out.name.startswith("kaggle-e022-"):
            parser.error("--resume expects an existing kaggle-e022 directory")
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        out = Path("artifacts/experiments") / f"kaggle-e022-{stamp}"
        out.mkdir(parents=True, exist_ok=False)
    print(f"Kaggle E022 run: {out}", flush=True)
    build(args.data, out)


if __name__ == "__main__":
    main()
