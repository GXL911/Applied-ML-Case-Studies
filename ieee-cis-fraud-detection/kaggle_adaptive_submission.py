"""Build the full-data E036, E039 and E040 candidates against scored E031."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from baseline import CATEGORIES, ID, TARGET, TIME, aligned_transactions, digest, encode, read_core
from card1_frequency_experiment import FREQUENCY, HISTORICAL, RAW, frequency_features
from e031_adaptive_experiment import recipe
from kaggle_batch_submission import make_arm, make_submission, read_test_features
from parallel_experiments import UID_KEYS
from proxy_behavior_experiment import FEATURES, entity_statistics, feature_labels
from rolling_validation import DAY, GAP, frozen_setup, read_json, save_json

SCORED = Path("reports/kaggle_e029_e031_scores.json")
STUDY = Path("reports/e031_adaptive_results.json")
HEAD_REVIEW = Path("reports/e040_head_review.json")
PLANS = {"e039": recipe(cat_smooth=40), "e036": recipe(drop=("card2",)),
         "e040": recipe(drop=("card2",), cat_smooth=40)}
CSV_SCHEMA = {ID: pl.Int64, TARGET: pl.Float64}


def build(data: Path, out: Path) -> None:
    previous, files = frozen_setup(data)
    scored, study, head = read_json(SCORED), read_json(STUDY), read_json(HEAD_REVIEW)
    e031 = scored["submissions"]["e031"]
    control = Path(e031["run_directory"])
    old_manifest, old_csv, old_model = (control / f for f in ("manifest.json", "e031.csv", "e031.txt"))
    reference = read_json(old_manifest)
    local_run, head_run = Path(study["run_directory"]), Path(head["directory"])
    local_manifest = read_json(local_run / "manifest.json")
    head_manifest = read_json(head_run / "manifest.json")
    if (
        digest(old_manifest) != e031["manifest_sha256"] or digest(old_csv) != e031["csv_sha256"]
        or digest(old_model) != e031["model_sha256"] or digest(control / "report.json") != e031["build_report_sha256"]
        or digest(local_run / "manifest.json") != study["manifest_sha256"]
        or digest(local_run / "report.json") != digest(STUDY)
        or digest(head_run / "manifest.json") != head["manifest_sha256"]
        or digest(head_run / "report.json") != digest(HEAD_REVIEW)
        or head_manifest["parent_report_sha256"] != digest(STUDY)
        or study["status"] != "E031_ADAPTIVE_COMPLETE" or head["status"] != "E040_HEAD_REVIEW_COMPLETE"
        or {**local_manifest["first_plans"], **study["followup_plans"]}.get("e040") != PLANS["e040"]
        or any(local_manifest["first_plans"][a] != PLANS[a] for a in ("e036", "e039"))
        or head_manifest["w3_smoothing"] != PLANS["e039"]
    ):
        raise ValueError("An archived E031 comparison or chosen recipe changed")
    sources = {"kaggle_e031_submission.py": digest(Path("kaggle_e031_submission.py")),
               "e031_adaptive_experiment.py": digest(Path("e031_adaptive_experiment.py"))}
    if (reference["driver_sha256"] != sources["kaggle_e031_submission.py"]
            or local_manifest["driver_sha256"] != sources["e031_adaptive_experiment.py"]):
        raise ValueError("A frozen feature or comparison driver changed")
    for spec, key in ((reference, "related_source_sha256"), (local_manifest, "source_sha256")):
        if any(spec[k] != previous[k] for k in ("data_files", "model", "versions")):
            raise ValueError("E031 and the three candidates must share data, software and base parameters")
        for p, expected in spec[key].items():
            if digest(Path(p)) != expected:
                raise ValueError(f"An archived dependency changed: {p}")
            sources[p] = expected

    train, test = read_core(data, labelled=True), read_core(data, labelled=False)
    gap = int(test[TIME].min() - train[TIME].max())
    y = train[TARGET].to_numpy()
    if (gap != GAP or train[ID].is_in(test[ID].implode()).any() or (train.height, test.height, int(y.sum()))
            != (reference["train_rows"], reference["test_rows"], reference["train_positives"])):
        raise ValueError("Official training and test roles changed")
    template = pl.read_csv(data / "sample_submission.csv", schema_overrides=CSV_SCHEMA)
    base = aligned_transactions(data, train)
    base = pl.concat([base, read_test_features(data, test, base.columns)], rechunk=False)
    inherited = [*base.columns, *FEATURES]
    names = [f for f in inherited if f != RAW] + [FREQUENCY]
    if names != reference["features"] or reference["frequency_scope"] != HISTORICAL:
        raise ValueError("Unexpected archived E031 input definition")
    stream = pl.concat([s.select(ID, TIME, RAW, "addr1") for s in (train, test)])
    stream = stream.hstack(base.select("D1", "TransactionAmt", "C13"))
    stream = stream.with_columns((pl.col(TIME) / DAY - pl.col("D1").cast(pl.Float64))
                                 .floor().cast(pl.Int32).alias(UID_KEYS[-1]))
    is_test = np.arange(base.height) >= train.height
    X, Q, _, _ = encode(base, is_test)
    del base
    coarse = entity_statistics(stream, UID_KEYS)
    freq = frequency_features(stream, is_test)
    if not coarse[ID].equals(stream[ID]) or not freq[ID].equals(stream[ID]):
        raise ValueError("Official batch construction changed row order")
    block = coarse.select(feature_labels("batch")).to_numpy()
    counts = freq[HISTORICAL].to_numpy()
    keep = [i for i, f in enumerate(inherited) if f != RAW]
    X = np.column_stack((np.column_stack((X, block[~is_test]))[:, keep], counts[~is_test]))
    Q = np.column_stack((np.column_stack((Q, block[is_test]))[:, keep], counts[is_test]))
    seen = int((counts[is_test] > 0).sum())
    if seen != reference["test_rows_with_training_card1"]:
        raise ValueError("The training frequency coverage changed")
    verifier = lgb.Booster(model_file=str(old_model))
    if verifier.feature_name() != names:
        raise ValueError("Unexpected scored E031 model schema")
    baseline = make_submission(template, test[ID], verifier.predict(Q, num_threads=previous["model"]["n_jobs"]))
    if not baseline.equals(pl.read_csv(old_csv, schema_overrides=CSV_SCHEMA)):
        raise ValueError("The rebuilt matrix did not replay the full scored E031 CSV")
    print(f"Exactly replayed all {test.height:,} scored E031 predictions", flush=True)

    manifest = {"driver_sha256": digest(Path(__file__)), "related_source_sha256": sources,
                "data_files": files, "versions": previous["versions"], "model": previous["model"],
                "control_scores_sha256": digest(SCORED), "control_submission_ref": e031["ref"],
                "control_csv_sha256": e031["csv_sha256"], "control_model_sha256": e031["model_sha256"],
                "local_study_sha256": digest(STUDY), "local_head_review_sha256": digest(HEAD_REVIEW),
                "train_rows": train.height, "train_positives": int(y.sum()), "test_rows": test.height,
                "test_rows_with_training_card1": seen, "gap_seconds": gap, "arms": PLANS,
                "columns": {a: [f for f in names if f not in p["drop"]] for a, p in PLANS.items()}}
    path = out / "manifest.json"
    save_json(path, manifest)
    stamp = digest(path)
    receipts = {}
    for a, plan in PLANS.items():
        columns = manifest["columns"][a]
        idx = [names.index(f) for f in columns]
        fit, query = (X[:, idx], Q[:, idx]) if plan["drop"] else (X, Q)
        cats = [i for i, f in enumerate(columns) if f in CATEGORIES]
        model = previous["model"] if plan["cat_smooth"] is None else {**previous["model"], "cat_smooth": plan["cat_smooth"]}
        receipts[a] = make_arm(out, a, fit, query, y, columns, cats, model, stamp, template, test[ID])
        del fit, query
    if len({e031["csv_sha256"], *(r["csv_sha256"] for r in receipts.values())}) != 4:
        raise ValueError("The compared candidates must produce distinct submissions")
    save_json(out / "report.json", {"status": "READY_FOR_KAGGLE", "manifest_sha256": stamp,
                                     "run_directory": out.as_posix(), "arms": receipts})
    print(f"Saved {out / 'report.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.resume:
        out = args.resume
        if not out.is_dir() or not out.name.startswith("kaggle-adaptive-"):
            parser.error("--resume expects an existing kaggle-adaptive directory")
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        out = Path("artifacts/experiments") / f"kaggle-adaptive-{stamp}"
        out.mkdir(parents=True, exist_ok=False)
    print(f"Kaggle adaptive run: {out}", flush=True)
    build(args.data, out)


if __name__ == "__main__":
    main()
