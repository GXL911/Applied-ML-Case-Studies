"""Add cross-fitted bureau loan summaries to the frozen E030 pipeline."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import partial
from itertools import combinations
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from hcdr.adversarial_validation import fold_encode
from hcdr.data_audit import sha256_file
from hcdr.relational_audit import scan
from hcdr.relational_features import bureau_eligible, finite, selected
from hcdr.run_artifacts import publish_once
from hcdr.run_bottlenecks import ACTIVE_FIELDS, BB_FLAG
from hcdr.run_domain_sensitivity import EXT, FULL, FULL_MANIFEST_SHA, PRODUCT, assign_cells
from hcdr.run_domain_sensitivity import evaluate as stress_evaluate
from hcdr.run_installment_recency import (
    AUDIT,
    DATA,
    FREEZE,
    MANIFEST,
    RUNS,
    checkpoint_path,
    publish_parquet,
    read_checkpoint,
    read_metadata,
)
from hcdr.run_p3a import verify_reference
from hcdr.run_p4 import E015Design, fit_predict, reference
from hcdr.run_p4_1 import delong_auc_difference, holm_adjust
from hcdr.run_p6 import ID, TARGET, read_json
from hcdr.run_p6_approval import ARM as CONTROL
from hcdr.run_p6_approval import DEVELOPMENT, DEVELOPMENT_SHA, NEW_FIELDS
from hcdr.run_previous_approval import PRODUCT as PREVIOUS_PRODUCT

NUMERIC = (
    "DAYS_CREDIT",
    "AMT_CREDIT_SUM",
    "AMT_CREDIT_SUM_DEBT",
    "AMT_CREDIT_SUM_OVERDUE",
    "CREDIT_DAY_OVERDUE",
)
STATUS = "CREDIT_ACTIVE"
LOAN = "SK_ID_BUREAU"
SCORES = ("BUR_LOAN_RISK_MEAN", "BUR_LOAN_RISK_MAX")
ARMS = ("E035_bureau_row_mean", "E036_bureau_row_mean_max")
ROW_CONFIG = {
    "objective": "binary",
    "n_estimators": 150,
    "num_leaves": 15,
    "min_child_samples": 100,
    "learning_rate": 0.05,
    "random_state": 2026,
    "n_jobs": 4,
    "verbosity": -1,
    "deterministic": True,
    "force_col_wise": True,
}
PROTOCOL = Path("docs/BUREAU_ROW_EXPERIMENT.md")


def loan_rows(root: Path, ids: pl.DataFrame) -> pl.DataFrame:
    frame = (
        bureau_eligible(selected(scan(root, "bureau.csv"), ids))
        .select(ID, LOAN, STATUS, *(finite(c).cast(pl.Float32).alias(c) for c in NUMERIC))
        .sort(ID, LOAN)
        .collect(engine="streaming")
    )
    if frame[LOAN].null_count() or frame[LOAN].n_unique() != frame.height:
        raise ValueError("Eligible bureau loan IDs must be unique")
    return frame


def row_indices(owner: np.ndarray, app_folds: np.ndarray, excluded: tuple) -> tuple:
    held_out = np.isin(app_folds[owner], excluded)
    return np.flatnonzero(~held_out), np.flatnonzero(held_out)


def equal_owner_weights(owner: np.ndarray, size: int) -> np.ndarray:
    weights = 1.0 / np.bincount(owner, minlength=size)[owner]
    return weights / weights.mean()


def aggregate_scores(owner: np.ndarray, scores: np.ndarray, size: int) -> tuple:
    count = np.bincount(owner, minlength=size)
    totals = np.bincount(owner, weights=scores, minlength=size)
    mean = np.divide(totals, count, out=np.full(size, np.nan), where=count > 0)
    highest = np.full(size, -np.inf)
    np.maximum.at(highest, owner, scores)
    highest[count == 0] = np.nan
    return mean.astype(np.float32), highest.astype(np.float32)


def partition_path(directory: Path, folds: tuple) -> Path:
    token = "-".join(str(fold + 1) for fold in folds)
    return directory / f"bureau-exclude-{token}.parquet"


def score_partition(
    excluded: tuple,
    *,
    directory: Path,
    digest: str,
    y: np.ndarray,
    ids: pl.Series,
    folds: np.ndarray,
) -> None:
    path = partition_path(directory, excluded)
    if path.exists():
        return
    start = time.perf_counter()
    frame = pl.read_parquet(directory / "bureau_rows.parquet")
    owner = np.searchsorted(ids.to_numpy(), frame[ID].to_numpy())
    if not np.array_equal(ids.to_numpy()[owner], frame[ID].to_numpy()):
        raise ValueError("Bureau rows do not map to the frozen applicants")
    tr, va = row_indices(owner, folds, excluded)
    cat_train, cat_valid = fold_encode(frame[STATUS].to_list(), tr, va)
    cat_train[cat_train < 0], cat_valid[cat_valid < 0] = np.nan, np.nan
    x = frame.select(NUMERIC).to_numpy()
    fit = lgb.LGBMClassifier(**ROW_CONFIG)
    fit.fit(
        np.column_stack((x[tr], cat_train)),
        y[owner[tr]],
        categorical_feature=[len(NUMERIC)],
        sample_weight=equal_owner_weights(owner[tr], len(ids)),
    )
    scores = fit.predict_proba(np.column_stack((x[va], cat_valid)))[:, 1]
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Invalid loan probabilities")
    mean, maximum = aggregate_scores(owner[va], scores, len(ids))
    mask = np.isin(folds, excluded)
    result = pl.DataFrame({ID: ids.filter(mask), SCORES[0]: mean[mask], SCORES[1]: maximum[mask]})
    publish_parquet(
        path,
        result,
        {
            "features_sha256": digest,
            "excluded_folds": list(excluded),
            "train_loans": len(tr),
            "query_loans": len(va),
            "seconds": time.perf_counter() - start,
        },
    )
    print(f"Saved bureau scores for excluded folds {tuple(k + 1 for k in excluded)}", flush=True)


def read_partition(directory: Path, excluded: tuple, digest: str, ids: pl.Series) -> tuple:
    path = partition_path(directory, excluded)
    meta = read_metadata(path)
    frame = pl.read_parquet(path)
    if (
        meta["features_sha256"] != digest
        or meta["excluded_folds"] != list(excluded)
        or frame.columns != [ID, *SCORES]
        or not frame[ID].equals(ids)
    ):
        raise ValueError("Nested bureau partition no longer matches the fold manifest")
    return frame, sha256_file(path), meta


def fold_scores(
    directory: Path, digest: str, ids: pl.Series, folds: np.ndarray, outer: int
) -> tuple:
    scores = np.full((len(ids), len(SCORES)), np.nan, dtype=np.float32)
    hashes = []
    for k in np.unique(folds):
        current = int(k)
        excluded = tuple(sorted({current, outer}))
        partition, fingerprint, _ = read_partition(
            directory, excluded, digest, ids.filter(np.isin(folds, excluded))
        )
        dest = folds == current
        # Rows are ordered as in the frozen applicant spine in every partition.
        mask = folds[np.isin(folds, excluded)] == current
        scores[dest] = partition.select(SCORES).to_numpy()[mask]
        hashes.append(fingerprint)
    return scores, hashes


def fit_fold(k: int, *, directory: Path, manifest: dict, digest: str, y: np.ndarray) -> None:
    pending = [
        (i, name)
        for i, name in enumerate(ARMS, 1)
        if not checkpoint_path(directory, name, k).exists()
    ]
    if not pending:
        return
    fields = manifest["base_fields"]
    end, cat_end = manifest["numeric_end"], manifest["categorical_end"]
    paths = manifest["paths"]
    frame = pl.read_parquet(paths["base"], columns=[ID, "fold", *fields])
    active = pl.read_parquet(paths["active"])
    approval = pl.read_parquet(paths["approval"], columns=[ID, *NEW_FIELDS])
    if any(not f[ID].equals(frame[ID]) for f in (active, approval)):
        raise ValueError("E030 feature order changed")
    folds = frame["fold"].to_numpy()
    mask = folds == k
    tr, va = np.flatnonzero(~mask), np.flatnonzero(mask)
    ids = frame[ID].gather(va)
    scores, fingerprints = fold_scores(directory, digest, frame[ID], folds, k)
    design = E015Design(
        base=frame.select(fields[:end]).to_numpy(),
        raw_categories=[frame[c].to_list() for c in fields[end:cat_end]],
        text_categories=[],
        additional=frame.select(fields[cat_end:]).to_numpy(),
        fields=fields,
        profiles=[],
        eligible_history={},
        build_seconds=0.0,
    )
    xt, xv = design.encode(tr, va)
    cols = [*design.category_indices, len(fields) + len(ACTIVE_FIELDS) + 1]
    p_tr, p_va = fold_encode(approval[PREVIOUS_PRODUCT].to_list(), tr, va)
    p_tr[p_tr < 0], p_va[p_va < 0] = np.nan, np.nan
    extra = (
        active.select(ACTIVE_FIELDS)
        .hstack(approval.select(NEW_FIELDS[0], NEW_FIELDS[2]))
        .to_numpy()
    )
    xt = np.column_stack((xt, extra[tr, :3], p_tr, extra[tr, 3]))
    xv = np.column_stack((xv, extra[va, :3], p_va, extra[va, 3]))
    del frame, active, approval, design
    for width, arm in pending:
        start = time.perf_counter()
        print(f"Fold {k + 1}/5 fitting {arm}", flush=True)
        pred, info = fit_predict(
            "lightgbm",
            manifest["model_config"],
            np.column_stack((xt, scores[tr, :width])),
            np.column_stack((xv, scores[va, :width])),
            y[tr],
            cols,
            [],
            [],
        )
        auc = float(roc_auc_score(y[va], pred))
        publish_parquet(
            checkpoint_path(directory, arm, k),
            pl.DataFrame({ID: ids, "prediction": pred}),
            {
                "experiment": arm,
                "fold": k,
                "features_sha256": digest,
                "partition_sha256": fingerprints,
                "auc": auc,
                **info,
                "seconds": time.perf_counter() - start,
            },
        )
        print(f"Fold {k + 1}/5 saved {arm}, AUC {auc:.6f}", flush=True)


def result_metrics(y: np.ndarray, scores: dict, counts: np.ndarray) -> dict:
    groups = {
        "all": np.ones(len(y), dtype=bool),
        "covered": counts > 0,
        "one_loan": counts == 1,
        "multiple_loans": counts > 1,
    }
    comparisons = ((CONTROL, ARMS[0]), (ARMS[0], ARMS[1]), (CONTROL, ARMS[1]))
    output = {}
    for name, use in groups.items():
        result = {
            f"{b}_minus_{a}": delong_auc_difference(y[use], scores[a][use], scores[b][use])
            for a, b in comparisons
        }
        if name == "all":
            p = holm_adjust({key: row["p_value_two_sided"] for key, row in result.items()})
            for key, value in p.items():
                result[key]["holm_p"] = value
        output[name] = {"rows": int(use.sum()), "positives": int(y[use].sum()), "paired": result}
    return output


def run(directory: Path, workers: int) -> dict:
    start = time.perf_counter()
    p2 = verify_reference(DATA, MANIFEST, AUDIT / "p2_baseline_summary.json", FREEZE)
    previous = reference(DEVELOPMENT, DEVELOPMENT_SHA)
    old = previous["inputs"]
    paths = {
        "base": old["base_path"],
        "active": old["active_path"],
        "approval": str(Path(previous["oof_path"]).with_name("latest_approval.parquet")),
    }
    if (
        old["freeze"] != p2["freeze"]
        or old["arms"][CONTROL] != NEW_FIELDS
        or sha256_file(Path(lgb.basic._LIB._name)) != old["lightgbm_library_sha256"]
        or any(sha256_file(Path(path)) != old[f"{key}_sha256"] for key, path in paths.items())
    ):
        raise ValueError("Frozen E030 inputs differ")
    base = read_metadata(Path(paths["base"]))
    assignments = pl.read_parquet(FREEZE / "fold_assignments.parquet").sort(ID)
    ids = assignments[ID]
    data = pl.read_parquet(paths["base"], columns=[ID, "fold", "BUR_ROWS", BB_FLAG, EXT])
    apps = scan(DATA, "application_train.csv").select(ID, TARGET, PRODUCT).collect()
    data = data.join(apps, on=ID, how="left", maintain_order="left")
    baseline = pl.read_parquet(previous["oof_path"], columns=[ID, "fold", CONTROL])
    if any(not f.select(ID, "fold").equals(assignments) for f in (data, baseline)):
        raise ValueError("E030 OOF or data do not align to frozen applicant folds")
    y, folds = data[TARGET].to_numpy(), data["fold"].to_numpy()
    if (
        abs(
            roc_auc_score(y, baseline[CONTROL])
            - previous["results"]["all"]["metrics"][CONTROL]["roc_auc"]
        )
        > 1e-12
    ):
        raise ValueError("E030 AUC failed replay")
    rows = directory / "bureau_rows.parquet"
    if not rows.exists():
        publish_parquet(rows, loan_rows(DATA, assignments.select(ID)))
    owner = pl.read_parquet(rows, columns=[ID])[ID].to_numpy()
    index = np.searchsorted(ids.to_numpy(), owner)
    counts = np.bincount(index, minlength=len(ids))
    if not np.array_equal(ids.to_numpy()[index], owner) or not np.array_equal(
        counts, data["BUR_ROWS"].to_numpy()
    ):
        raise ValueError("Loan rows differ from the existing bureau feature population")
    manifest = {
        "freeze": p2["freeze"],
        "paths": paths,
        "bureau_rows_sha256": sha256_file(rows),
        "base_fields": base["base_fields"],
        "numeric_end": base["numeric_end"],
        "categorical_end": base["categorical_end"],
        "model_config": old["model_config"],
        "row_config": ROW_CONFIG,
        "row_fields": [*NUMERIC, STATUS],
        "e030_report_sha256": DEVELOPMENT_SHA,
        "protocol_sha256": sha256_file(PROTOCOL),
        "implementation_sha256": sha256_file(Path(__file__)),
    }
    m = directory / "inputs.json"
    publish_once(m, json.dumps(manifest, indent=2, allow_nan=False))
    if read_json(m) != manifest:
        raise ValueError("Frozen bureau experiment inputs differ")
    digest = sha256_file(m)
    all_folds = tuple(int(i) for i in np.unique(folds))
    partitions = [(i,) for i in all_folds] + list(combinations(all_folds, 2))
    feature_fit = partial(
        score_partition, directory=directory, digest=digest, y=y, ids=ids, folds=folds
    )
    main_fit = partial(fit_fold, directory=directory, manifest=manifest, digest=digest, y=y)
    if workers == 1:
        for split in partitions:
            feature_fit(split)
        for k in all_folds:
            main_fit(k)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(feature_fit, partitions))
            list(pool.map(main_fit, all_folds))

    oof = {CONTROL: baseline[CONTROL].to_numpy(), **{arm: np.empty(len(y)) for arm in ARMS}}
    internal = np.full((len(y), len(SCORES)), np.nan, dtype=np.float32)
    fits = []
    for k in all_folds:
        mask = folds == k
        feat, hashes = fold_scores(directory, digest, ids, folds, k)
        internal[mask] = feat[mask]
        for arm in ARMS:
            path = checkpoint_path(directory, arm, k)
            oof[arm][mask], meta = read_checkpoint(path, ids.filter(mask), arm, k, digest)
            if meta["partition_sha256"] != hashes:
                raise ValueError("Application checkpoint uses different row predictions")
            fits.append({**meta, "checkpoint_sha256": sha256_file(path)})
    if not np.array_equal(np.isfinite(internal), np.repeat((counts > 0)[:, None], 2, axis=1)):
        raise ValueError("Loan score coverage differs from the population audit")
    predictions = assignments.with_columns(
        *(pl.Series(name, pred) for name, pred in oof.items()),
        *(pl.Series(name, internal[:, j]) for j, name in enumerate(SCORES)),
    )
    path = directory / "oof.parquet"
    if not publish_parquet(path, predictions) and not pl.read_parquet(path).equals(predictions):
        raise ValueError("Saved OOF differs from fold predictions")

    if sha256_file(FULL / "prepared.json") != FULL_MANIFEST_SHA:
        raise ValueError("E030 test manifest changed")
    metadata = read_json(FULL / "prepared.json")
    for name, hash_value in metadata["inference_artifact_sha256"].items():
        if sha256_file(FULL / name) != hash_value:
            raise ValueError("Test inputs changed")
    test = scan(DATA, "application_test.csv").select(ID, PRODUCT).sort(ID).collect()
    if not test[ID].equals(pl.read_parquet(FULL / "ids.parquet")["test_id"]):
        raise ValueError("Test composition rows differ")
    matrix = np.load(FULL / "test_inputs.npy", mmap_mode="r")
    dcell = assign_cells(data[BB_FLAG].to_numpy(), data[EXT].to_numpy(), data[PRODUCT].to_numpy())
    tcell = assign_cells(
        matrix[:, metadata["fields"].index(BB_FLAG)],
        matrix[:, metadata["fields"].index(EXT)],
        test[PRODUCT].to_numpy(),
    )
    metrics = stress_evaluate(y, folds, oof, dcell, tcell)
    summary = {
        key: {
            arm: {k: v for k, v in value.items() if k != "pair_breakdown"}
            for arm, value in stage["models"].items()
        }
        for key, stage in metrics.items()
    }
    covered = counts > 0
    return {
        "status": "DEVELOPMENT_COMPARISON_COMPLETE",
        "inputs": manifest,
        "inputs_sha256": digest,
        "oof_path": str(path),
        "oof_sha256": sha256_file(path),
        "eligible_loans": len(owner),
        "partitions": [
            read_partition(directory, e, digest, ids.filter(np.isin(folds, e)))[2]
            for e in partitions
        ],
        "fits": fits,
        "results": result_metrics(y, oof, counts),
        "stress": summary,
        "row_summary_auc_covered": {
            c: float(roc_auc_score(y[covered], internal[covered, j])) for j, c in enumerate(SCORES)
        },
        "seconds": time.perf_counter() - start,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--resume", type=Path, metavar="RUN_DIR")
    args = parser.parse_args()
    prefix = "bureau-row-"
    if args.resume is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        directory = RUNS / f"{prefix}{stamp}"
        directory.mkdir(parents=True, exist_ok=False)
    else:
        directory = args.resume
        if not directory.is_dir() or not directory.name.startswith(prefix):
            parser.error("--resume needs a bureau-row run directory")
        stamp = directory.name.removeprefix(prefix)
    print(f"Bureau-row run: {directory}", flush=True)
    path = AUDIT / f"bureau_row_{stamp}.json"
    if path.exists():
        if sha256_file(directory / "oof.parquet") != read_json(path)["oof_sha256"]:
            raise ValueError("Saved OOF differs from the completed experiment")
    else:
        publish_once(path, json.dumps(run(directory, args.workers), indent=2, allow_nan=False))
    print(path, flush=True)


if __name__ == "__main__":
    main()
