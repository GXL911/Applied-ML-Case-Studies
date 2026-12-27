"""Recheck the historical studies and finish the preregistered development comparisons."""

from __future__ import annotations

import argparse
import json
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
from hcdr.relational_features import finite, historical, selected
from hcdr.run_artifacts import publish_once
from hcdr.run_bottlenecks import ACTIVE_FIELDS, BB_FLAG, RECENCY_ID, RECENCY_SHA
from hcdr.run_bureau_row import ARMS as BUREAU_ARMS
from hcdr.run_bureau_row import fold_scores, read_partition, row_indices
from hcdr.run_domain_sensitivity import EXT, FULL, FULL_MANIFEST_SHA, PRODUCT, assign_cells
from hcdr.run_domain_sensitivity import evaluate as evaluate_stress
from hcdr.run_installment_recency import ARMS as PAYMENT_ARMS
from hcdr.run_installment_recency import (
    AUDIT,
    DATA,
    DATE,
    DUE,
    FREEZE,
    LATEST,
    LOAN,
    MANIFEST,
    RECORD_LIMIT,
    RUNS,
    WINDOW,
    WINDOW_DAYS,
    checkpoint_path,
    latest_records,
    publish_parquet,
    read_checkpoint,
)
from hcdr.run_p3a import verify_reference
from hcdr.run_p4 import E015Design, fit_predict, reference
from hcdr.run_p4_1 import delong_auc_difference, holm_adjust
from hcdr.run_p6 import ID, TARGET, read_json
from hcdr.run_p6_approval import ARM as E030
from hcdr.run_p6_approval import DEVELOPMENT, DEVELOPMENT_SHA, NEW_FIELDS
from hcdr.run_pos_obligations import ARMS as POS_ARMS
from hcdr.run_pos_obligations import FIELDS as POS_FIELDS
from hcdr.run_previous_approval import PRODUCT as PREVIOUS_PRODUCT

E038, E039, _ = POS_ARMS
E041 = "E041_pos_remaining_only"
E042 = "E042_pos_month_coverage"
E043 = "E043_pos_month_single_peak"
E044 = "E044_pos_month_sum_peak"
MONTH = "MONTHS_BALANCE"
REMAINING = "CNT_INSTALMENT_FUTURE"
COVERAGE = ("MONTH_LOANS", "MONTHS_OBSERVED", "SNAPSHOT_ROWS", "OVERLAP_MONTHS")
PEAKS = ("SINGLE_PEAK", "MONTHLY_SUM_PEAK")
ALT_FIELDS = (*COVERAGE[:2], *PEAKS)
MODEL_FIELDS = {
    E041: POS_FIELDS[2:4],
    E042: (*POS_FIELDS[:4], *ALT_FIELDS[:2]),
    E043: (*POS_FIELDS[:4], *ALT_FIELDS[:3]),
    E044: (*POS_FIELDS[:4], *ALT_FIELDS),
}
PRIMARY = ((E030, E041), (E043, E044))
POS_PAIRS = ((E030, E041), (E038, E039), (E041, E039))
MONTH_PAIRS = ((E039, E042), (E042, E043), (E043, E044), (E039, E044))
POS_REPORT = AUDIT / "pos_obligations_20261128T193511692950Z.json"
POS_SHA = "4889488b40ed381bfaf5e56d22e3f7f8aa4e3f5d1d0886932f49d600a7a072ad"
BUREAU_REPORT = AUDIT / "bureau_row_20261128T192442579792Z.json"
BUREAU_SHA = "57914280f9d03735ea5ccfbd9d14bceea4605e7036813869430a0abfc651a41a"
PROTOCOL = Path("docs/P7_CLOSEOUT_CHECKS.md")


def snapshot_summary(root: Path, spine: pl.DataFrame, *, pos: bool) -> pl.DataFrame:
    filename, field, width = (
        ("POS_CASH_balance.csv", REMAINING, 3)
        if pos
        else ("credit_card_balance.csv", "AMT_BALANCE", 12)
    )
    columns = [ID, LOAN, MONTH, field]
    if pos:
        columns.extend(("NAME_CONTRACT_STATUS", "SK_DPD"))
    frame = (
        selected(scan(root, filename).select(columns), spine)
        .filter(pl.col(LOAN).is_not_null() & historical(MONTH) & (pl.col(MONTH) >= -width))
        .filter(pl.len().over(ID, LOAN, MONTH) == 1)
    )
    if pos:
        frame = frame.filter(
            (pl.col("NAME_CONTRACT_STATUS") == "Active")
            & (finite(field) > 0)
            & (finite("SK_DPD") >= 0)
        )
    else:
        frame = frame.filter(finite(field) >= 0)
    totals = (
        frame.with_columns(
            finite(field).alias(field),
            pl.col(LOAN).n_unique().over(ID).alias(COVERAGE[0]),
        )
        .group_by(ID, MONTH)
        .agg(
            pl.col(COVERAGE[0]).first(),
            pl.len().alias(COVERAGE[2]),
            pl.col(field).max().alias(PEAKS[0]),
            pl.col(field).sum().alias(PEAKS[1]),
        )
        .group_by(ID)
        .agg(
            pl.col(COVERAGE[0]).first(),
            pl.len().alias(COVERAGE[1]),
            pl.col(COVERAGE[2]).sum(),
            (pl.col(COVERAGE[2]) > 1).sum().alias(COVERAGE[3]),
            *(pl.col(field_name).max() for field_name in PEAKS),
        )
        .collect(engine="streaming")
    )
    return spine.join(totals, on=ID, how="left", maintain_order="left").with_columns(
        pl.col(COVERAGE).fill_null(0)
    )


def snapshot_profile(frame: pl.DataFrame) -> dict:
    return frame.select(
        pl.len().alias("applications"),
        (pl.col(COVERAGE[0]) > 0).sum().alias("covered"),
        (pl.col(COVERAGE[0]) > 1).sum().alias("multiple_loans"),
        (pl.col(COVERAGE[3]) > 0).sum().alias("same_month_overlap"),
        (pl.col(PEAKS[1]) > pl.col(PEAKS[0])).sum().alias("higher_month_peak"),
        pl.col(COVERAGE[2]).sum().alias("eligible_snapshots"),
    ).row(0, named=True)


def payment_audit(assignments: pl.DataFrame, y: np.ndarray, base_path: Path) -> dict:
    archive = reference(AUDIT / f"installment_recency_{RECENCY_ID}.json", RECENCY_SHA)
    if sha256_file(base_path) != archive["features_sha256"]:
        raise ValueError("Archived payment features differ")
    raw = selected(scan(DATA, "installments_payments.csv"), assignments).select(
        ID, LOAN, DATE, DUE
    ).filter(historical(DATE) & historical(DUE)).with_columns(
        (finite(DATE) - finite(DUE)).alias("SIGNAL")
    )
    paid, due = pl.col(DATE) >= -WINDOW_DAYS, pl.col(DUE) >= -WINDOW_DAYS
    counts = raw.group_by(ID).agg(
        pl.len().alias("eligible"),
        paid.sum().alias("actual"),
        due.sum().alias("scheduled"),
        (paid & due).sum().alias("both"),
    ).collect(engine="streaming")
    newest = latest_records(raw, RECORD_LIMIT).group_by(ID).len(name="latest").collect(
        engine="streaming"
    )
    by_app = assignments.select(ID).join(
        counts, on=ID, how="left", maintain_order="left"
    ).join(newest, on=ID, how="left", maintain_order="left").fill_null(0)
    old = pl.read_parquet(base_path, columns=[ID, f"{WINDOW}_ROWS", f"{LATEST}_ROWS"])
    if not old[ID].equals(by_app[ID]) or any(
        not np.array_equal(by_app[name].to_numpy(), old[column].to_numpy())
        for name, column in (("actual", f"{WINDOW}_ROWS"), ("latest", f"{LATEST}_ROWS"))
    ):
        raise ValueError("Payment selection counts differ from the archived feature matrix")
    oof = pl.read_parquet(archive["oof_path"])
    if not oof.select(ID, "fold").equals(assignments):
        raise ValueError("Archived payment scores differ from the development folds")
    return {
        "record_counts": {
            **{name: int(by_app[name].sum()) for name in by_app.columns[1:]},
            "actual_only": int(by_app["actual"].sum() - by_app["both"].sum()),
            "scheduled_only": int(by_app["scheduled"].sum() - by_app["both"].sum()),
        },
        "application_counts": {
            **{name: int((by_app[name] > 0).sum()) for name in by_app.columns[1:]},
            "covered_by_both_clocks": int(
                ((by_app["actual"] > 0) & (by_app["scheduled"] > 0)).sum()
            ),
        },
        "development_auc": {name: float(roc_auc_score(y, oof[name])) for name in PAYMENT_ARMS},
        "matched_archived_actual_and_latest_counts": True,
        "archived_report_sha256": RECENCY_SHA,
    }


def bureau_audit(assignments: pl.DataFrame) -> dict:
    archive = reference(BUREAU_REPORT, BUREAU_SHA)
    directory = Path(archive["oof_path"]).parent
    loans = directory / "bureau_rows.parquet"
    digest = archive["inputs_sha256"]
    if sha256_file(loans) != archive["inputs"]["bureau_rows_sha256"] or (
        sha256_file(directory / "inputs.json") != digest
    ):
        raise ValueError("Bureau source rows or historical manifest changed")
    ids, folds = assignments[ID], assignments["fold"].to_numpy()
    loan_ids = pl.read_parquet(loans, columns=[ID])[ID].to_numpy()
    owner = np.searchsorted(ids.to_numpy(), loan_ids)
    if (owner >= len(ids)).any() or not np.array_equal(ids.to_numpy()[owner], loan_ids):
        raise ValueError("Historical bureau loans have invalid applicant owners")
    partitions = []
    all_folds = tuple(int(k) for k in np.unique(folds))
    for excluded in [(k,) for k in all_folds] + list(combinations(all_folds, 2)):
        _, _, meta = read_partition(
            directory, excluded, digest, ids.filter(np.isin(folds, excluded))
        )
        train, query = row_indices(owner, folds, excluded)
        if (
            np.intersect1d(owner[train], owner[query]).size
            or np.isin(folds[owner[train]], excluded).any()
            or not np.isin(folds[owner[query]], excluded).all()
            or (len(train), len(query)) != (meta["train_loans"], meta["query_loans"])
        ):
            raise ValueError("Historical bureau partition violates applicant isolation")
        partitions.append({
            "excluded_folds": list(excluded),
            "training_loans": len(train),
            "query_loans": len(query),
            "shared_applicants": 0,
        })
    fitted = 0
    expected = {(row["experiment"], row["fold"]): row for row in archive["fits"]}
    for k in all_folds:
        _, hashes = fold_scores(directory, digest, ids, folds, k)
        for arm in BUREAU_ARMS:
            path = checkpoint_path(directory, arm, k)
            _, meta = read_checkpoint(
                path, ids.filter(folds == k), arm, k, digest
            )
            if meta["partition_sha256"] != hashes or (
                sha256_file(path) != expected[arm, k]["checkpoint_sha256"]
            ):
                raise ValueError("Historical bureau fit used different nested inputs")
            fitted += 1
    return {
        "archived_report_sha256": BUREAU_SHA,
        "eligible_loans": len(owner),
        "partitions": partitions,
        "application_fits_verified": fitted,
    }


def fit_fold(k: int, *, directory: Path, manifest: dict, digest: str, y: np.ndarray) -> None:
    pending = [
        (arm, fields) for arm, fields in MODEL_FIELDS.items()
        if not checkpoint_path(directory, arm, k).exists()
    ]
    if not pending:
        return
    fields, paths = manifest["base_fields"], manifest["paths"]
    end, cat_end = manifest["numeric_end"], manifest["categorical_end"]
    frame = pl.read_parquet(paths["base"], columns=[ID, "fold", *fields])
    active = pl.read_parquet(paths["active"])
    approval = pl.read_parquet(paths["approval"], columns=[ID, *NEW_FIELDS])
    snapshot = pl.read_parquet(directory / "features.parquet")
    if any(not table[ID].equals(frame[ID]) for table in (active, approval, snapshot)):
        raise ValueError("Closeout feature order differs from E030")
    mask = frame["fold"].to_numpy() == k
    tr, va = np.flatnonzero(~mask), np.flatnonzero(mask)
    ids = frame[ID].gather(va)
    # Keep the E030 column order and fold encoders used by the historical POS study.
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
    categorical = [*design.category_indices, len(fields) + len(ACTIVE_FIELDS) + 1]
    ct, cv = fold_encode(approval[PREVIOUS_PRODUCT].to_list(), tr, va)
    ct[ct < 0], cv[cv < 0] = np.nan, np.nan
    extra = active.select(ACTIVE_FIELDS).hstack(approval.select(NEW_FIELDS[0], NEW_FIELDS[2]))
    extra = extra.to_numpy()
    xt = np.column_stack((xt, extra[tr, :3], ct, extra[tr, 3]))
    xv = np.column_stack((xv, extra[va, :3], cv, extra[va, 3]))
    del frame, active, approval, design

    if k == 0 and not (directory / "baseline-replay.json").exists():
        historical = pl.read_parquet(manifest["pos_oof_path"], columns=[ID, E039])
        if not historical[ID].filter(mask).equals(ids):
            raise ValueError("Historical E039 fold IDs changed")
        p = snapshot.select(POS_FIELDS[:4]).to_numpy()
        replayed, _ = fit_predict(
            "lightgbm", manifest["model_config"],
            np.column_stack((xt, p[tr])), np.column_stack((xv, p[va])),
            y[tr], categorical, [], [],
        )
        if not np.array_equal(replayed, historical[E039].filter(mask).to_numpy()):
            raise ValueError("First historical E039 fold did not refit exactly")
        publish_once(directory / "baseline-replay.json", json.dumps({"manifest_sha256": digest}))
        print("Verified exact E039 first-fold refit", flush=True)

    for arm, names in pending:
        print(f"Fitting {arm}, fold {k + 1}/5", flush=True)
        p = snapshot.select(names).to_numpy()
        prediction, info = fit_predict(
            "lightgbm", manifest["model_config"],
            np.column_stack((xt, p[tr])), np.column_stack((xv, p[va])),
            y[tr], categorical, [], [],
        )
        publish_parquet(
            checkpoint_path(directory, arm, k),
            pl.DataFrame({ID: ids, "prediction": prediction}),
            {"experiment": arm, "fold": k, "features_sha256": digest,
             "auc": float(roc_auc_score(y[va], prediction)), **info},
        )
        print(f"Saved {arm}, fold {k + 1}/5", flush=True)


def summarize_results(
    y: np.ndarray, folds: np.ndarray, scores: dict, stress: dict, snapshot: pl.DataFrame,
) -> dict:
    all_rows = np.ones(len(y), dtype=bool)
    groups = {
        "all": all_rows,
        "eligible_latest_pos": snapshot[POS_FIELDS[0]].to_numpy() > 0,
        "monthly_covered": snapshot[COVERAGE[0]].to_numpy() > 0,
        "monthly_overlap": snapshot[COVERAGE[3]].to_numpy() > 0,
        "higher_month_peak": snapshot[PEAKS[1]].to_numpy() > snapshot[PEAKS[0]].to_numpy(),
    }
    by_group = {}
    for name, mask in groups.items():
        pairs = (*POS_PAIRS, *MONTH_PAIRS) if name == "all" else (
            POS_PAIRS if name == "eligible_latest_pos" else MONTH_PAIRS
        )
        subset = y[mask]
        by_group[name] = {
            "rows": int(mask.sum()),
            "positives": int(subset.sum()),
            "paired": {
                f"{b}_minus_{a}": delong_auc_difference(subset, scores[a][mask], scores[b][mask])
                for a, b in pairs
            } if len(subset) and min(int(subset.sum()), int((subset == 0).sum())) >= 2 else {},
        }
    primary = {}
    for a, b in PRIMARY:
        key = f"{b}_minus_{a}"
        p = by_group["all"]["paired"][key]
        positive_folds = int(sum(
            roc_auc_score(y[folds == k], scores[b][folds == k])
            > roc_auc_score(y[folds == k], scores[a][folds == k])
            for k in np.unique(folds)
        ))
        primary[key] = {
            **p,
            "positive_folds": positive_folds,
            "stress_deltas": {
                name: models[b]["auc"] - models[a]["auc"]
                for name, models in stress.items() if name != "development"
            },
        }
    adjusted = holm_adjust({key: metric["p_value_two_sided"] for key, metric in primary.items()})
    for key, p in primary.items():
        p["holm_p"] = adjusted[key]
        p["meets_stability_rule"] = (
            p["holm_p"] < 0.05 and p["delta_auc"] > 0 and p["positive_folds"] >= 4
            and all(delta > 0 for delta in p["stress_deltas"].values())
        )
    baseline = stress["development"]
    return {
        "primary": primary,
        "groups": by_group,
        "pos_difference_in_conditional_auc_gains": (
            (baseline[E039]["auc"] - baseline[E038]["auc"])
            - (baseline[E041]["auc"] - baseline[E030]["auc"])
        ),
        "stress": stress,
    }


def run(directory: Path, workers: int) -> dict:
    p2 = verify_reference(DATA, MANIFEST, AUDIT / "p2_baseline_summary.json", FREEZE)
    approval = reference(DEVELOPMENT, DEVELOPMENT_SHA)
    pos = reference(POS_REPORT, POS_SHA)
    old = approval["inputs"]
    original = pos["inputs"]
    paths = original["paths"]
    pos_path = Path(pos["oof_path"]).with_name("pos_features.parquet")
    if (
        p2["freeze"] != old["freeze"] or p2["freeze"] != original["freeze"]
        or original["e030_report_sha256"] != DEVELOPMENT_SHA
        or original["model_config"] != old["model_config"]
        or original["arm_fields"][E039] != list(POS_FIELDS[:4])
        or sha256_file(pos_path) != original["pos_features_sha256"]
        or sha256_file(Path(lgb.basic._LIB._name)) != old["lightgbm_library_sha256"]
        or any(sha256_file(Path(p)) != old[f"{key}_sha256"] for key, p in paths.items())
    ):
        raise ValueError("Historical POS or E030 inputs changed")
    assignments = pl.read_parquet(FREEZE / "fold_assignments.parquet").sort(ID)
    spine = assignments.select(ID)
    labels = selected(scan(DATA, "application_train.csv").select(ID, TARGET, PRODUCT), spine)
    frame = pl.read_parquet(paths["base"], columns=[ID, "fold", BB_FLAG, EXT]).join(
        labels.collect(engine="streaming"), on=ID, how="left", maintain_order="left"
    )
    previous = pl.read_parquet(pos["oof_path"], columns=[ID, "fold", E030, E038, E039])
    control = pl.read_parquet(approval["oof_path"], columns=[ID, "fold", E030])
    if any(not f.select(ID, "fold").equals(assignments) for f in (frame, previous, control)):
        raise ValueError("Historical scores do not align to frozen folds")
    y, folds = frame[TARGET].to_numpy(), frame["fold"].to_numpy()
    if (
        not control[E030].equals(previous[E030])
        or set(np.unique(y)) != {0, 1}
        or (len(y), int(y.sum())) != (
            p2["freeze"]["development_rows"], p2["freeze"]["development_positive"]
        )
    ):
        raise ValueError("Development labels or E030 reference differ")
    print("Rechecking archived payment selection and bureau fold isolation", flush=True)
    payment = payment_audit(assignments, y, Path(paths["base"]))
    bureau = bureau_audit(assignments)

    test_file = FULL / "test_inputs.npy"
    if sha256_file(FULL / "prepared.json") != FULL_MANIFEST_SHA:
        raise ValueError("Test coverage manifest differs")
    test_manifest = read_json(FULL / "prepared.json")
    for name in ("test_inputs.npy", "ids.parquet"):
        if sha256_file(FULL / name) != test_manifest["inference_artifact_sha256"][name]:
            raise ValueError(f"Test coverage artifact changed: {name}")
    test = scan(DATA, "application_test.csv").select(ID, PRODUCT).sort(ID).collect()
    test_spine = test.select(ID)
    t = np.load(test_file, mmap_mode="r")
    if (
        not test[ID].equals(pl.read_parquet(FULL / "ids.parquet")["test_id"])
        or t.shape != (test.height, len(test_manifest["fields"]))
    ):
        raise ValueError("Test composition rows differ")
    test_fields = test_manifest["fields"]
    dcell = assign_cells(
        frame[BB_FLAG].to_numpy(), frame[EXT].to_numpy(), frame[PRODUCT].to_numpy()
    )
    tcell = assign_cells(
        t[:, test_fields.index(BB_FLAG)], t[:, test_fields.index(EXT)], test[PRODUCT].to_numpy()
    )
    monthly = snapshot_summary(DATA, spine, pos=True)
    latest = pl.read_parquet(pos_path)
    if not latest[ID].equals(spine[ID]) or not monthly[ID].equals(spine[ID]):
        raise ValueError("POS snapshots do not align to the applicant spine")
    snapshot = latest.hstack(monthly.drop(ID))
    feature_path = directory / "features.parquet"
    if not publish_parquet(feature_path, snapshot) and not pl.read_parquet(feature_path).equals(
        snapshot
    ):
        raise ValueError("Saved closeout features differ")
    coverage = {
        "credit_card_12m": {
            "development": snapshot_profile(snapshot_summary(DATA, spine, pos=False)),
            "test": snapshot_profile(snapshot_summary(DATA, test_spine, pos=False)),
        },
        "pos_3m": {
            "development": snapshot_profile(monthly),
            "test": snapshot_profile(snapshot_summary(DATA, test_spine, pos=True)),
        },
    }
    print(f"Peak coverage: {coverage}", flush=True)

    manifest = {
        "freeze": old["freeze"],
        "paths": paths,
        "base_fields": original["base_fields"],
        "numeric_end": original["numeric_end"],
        "categorical_end": original["categorical_end"],
        "model_config": original["model_config"],
        "arm_fields": {arm: list(names) for arm, names in MODEL_FIELDS.items()},
        "features_sha256": sha256_file(feature_path),
        "protocol_sha256": sha256_file(PROTOCOL),
        "implementation_sha256": sha256_file(Path(__file__)),
        "pos_oof_path": pos["oof_path"],
        "pos_report_sha256": POS_SHA,
        "e030_report_sha256": DEVELOPMENT_SHA,
        "test_manifest_sha256": FULL_MANIFEST_SHA,
    }
    path = directory / "inputs.json"
    publish_once(path, json.dumps(manifest, indent=2, allow_nan=False))
    if read_json(path) != manifest:
        raise ValueError("Closeout run manifest differs")
    digest = sha256_file(path)
    all_folds = [int(k) for k in np.unique(folds)]
    worker = partial(fit_fold, directory=directory, manifest=manifest, digest=digest, y=y)
    if workers == 1:
        for k in all_folds:
            worker(k)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(worker, all_folds))
    if read_json(directory / "baseline-replay.json") != {"manifest_sha256": digest}:
        raise ValueError("Historical E039 first-fold refit receipt differs")

    scores = {arm: previous[arm].to_numpy() for arm in (E030, E038, E039)}
    scores.update({arm: np.empty(len(y)) for arm in MODEL_FIELDS})
    fits = []
    for k in all_folds:
        mask = folds == k
        for arm in MODEL_FIELDS:
            file = checkpoint_path(directory, arm, k)
            scores[arm][mask], detail = read_checkpoint(
                file, spine[ID].filter(mask), arm, k, digest
            )
            if abs(detail["auc"] - roc_auc_score(y[mask], scores[arm][mask])) > 1e-12:
                raise ValueError(f"Stored fold AUC differs: {arm}, fold {k}")
            fits.append({**detail, "checkpoint_sha256": sha256_file(file)})
    oof = directory / "oof.parquet"
    expected = assignments.with_columns(*(pl.Series(arm, v) for arm, v in scores.items()))
    if not publish_parquet(oof, expected) and not pl.read_parquet(oof).equals(expected):
        raise ValueError("Closeout OOF differs from historical scores or candidate checkpoints")
    stress = {
        name: {
            arm: {key: v for key, v in row.items() if key != "pair_breakdown"}
            for arm, row in result["models"].items()
        }
        for name, result in evaluate_stress(y, folds, scores, dcell, tcell).items()
    }
    return {
        "status": "CLOSEOUT_DEVELOPMENT_CHECKS_COMPLETE",
        "inputs": manifest,
        "inputs_sha256": digest,
        "oof_path": oof.as_posix(),
        "oof_sha256": sha256_file(oof),
        "fits": fits,
        "e039_first_fold_refit_exact": True,
        "payment": payment,
        "bureau": bureau,
        "coverage": coverage,
        **summarize_results(y, folds, scores, stress, snapshot),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--resume", type=Path, metavar="RUN_DIR")
    args = parser.parse_args()
    prefix = "closeout-checks-"
    if args.resume is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        directory = RUNS / f"{prefix}{stamp}"
        directory.mkdir(parents=True, exist_ok=False)
    else:
        directory = args.resume
        if not directory.is_dir() or not directory.name.startswith(prefix):
            parser.error("--resume requires a closeout-checks directory")
        stamp = directory.name.removeprefix(prefix)
    print(f"Closeout development run: {directory}", flush=True)
    report = AUDIT / f"closeout_checks_{stamp}.json"
    if report.exists():
        if sha256_file(directory / "oof.parquet") != read_json(report)["oof_sha256"]:
            raise ValueError("Published closeout OOF changed")
    else:
        publish_once(report, json.dumps(run(directory, args.workers), indent=2, allow_nan=False))
    print(report, flush=True)


if __name__ == "__main__":
    main()
