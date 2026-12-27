"""P4.2: diagnose incremental information and error complementarity in frozen OOF models.

This stage performs no model fitting, holdout evaluation, test prediction, or blend search.
All reported comparisons are conditional descriptive diagnostics on the frozen development OOF set.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
import yaml
from scipy.stats import rankdata, spearmanr

from hcdr.adversarial_validation import SOURCES, history_flags
from hcdr.data_audit import EXPECTED_FILES, sha256_file
from hcdr.relational_audit import scan
from hcdr.run_p2 import metrics

BASELINE = "E015_recent"
CANDIDATES = (
    "E018_catboost_gpu",
    "E019_xgboost_gpu",
    "E020_lightgbm_gpu",
)
EXPECTED_ROWS = 246008
EXPECTED_POSITIVE = 19860
EXPECTED_FOLDS = (0, 1, 2, 3, 4)
EPS = 1e-15


def resolve_path(value: str | Path) -> Path:
    return Path(str(value).replace("\\", "/"))


def safe_correlation(left: np.ndarray, right: np.ndarray, method: str) -> float | None:
    if left.size < 2 or np.unique(left).size < 2 or np.unique(right).size < 2:
        return None
    if method == "pearson":
        value = np.corrcoef(left, right)[0, 1]
    elif method == "spearman":
        value = spearmanr(left, right).statistic
    else:
        raise ValueError(f"Unsupported correlation method: {method}")
    return float(value) if np.isfinite(value) else None


def top_k_overlap(
    reference: np.ndarray, candidate: np.ndarray, fractions: tuple[float, ...] = (0.01, 0.05, 0.10),
) -> list[dict]:
    n = reference.size
    if candidate.size != n:
        raise ValueError("Reference and candidate predictions must have equal length")
    reference_order = np.argsort(-reference, kind="stable")
    candidate_order = np.argsort(-candidate, kind="stable")
    rows = []
    for fraction in fractions:
        k = max(1, int(np.ceil(n * fraction)))
        reference_top = set(reference_order[:k].tolist())
        candidate_top = set(candidate_order[:k].tolist())
        intersection = len(reference_top & candidate_top)
        union = 2 * k - intersection
        only = k - intersection
        rows.append({
            "fraction": fraction,
            "k": k,
            "overlap": intersection,
            "reference_only": only,
            "candidate_only": only,
            "jaccard": float(intersection / union) if union else 1.0,
            "reference_recall": float(intersection / k),
            "candidate_precision": float(intersection / k),
        })
    return rows


def probability_similarity(
    y: np.ndarray, reference: np.ndarray, candidate: np.ndarray,
) -> dict:
    difference = np.abs(candidate - reference)
    by_target = {}
    for label in (0, 1):
        mask = y == label
        by_target[str(label)] = {
            "rows": int(mask.sum()),
            "pearson": safe_correlation(reference[mask], candidate[mask], "pearson"),
            "spearman": safe_correlation(reference[mask], candidate[mask], "spearman"),
            "mean_absolute_difference": float(difference[mask].mean()),
            "median_absolute_difference": float(np.median(difference[mask])),
            "p95_absolute_difference": float(np.quantile(difference[mask], 0.95)),
        }
    ref_rank = rankdata(reference, method="average") / reference.size
    cand_rank = rankdata(candidate, method="average") / candidate.size
    return {
        "pearson": safe_correlation(reference, candidate, "pearson"),
        "spearman": safe_correlation(reference, candidate, "spearman"),
        "mean_absolute_probability_difference": float(difference.mean()),
        "median_absolute_probability_difference": float(np.median(difference)),
        "p95_absolute_probability_difference": float(np.quantile(difference, 0.95)),
        "p99_absolute_probability_difference": float(np.quantile(difference, 0.99)),
        "mean_absolute_rank_percentile_difference": float(np.mean(np.abs(ref_rank - cand_rank))),
        "class_conditional": by_target,
        "top_k_risk_overlap": top_k_overlap(reference, candidate),
    }


def row_losses(y: np.ndarray, prediction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    clipped = np.clip(prediction, EPS, 1.0 - EPS)
    log_loss = -(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))
    brier = np.square(prediction - y)
    return log_loss, brier


def distribution_summary(values: np.ndarray) -> dict:
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p01": float(np.quantile(values, 0.01)),
        "p05": float(np.quantile(values, 0.05)),
        "p50": float(np.quantile(values, 0.50)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "maximum": float(np.max(values)),
    }


def paired_loss_diagnostics(
    reference_loss: np.ndarray, candidate_loss: np.ndarray,
) -> dict:
    delta = candidate_loss - reference_loss
    n = delta.size
    se = float(np.std(delta, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return {
        "delta_candidate_minus_reference": float(delta.mean()),
        "normal_95_interval_descriptive": [
            float(delta.mean() - 1.959963984540054 * se),
            float(delta.mean() + 1.959963984540054 * se),
        ],
        "standard_error_iid_reference_only": se,
        "candidate_better_fraction": float(np.mean(delta < 0)),
        "candidate_worse_fraction": float(np.mean(delta > 0)),
        "tie_fraction": float(np.mean(delta == 0)),
        "delta_distribution": distribution_summary(delta),
    }


def _loss_delta_by_class(
    y: np.ndarray, reference_loss: np.ndarray, candidate_loss: np.ndarray,
) -> dict:
    delta = candidate_loss - reference_loss
    result = {}
    for label in (0, 1):
        mask = y == label
        result[str(label)] = {
            "rows": int(mask.sum()),
            "mean_delta_candidate_minus_reference": float(delta[mask].mean()),
            "candidate_better_fraction": float(np.mean(delta[mask] < 0)),
            "candidate_worse_fraction": float(np.mean(delta[mask] > 0)),
            "delta_distribution": distribution_summary(delta[mask]),
        }
    return result


def high_loss_tail_diagnostics(
    reference_loss: np.ndarray, candidate_loss: np.ndarray,
    fractions: tuple[float, ...] = (0.01, 0.05, 0.10),
) -> list[dict]:
    n = reference_loss.size
    if candidate_loss.size != n:
        raise ValueError("Reference and candidate losses must have equal length")
    reference_order = np.argsort(-reference_loss, kind="stable")
    candidate_order = np.argsort(-candidate_loss, kind="stable")
    rows = []
    for fraction in fractions:
        k = max(1, int(np.ceil(n * fraction)))
        reference_top = reference_order[:k]
        candidate_top = candidate_order[:k]
        reference_tail = set(reference_top.tolist())
        candidate_tail = set(candidate_top.tolist())
        overlap = len(reference_tail & candidate_tail)
        union = 2 * k - overlap
        reference_indices = np.sort(reference_top)
        rescued = candidate_loss[reference_indices] < reference_loss[reference_indices]
        new_tail_rows = k - overlap
        rows.append({
            "fraction": fraction,
            "k": k,
            "tail_overlap": overlap,
            "tail_jaccard": float(overlap / union) if union else 1.0,
            "reference_tail_rows_improved": int(rescued.sum()),
            "reference_tail_rescue_fraction": float(rescued.mean()),
            "reference_tail_mean_loss_reference": float(
                reference_loss[reference_indices].mean()
            ),
            "reference_tail_mean_loss_candidate": float(
                candidate_loss[reference_indices].mean()
            ),
            "candidate_new_tail_rows": new_tail_rows,
            "candidate_new_tail_fraction_of_candidate_tail": float(new_tail_rows / k),
        })
    return rows


def calibration_diagnostics(y: np.ndarray, prediction: np.ndarray, bins: int = 10) -> dict:
    order = np.argsort(prediction, kind="stable")
    chunks = np.array_split(order, min(bins, order.size))
    rows = []
    ece = 0.0
    for index, chunk in enumerate(chunks, start=1):
        mean_prediction = float(prediction[chunk].mean())
        observed_rate = float(y[chunk].mean())
        gap = abs(mean_prediction - observed_rate)
        ece += (chunk.size / y.size) * gap
        rows.append({
            "bin": index,
            "rows": int(chunk.size),
            "positive": int(y[chunk].sum()),
            "mean_prediction": mean_prediction,
            "observed_rate": observed_rate,
            "absolute_gap": gap,
        })
    return {
        "method": "equal-frequency bins by prediction rank; descriptive",
        "bins": rows,
        "expected_calibration_error": float(ece),
        "calibration_in_large_prediction_minus_observed": float(prediction.mean() - y.mean()),
    }


def model_diagnostics(
    y: np.ndarray, reference: np.ndarray, candidate: np.ndarray,
) -> dict:
    ref_ll, ref_brier = row_losses(y, reference)
    cand_ll, cand_brier = row_losses(y, candidate)
    candidate_metrics = metrics(y, candidate)
    reference_metrics = metrics(y, reference)
    return {
        "metrics": candidate_metrics,
        "delta_vs_reference": {
            "roc_auc": float(candidate_metrics["roc_auc"] - reference_metrics["roc_auc"]),
            "average_precision": float(
                candidate_metrics["average_precision"] - reference_metrics["average_precision"]
            ),
            "log_loss": float(cand_ll.mean() - ref_ll.mean()),
            "brier": float(cand_brier.mean() - ref_brier.mean()),
        },
        "prediction_similarity": probability_similarity(y, reference, candidate),
        "paired_log_loss": {
            **paired_loss_diagnostics(ref_ll, cand_ll),
            "class_conditional": _loss_delta_by_class(y, ref_ll, cand_ll),
        },
        "paired_brier": {
            **paired_loss_diagnostics(ref_brier, cand_brier),
            "class_conditional": _loss_delta_by_class(y, ref_brier, cand_brier),
        },
        "high_log_loss_tail": high_loss_tail_diagnostics(ref_ll, cand_ll),
        "high_brier_tail": high_loss_tail_diagnostics(ref_brier, cand_brier),
        "calibration": {
            "reference": calibration_diagnostics(y, reference),
            "candidate": calibration_diagnostics(y, candidate),
        },
    }


def _add_quantile_groups(
    groups: dict[str, np.ndarray], name: str, values: np.ndarray, bins: int,
) -> None:
    valid = np.flatnonzero(np.isfinite(values))
    if valid.size < bins:
        return
    ordered = valid[np.argsort(values[valid], kind="stable")]
    for index, chunk in enumerate(np.array_split(ordered, bins), start=1):
        mask = np.zeros(values.size, dtype=bool)
        mask[chunk] = True
        groups[f"{name}_q{index:02d}"] = mask


def build_subgroups(
    features: pl.DataFrame,
    history: pl.DataFrame | None,
    champion: np.ndarray,
) -> dict[str, np.ndarray]:
    n = features.height
    groups: dict[str, np.ndarray] = {}
    for column in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"):
        values = features[column].cast(pl.Float64).to_numpy().copy()
        missing = ~np.isfinite(values)
        groups[f"{column}_missing"] = missing
        groups[f"{column}_observed"] = ~missing
        _add_quantile_groups(groups, column, values, 10)

    for column, bins in (("AMT_INCOME_TOTAL", 4), ("DAYS_BIRTH", 4)):
        values = features[column].cast(pl.Float64).to_numpy().copy()
        values = np.abs(values) if column == "DAYS_BIRTH" else values
        values[~np.isfinite(values)] = np.nan
        _add_quantile_groups(groups, column, values, bins)

    for column in ("NAME_CONTRACT_TYPE", "NAME_INCOME_TYPE"):
        values = features[column].to_list()
        counts = Counter(value for value in values if value is not None)
        for value, count in counts.most_common():
            if count < 1000:
                continue
            slug = re.sub(r"[^A-Za-z0-9]+", "_", str(value)).strip("_")[:36] or "other"
            groups[f"{column}_{slug}"] = np.asarray(
                [item == value for item in values], dtype=bool,
            )

    risk_order = np.argsort(champion, kind="stable")
    for index, chunk in enumerate(np.array_split(risk_order, 10), start=1):
        mask = np.zeros(n, dtype=bool)
        mask[chunk] = True
        groups[f"E015_risk_decile_{index:02d}"] = mask

    if history is not None:
        for column in ("has_bureau", "has_previous", "has_pos", "has_card", "has_installments"):
            if column not in history.columns:
                continue
            values = history[column].to_numpy()
            groups[f"{column}_yes"] = values == 1
            groups[f"{column}_no"] = values == 0
    return groups


def subgroup_metrics(
    y: np.ndarray,
    predictions: dict[str, np.ndarray],
    groups: dict[str, np.ndarray],
    min_rows: int,
    min_positive: int,
) -> tuple[list[dict], list[dict]]:
    included, excluded = [], []
    for name, mask in groups.items():
        rows = int(mask.sum())
        positives = int(y[mask].sum())
        negatives = rows - positives
        if rows < min_rows or positives < min_positive or negatives < min_positive:
            excluded.append({
                "group": name,
                "rows": rows,
                "positive": positives,
                "negative": negatives,
                "reason": "INSUFFICIENT_SUPPORT",
            })
            continue
        baseline_metrics = metrics(y[mask], predictions[BASELINE][mask])
        model_rows = {}
        for model in CANDIDATES:
            candidate_metrics = metrics(y[mask], predictions[model][mask])
            model_rows[model] = {
                "metrics": candidate_metrics,
                "delta_vs_E015": {
                    key: float(candidate_metrics[key] - baseline_metrics[key])
                    for key in baseline_metrics
                },
            }
        included.append({
            "group": name,
            "rows": rows,
            "positive": positives,
            "negative": negatives,
            "E015": baseline_metrics,
            "candidates": model_rows,
        })
    return included, excluded


def _load_oof(path_value: str, expected_hash: str, name: str) -> pl.DataFrame:
    path = resolve_path(path_value)
    if not path.is_file():
        raise FileNotFoundError(f"{name} OOF not found: {path}")
    observed_hash = sha256_file(path)
    if observed_hash != expected_hash:
        raise ValueError(f"{name} OOF SHA256 mismatch")
    frame = pl.read_parquet(path).sort("SK_ID_CURR")
    if frame["SK_ID_CURR"].null_count() or frame["SK_ID_CURR"].n_unique() != frame.height:
        raise ValueError(f"{name} OOF IDs are null or duplicated")
    return frame


def load_development_inputs(
    p4_1_path: Path, data_dir: Path, freeze_dir: Path,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray], pl.DataFrame]:
    report = json.loads(p4_1_path.read_text(encoding="utf-8"))
    if report.get("status") != "PAIRED_OOF_ADJUDICATION_COMPLETE_PENDING_REVIEW":
        raise ValueError("Unexpected P4.1 report status")
    if report.get("baseline", {}).get("experiment") != BASELINE:
        raise ValueError("P4.1 baseline is not E015_recent")
    if set(report.get("candidates", {})) != set(CANDIDATES):
        raise ValueError("P4.1 candidate inventory changed")
    population = report.get("population", {})
    if population.get("rows") != EXPECTED_ROWS or population.get("positive") != EXPECTED_POSITIVE:
        raise ValueError("P4.1 development population differs from frozen protocol")

    inputs = report["inputs"]
    assignments_path = freeze_dir / "fold_assignments.parquet"
    if sha256_file(assignments_path) != inputs["fold_assignments_sha256"]:
        raise ValueError("Frozen fold assignment SHA256 mismatch")
    assignments = pl.read_parquet(assignments_path).sort("SK_ID_CURR")
    if assignments.height != EXPECTED_ROWS:
        raise ValueError("Unexpected development fold-assignment row count")
    if assignments["SK_ID_CURR"].null_count() or (
        assignments["SK_ID_CURR"].n_unique() != assignments.height
    ):
        raise ValueError("Frozen development IDs are null or duplicated")
    if tuple(sorted(assignments["fold"].unique().to_list())) != EXPECTED_FOLDS:
        raise ValueError("Frozen fold inventory changed")

    labels = (
        scan(data_dir, "application_train.csv")
        .select("SK_ID_CURR", "TARGET")
        .join(assignments.lazy(), on="SK_ID_CURR", how="inner")
        .sort("SK_ID_CURR")
        .collect(engine="streaming")
    )
    if labels.height != EXPECTED_ROWS or labels["SK_ID_CURR"].n_unique() != EXPECTED_ROWS:
        raise ValueError("TARGET-to-development join did not produce the frozen population")
    if labels["TARGET"].null_count() or set(labels["TARGET"].unique().to_list()) != {0, 1}:
        raise ValueError("TARGET contains null or unexpected labels")
    if int(labels["TARGET"].sum()) != EXPECTED_POSITIVE:
        raise ValueError("Development positive count differs from P4.1")
    if not np.array_equal(labels["SK_ID_CURR"].to_numpy(), assignments["SK_ID_CURR"].to_numpy()):
        raise ValueError("TARGET IDs do not exactly match frozen development IDs")
    if not np.array_equal(labels["fold"].to_numpy(), assignments["fold"].to_numpy()):
        raise ValueError("TARGET fold alignment changed")

    p3c = _load_oof(inputs["p3c_oof"], inputs["p3c_oof_sha256"], "P3C")
    catxgb = _load_oof(
        inputs["p4_catxgb_oof"],
        inputs["p4_catxgb_oof_sha256"],
        "P4 CatBoost/XGBoost",
    )
    lgbm = _load_oof(inputs["p4_lgbm_oof"], inputs["p4_lgbm_oof_sha256"], "P4 LightGBM")
    expected_ids = labels["SK_ID_CURR"].to_numpy()
    expected_folds = labels["fold"].to_numpy()
    for name, frame in (("P3C", p3c), ("P4 CatBoost/XGBoost", catxgb), ("P4 LightGBM", lgbm)):
        ids_match = np.array_equal(frame["SK_ID_CURR"].to_numpy(), expected_ids)
        if frame.height != EXPECTED_ROWS or not ids_match:
            raise ValueError(f"{name} OOF applicant IDs differ from development population")
        if not np.array_equal(frame["fold"].to_numpy(), expected_folds):
            raise ValueError(f"{name} OOF fold assignments differ from frozen folds")

    reference = p3c[BASELINE].to_numpy().astype(np.float64, copy=False)
    if not np.array_equal(catxgb[BASELINE].to_numpy(), reference):
        raise ValueError("CatBoost/XGBoost OOF E015 control differs from P3C")
    if not np.array_equal(lgbm[BASELINE].to_numpy(), reference):
        raise ValueError("LightGBM OOF E015 control differs from P3C")

    predictions = {
        BASELINE: reference,
        "E018_catboost_gpu": catxgb["E018_catboost_gpu"].to_numpy().astype(np.float64, copy=False),
        "E019_xgboost_gpu": catxgb["E019_xgboost_gpu"].to_numpy().astype(np.float64, copy=False),
        "E020_lightgbm_gpu": lgbm["E020_lightgbm_gpu"].to_numpy().astype(np.float64, copy=False),
    }
    y = labels["TARGET"].to_numpy().astype(np.int8, copy=False)
    folds = labels["fold"].to_numpy().astype(np.int8, copy=False)
    for name, values in predictions.items():
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError(f"{name} contains invalid probabilities")
    for name, values in predictions.items():
        observed = metrics(y, values)
        expected = (
            report["baseline"]["metrics"]
            if name == BASELINE
            else report["candidates"][name]["metrics"]
        )
        for metric, value in observed.items():
            if not np.isclose(value, expected[metric], rtol=0, atol=1e-12):
                raise ValueError(f"{name} {metric} does not reconcile with P4.1")
    return report, y, folds, expected_ids, predictions, assignments


def _feature_frame(
    data_dir: Path, assignments: pl.DataFrame, expected_ids: np.ndarray,
) -> pl.DataFrame:
    columns = [
        "SK_ID_CURR", "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
        "AMT_INCOME_TOTAL", "DAYS_BIRTH", "NAME_CONTRACT_TYPE", "NAME_INCOME_TYPE",
    ]
    frame = (
        scan(data_dir, "application_train.csv")
        .select(columns)
        .join(assignments.lazy().select("SK_ID_CURR"), on="SK_ID_CURR", how="inner")
        .sort("SK_ID_CURR")
        .collect(engine="streaming")
    )
    if not np.array_equal(frame["SK_ID_CURR"].to_numpy(), expected_ids):
        raise ValueError("Subgroup feature rows do not align with OOF predictions")
    return frame


def verify_source_hashes(data_dir: Path, manifest: dict, include_history: bool) -> dict[str, str]:
    expected = {item["name"]: item["sha256"] for item in manifest["files"]}
    if set(expected) != set(EXPECTED_FILES):
        raise ValueError("Unexpected manifest inventory")
    registered = "".join(name + expected[name] for name in EXPECTED_FILES)
    if sha256(registered.encode("ascii")).hexdigest() != manifest["data_version"]:
        raise ValueError("Manifest entries do not match the frozen data version")
    names = ["application_train.csv", *(SOURCES.values() if include_history else ())]
    actual = {}
    for name in names:
        actual[name] = sha256_file(data_dir / name)
        if actual[name] != expected.get(name):
            raise ValueError(f"{name} SHA256 differs from the frozen local manifest")
    return actual


def run(args: argparse.Namespace, loaded_inputs=None) -> dict:
    run_started = perf_counter()
    p4_1_path = args.p4_1_json
    if p4_1_path is None:
        candidates = sorted(args.audit_dir.glob("p4_1_paired_adjudication_*.json"))
        if not candidates:
            raise FileNotFoundError("No P4.1 aggregate JSON found under reports/audits")
        p4_1_path = candidates[-1]
    if loaded_inputs is None:
        print("[P4.2] Loading and verifying frozen OOF inputs...", flush=True)
        loaded_inputs = load_development_inputs(
            p4_1_path, args.data_dir, args.freeze_dir,
        )
    report, y, folds, ids, predictions, assignments = loaded_inputs
    manifest = yaml.safe_load(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("data_version") != report.get("data_version"):
        raise ValueError("Local data manifest version differs from P4.1")
    source_hashes = verify_source_hashes(args.data_dir, manifest, not args.skip_history_flags)

    print("[P4.2] Building development feature groups...", flush=True)
    features = _feature_frame(args.data_dir, assignments, ids)
    history = None
    if not args.skip_history_flags:
        print("[P4.2] Computing historical source-coverage flags...", flush=True)
        history = history_flags(args.data_dir, features.select("SK_ID_CURR"))
        if history.height != EXPECTED_ROWS:
            raise ValueError("Historical source flags changed development row count")

    groups = build_subgroups(features, history, predictions[BASELINE])
    all_predictions = {BASELINE: predictions[BASELINE], **{
        name: predictions[name] for name in CANDIDATES
    }}
    subgroup_started = perf_counter()
    print(
        f"[P4.2] Computing subgroup metrics across {len(groups)} groups...",
        flush=True,
    )
    included, excluded = subgroup_metrics(
        y, all_predictions, groups, args.min_subgroup_rows, args.min_subgroup_positive,
    )
    subgroup_elapsed = perf_counter() - subgroup_started
    print(
        f"[P4.2] Subgroup metrics finished in {subgroup_elapsed:.1f}s.",
        flush=True,
    )

    print(
        f"[P4.2] Subgroup diagnostics complete: {len(included)} included, "
        f"{len(excluded)} excluded. Starting model diagnostics.",
        flush=True,
    )
    models = {}
    for index, name in enumerate(CANDIDATES, start=1):
        model_started = perf_counter()
        print(
            f"[P4.2] Model diagnostics {index}/{len(CANDIDATES)}: {name}",
            flush=True,
        )
        models[name] = model_diagnostics(
            y, predictions[BASELINE], predictions[name],
        )
        elapsed = perf_counter() - model_started
        print(f"[P4.2] Completed {name} in {elapsed:.1f}s.", flush=True)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    input_info = report["inputs"]
    result = {
        "status": "ERROR_COMPLEMENTARITY_DIAGNOSTICS_COMPLETE_PENDING_REVIEW",
        "run_id": run_id,
        "p4_1_run_id": report["run_id"],
        "validation_version": report["validation_version"],
        "data_version": report["data_version"],
        "scope": "development OOF only; descriptive; conditional on frozen fold-trained models",
        "population": {
            "rows": int(y.size),
            "positive": int(y.sum()),
            "negative": int((y == 0).sum()),
            "folds": [
                {
                    "fold": int(fold),
                    "rows": int((folds == fold).sum()),
                    "positive": int(((folds == fold) & (y == 1)).sum()),
                }
                for fold in EXPECTED_FOLDS
            ],
        },
        "input_integrity": {
            "p4_1_report": str(p4_1_path),
            "p4_1_run_id": report["run_id"],
            "p4_1_report_sha256": sha256_file(p4_1_path),
            "application_train_sha256": source_hashes["application_train.csv"],
            "verified_source_sha256": source_hashes,
            "manifest_data_version": manifest["data_version"],
            "manifest_path": str(args.manifest),
            "p3c_oof_sha256": input_info["p3c_oof_sha256"],
            "p4_catxgb_oof_sha256": input_info["p4_catxgb_oof_sha256"],
            "p4_lgbm_oof_sha256": input_info["p4_lgbm_oof_sha256"],
            "fold_assignments_sha256": input_info["fold_assignments_sha256"],
            "id_unique": True,
            "id_sets_identical": True,
            "folds_identical": True,
            "e015_control_predictions_exact": True,
            "target_join_exact": True,
            "p4_1_metrics_reconciled": True,
        },
        "baseline": {
            "experiment": BASELINE,
            "metrics": metrics(y, predictions[BASELINE]),
        },
        "models_vs_E015": models,
        "subgroup_analysis": {
            "feature_groups": len(groups),
            "included_groups": included,
            "excluded_low_support_groups": excluded,
            "minimum_rows": args.min_subgroup_rows,
            "minimum_positive_and_negative": args.min_subgroup_positive,
            "history_flags_included": history is not None,
            "interpretation": (
                "Descriptive subgroup diagnostics; not causal, not fairness certification, "
                "and not independently corrected for multiple subgroup comparisons."
            ),
        },
        "restrictions": [
            "No model was fitted or retrained.",
            "No locked holdout IDs or labels were evaluated.",
            "No application_test rows or predictions were used.",
            "No blend weights, stacking model, or calibration transform were fitted.",
            "No row-level predictions, customer IDs, or labels were exported.",
            "Loss-difference normal intervals are descriptive iid references, "
            "not cluster-robust inference.",
            "Subgroup results are exploratory and are not confirmatory hypothesis tests.",
            "Historical source flags describe extract coverage, "
            "not certified point-in-time availability.",
            "All results are conditional on the saved fold-trained OOF models.",
        ],
    }

    args.audit_dir.mkdir(parents=True, exist_ok=True)
    run_dir = args.experiment_dir / f"P4.2-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    json_path = args.audit_dir / f"p4_2_error_complementarity_{run_id}.json"
    markdown_path = args.audit_dir / f"P4_2_ERROR_COMPLEMENTARITY_{run_id}.md"
    payload = json.dumps(result, indent=2, allow_nan=False)
    json_path.write_text(payload, encoding="utf-8")
    markdown_path.write_text(build_markdown(result), encoding="utf-8")
    (run_dir / "run.json").write_text(payload, encoding="utf-8")
    elapsed = perf_counter() - run_started
    print(f"P4.2 status: {result['status']} ({elapsed:.1f}s)")
    print(f"Aggregate JSON: {json_path}")
    print(f"Review report: {markdown_path}")
    print(f"Subgroups included: {len(included)}; insufficient support: {len(excluded)}")
    print("No row-level OOF predictions, customer IDs, labels or test predictions were exported.")
    return result


def build_markdown(result: dict) -> str:
    baseline = result["baseline"]["metrics"]
    lines = [
        "# P4.2 — Error Complementarity & Model Diagnostics",
        "",
        f"- Run: {result['run_id']}",
        f"- P4.1 source run: {result['p4_1_run_id']}",
        f"- Population: {result['population']['rows']:,} development OOF rows; "
        f"{result['population']['positive']:,} positives",
        "- Scope: frozen development OOF only; no fitting, holdout or test evaluation",
        "",
        "## Reference",
        "",
        f"- E015 ROC-AUC: {baseline['roc_auc']:.6f}",
        f"- E015 AP: {baseline['average_precision']:.6f}",
        f"- E015 Log Loss: {baseline['log_loss']:.6f}",
        f"- E015 Brier: {baseline['brier']:.6f}",
        "",
        "## Candidate diagnostics",
        "",
        "| Model | Δ AUC | Δ AP | Δ Log Loss | Δ Brier | Pearson | Spearman | Top 5% Jaccard |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in result["models_vs_E015"].items():
        similarity = item["prediction_similarity"]
        top5 = next(row for row in similarity["top_k_risk_overlap"] if row["fraction"] == 0.05)
        delta = item["delta_vs_reference"]
        lines.append(
            f"| {name} | {delta['roc_auc']:+.6f} | {delta['average_precision']:+.6f} | "
            f"{delta['log_loss']:+.6f} | {delta['brier']:+.6f} | "
            f"{similarity['pearson']:.4f} | {similarity['spearman']:.4f} | "
            f"{top5['jaccard']:.4f} |"
        )
    lines.extend([
        "",
        "## Error-tail complementarity",
        "",
        "| Model | Tail | Overlap Jaccard | Reference-tail rescued | New candidate-tail rows |",
        "|---|---:|---:|---:|---:|",
    ])
    for name, item in result["models_vs_E015"].items():
        for row in item["high_log_loss_tail"]:
            lines.append(
                f"| {name} | {row['fraction']:.0%} | {row['tail_jaccard']:.4f} | "
                f"{row['reference_tail_rescue_fraction']:.2%} | "
                f"{row['candidate_new_tail_rows']} |"
            )
    lines.extend([
        "",
        "## Subgroup coverage",
        "",
        f"- Defined groups: {result['subgroup_analysis']['feature_groups']}",
        f"- Reported groups: {len(result['subgroup_analysis']['included_groups'])}",
        f"- Excluded for insufficient support: "
        f"{len(result['subgroup_analysis']['excluded_low_support_groups'])}",
        "",
        "Subgroup metrics are exploratory and descriptive. They are not causal findings, "
        "fairness certification, or confirmatory tests.",
        "",
        "## Decision boundary",
        "",
        "- Prediction diversity is not equivalent to useful error complementarity.",
        "- A candidate is not promoted by correlation, top-K overlap, or subgroup results alone.",
        "- Any later blend or stacking experiment requires a separate pre-registered design and "
        "out-of-sample weight selection.",
        "- All diagnostics are conditional on the frozen OOF predictions and do not include "
        "model retraining variability.",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p4-1-json", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.local.yaml"))
    parser.add_argument("--freeze-dir", type=Path, default=Path("artifacts/validation"))
    parser.add_argument("--audit-dir", type=Path, default=Path("reports/audits"))
    parser.add_argument("--experiment-dir", type=Path, default=Path("artifacts/experiments"))
    parser.add_argument("--min-subgroup-rows", type=int, default=1000)
    parser.add_argument("--min-subgroup-positive", type=int, default=100)
    parser.add_argument("--skip-history-flags", action="store_true")
    args = parser.parse_args()
    if args.min_subgroup_rows < 1 or args.min_subgroup_positive < 1:
        parser.error("Subgroup support thresholds must be positive")
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
