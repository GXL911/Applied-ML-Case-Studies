"""P4.1: paired adjudication of frozen OOF predictions from P4 GPU candidates."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import norm, spearmanr
from sklearn.metrics import roc_auc_score

from hcdr.data_audit import sha256_file
from hcdr.relational_audit import scan
from hcdr.run_p2 import metrics
from hcdr.run_p3a import verify_reference

P3C_SHA256 = "3dd250dd634d49f9d859d6e72a2ca19b9baeecda58e93b960960f91e6e947f5d"
P4_CODE_COMMIT = "d62335636488d1bd4d800f68a8a817c64c581573"
P4_CATXGB_OOF_SHA256 = "de42540afdf8dad840269e4e3aeb0c95df872452ed44f35b3ce9023280344bc3"
P4_LGBM_OOF_SHA256 = "b4e6d1efac6edb41da1deb3382654fee243efaaeebf3afec78b14bed462d113d"
BASELINE = "E015_recent"
CATXGB_CANDIDATES = ("E018_catboost_gpu", "E019_xgboost_gpu")
LGBM_CANDIDATES = ("E020_lightgbm_gpu",)
METRIC_KEYS = ("roc_auc", "average_precision", "log_loss", "brier")
# Empirically established by exact replay of all five saved P4 fold metrics.
# P4's OOF matrix is float64, so pooled P4 summaries are reconciled in float64;
# fold_results were calculated before OOF assignment and retain model output dtype.
HISTORICAL_FOLD_DTYPES = {
    "E018_catboost_gpu": "float64",
    "E019_xgboost_gpu": "float32",
    "E020_lightgbm_gpu": "float64",
}
CANONICAL_ANALYSIS_DTYPE = "float64"
METRIC_RECONCILIATION_ATOL = 1e-12
Z_975 = 1.959963984540054


def validate_probabilities(values: np.ndarray, name: str) -> None:
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError(f"{name}: predictions must be a finite one-dimensional array")
    if ((values < 0) | (values > 1)).any():
        raise ValueError(f"{name}: probabilities outside [0, 1]")


def _auc_components(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """DeLong structural components for one score vector, with half-credit ties."""
    positive = p[y == 1]
    negative = p[y == 0]
    if positive.size < 2 or negative.size < 2:
        raise ValueError("AUC comparison requires at least two observations per class")

    neg_sorted = np.sort(negative)
    left = np.searchsorted(neg_sorted, positive, side="left")
    right = np.searchsorted(neg_sorted, positive, side="right")
    v10 = (left + right) / (2.0 * negative.size)

    pos_sorted = np.sort(positive)
    left = np.searchsorted(pos_sorted, negative, side="left")
    right = np.searchsorted(pos_sorted, negative, side="right")
    v01 = 1.0 - (left + right) / (2.0 * positive.size)
    return v10, v01


def delong_auc_difference(
    y: np.ndarray, reference: np.ndarray, candidate: np.ndarray,
) -> dict:
    """Paired DeLong comparison: candidate AUC minus reference AUC."""
    y = np.asarray(y, dtype=np.int8)
    validate_probabilities(reference, "reference")
    validate_probabilities(candidate, "candidate")
    if y.size != reference.size or y.size != candidate.size or set(np.unique(y)) != {0, 1}:
        raise ValueError("Incompatible labels and predictions")

    ref_v10, ref_v01 = _auc_components(y, reference)
    cand_v10, cand_v01 = _auc_components(y, candidate)
    delta = float(roc_auc_score(y, candidate) - roc_auc_score(y, reference))
    d10, d01 = cand_v10 - ref_v10, cand_v01 - ref_v01
    variance = float(np.var(d10, ddof=1) / d10.size + np.var(d01, ddof=1) / d01.size)
    if variance <= 0:
        standard_error = 0.0
        z_score = 0.0 if delta == 0 else None
        p_value = 1.0 if delta == 0 else 0.0
    else:
        standard_error = float(np.sqrt(variance))
        z_score = delta / standard_error
        p_value = float(2.0 * norm.sf(abs(z_score)))
    return {
        "delta_auc": delta,
        "standard_error": standard_error,
        "ci_95": [delta - Z_975 * standard_error, delta + Z_975 * standard_error],
        "z_score": z_score,
        "p_value_two_sided": p_value,
        "method": "paired DeLong; asymptotic; conditional on frozen OOF predictions",
    }


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Holm step-down family-wise adjustment."""
    ordered = sorted(p_values, key=p_values.get)
    count = len(ordered)
    adjusted: dict[str, float] = {}
    running = 0.0
    for index, name in enumerate(ordered):
        value = min(1.0, (count - index) * float(p_values[name]))
        running = max(running, value)
        adjusted[name] = running
    return adjusted


def paired_bootstrap_auc_deltas(
    y: np.ndarray,
    folds: np.ndarray,
    reference: np.ndarray,
    candidates: dict[str, np.ndarray],
    replicates: int = 1000,
    seed: int = 2026,
) -> dict[str, dict]:
    """Fold-by-class stratified paired bootstrap for pooled OOF AUC deltas."""
    if replicates < 100:
        raise ValueError("Use at least 100 bootstrap replicates")
    rng = np.random.default_rng(seed)
    groups = [
        np.flatnonzero((folds == fold) & (y == label))
        for fold in sorted(np.unique(folds))
        for label in (0, 1)
    ]
    if any(group.size < 2 for group in groups):
        raise ValueError("Every fold/class bootstrap stratum must contain at least two rows")

    draws = {name: np.empty(replicates, dtype=np.float64) for name in candidates}
    for b in range(replicates):
        sampled = np.concatenate([
            rng.choice(group, size=group.size, replace=True) for group in groups
        ])
        y_sample = y[sampled]
        reference_sample = reference[sampled]
        reference_auc = roc_auc_score(y_sample, reference_sample)
        for name, prediction in candidates.items():
            draws[name][b] = roc_auc_score(
                y_sample, prediction[sampled]
            ) - reference_auc

    result = {}
    for name, values in draws.items():
        result[name] = {
            "replicates": replicates,
            "seed": seed,
            "ci_95_percentile": [
                float(np.quantile(values, 0.025)),
                float(np.quantile(values, 0.975)),
            ],
            "probability_delta_positive": float(np.mean(values > 0)),
            "bootstrap_delta_median": float(np.median(values)),
            "resampling": "paired; stratified within frozen fold x TARGET class",
            "scope": "conditional on existing fold-trained models; not retraining uncertainty",
        }
    return result


def paired_loss_summary(
    y: np.ndarray, reference: np.ndarray, candidate: np.ndarray, kind: str,
) -> dict:
    """Paired row-level loss difference; negative means candidate is better."""
    eps = 1e-15
    ref = np.clip(reference, eps, 1.0 - eps)
    cand = np.clip(candidate, eps, 1.0 - eps)
    if kind == "log_loss":
        ref_loss = -(y * np.log(ref) + (1 - y) * np.log1p(-ref))
        cand_loss = -(y * np.log(cand) + (1 - y) * np.log1p(-cand))
    elif kind == "brier":
        ref_loss = np.square(reference - y)
        cand_loss = np.square(candidate - y)
    else:
        raise ValueError(f"Unsupported paired loss: {kind}")
    difference = cand_loss - ref_loss
    mean = float(np.mean(difference))
    standard_error = float(np.std(difference, ddof=1) / np.sqrt(difference.size))
    return {
        "delta_candidate_minus_reference": mean,
        "standard_error": standard_error,
        "ci_95_normal": [
            mean - Z_975 * standard_error,
            mean + Z_975 * standard_error,
        ],
        "fraction_rows_candidate_better": float(np.mean(difference < 0)),
        "interpretation": "negative delta favours candidate",
    }


def resolve_artifact_path(value: str) -> Path:
    return Path(value.replace("\\", "/"))


def load_report(
    path: Path, expected_candidates: tuple[str, ...], expected_oof_sha256: str,
) -> tuple[dict, pl.DataFrame]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing P4 summary: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("status") != "GPU_MODEL_EXPERIMENTS_COMPLETE_PENDING_REVIEW":
        raise ValueError(f"Unexpected P4 status in {path}")
    if report.get("reference_sha256") != P3C_SHA256 or report.get("control") != BASELINE:
        raise ValueError(f"P4 lineage/control mismatch in {path}")
    if report.get("git_commit") != P4_CODE_COMMIT:
        raise ValueError(f"P4 code commit differs from the reviewed run in {path}")
    if report.get("oof_sha256") != expected_oof_sha256:
        raise ValueError(f"Unexpected frozen P4 OOF fingerprint in {path}")
    if report.get("holdout_evaluated") is not False:
        raise ValueError(f"Holdout must remain untouched: {path}")
    if report.get("test_predictions_generated") is not False:
        raise ValueError(f"Test predictions must not exist: {path}")

    observed = {item["experiment"] for item in report.get("summary", [])}
    if observed != set(expected_candidates):
        raise ValueError(f"Expected {expected_candidates}, found {sorted(observed)} in {path}")
    oof_path = resolve_artifact_path(report["oof_path"])
    if not oof_path.is_file():
        raise FileNotFoundError(f"Missing OOF artifact referenced by {path}: {oof_path}")
    if sha256_file(oof_path) != report["oof_sha256"]:
        raise ValueError(f"OOF checksum mismatch: {oof_path}")
    return report, pl.read_parquet(oof_path).sort("SK_ID_CURR")


def check_summary_metrics(report: dict, experiment: str, observed: dict) -> None:
    expected = next(
        row for row in report["summary"] if row["experiment"] == experiment
    )
    if expected.get("features") != 289:
        raise ValueError(f"{experiment} feature count differs from frozen E015 representation")
    for metric in METRIC_KEYS:
        if not np.isclose(
            observed[metric], expected[metric],
            rtol=0, atol=METRIC_RECONCILIATION_ATOL,
        ):
            raise ValueError(
                f"{experiment} {metric} does not reconcile with its P4 summary"
            )


def check_fold_metrics(report: dict, experiment: str, observed: list[dict]) -> None:
    expected_rows = {
        int(row["fold"]): row
        for row in report["fold_results"]
        if row["experiment"] == experiment
    }
    if set(expected_rows) != {0, 1, 2, 3, 4}:
        raise ValueError(f"{experiment}: P4 report does not contain exactly five folds")
    for row in observed:
        expected = expected_rows[row["fold"]]
        for metric in METRIC_KEYS:
            if not np.isclose(
                row["candidate"][metric], expected[metric], rtol=0, atol=METRIC_RECONCILIATION_ATOL,
            ):
                raise ValueError(f"{experiment} fold {row['fold']} {metric} mismatch")


def historical_fold_metric_rows(
    y: np.ndarray,
    folds: np.ndarray,
    prediction: np.ndarray,
    experiment: str,
) -> list[dict]:
    """Reproduce P4 fold metrics using the model's original prediction dtype."""
    if experiment not in HISTORICAL_FOLD_DTYPES:
        raise ValueError(f"No frozen historical prediction dtype for {experiment}")
    if y.ndim != 1 or folds.ndim != 1 or prediction.ndim != 1:
        raise ValueError("Historical fold replay requires one-dimensional arrays")
    if not (y.size == folds.size == prediction.size):
        raise ValueError("Historical fold replay arrays have different lengths")

    dtype = np.dtype(HISTORICAL_FOLD_DTYPES[experiment])
    rows = []
    for fold in sorted(np.unique(folds)):
        mask = folds == fold
        historical_prediction = prediction[mask].astype(dtype, copy=False)
        rows.append({
            "fold": int(fold),
            "candidate": metrics(y[mask], historical_prediction),
        })
    return rows


def build_markdown(result: dict) -> str:
    lines = [
        "# P4.1 — Paired OOF Model Adjudication",
        "",
        f"- Run: {result['run_id']}",
        f"- Validation: {result['validation_version']}",
        f"- Population: {result['population']['rows']:,} development rows; "
        f"{result['population']['positive']:,} positives",
        "- Scope: within-labelled-distribution OOF only; no holdout or test evaluation",
        "",
        "## Pooled OOF comparison",
        "",
        "| Model | ROC-AUC | Δ AUC | AP | Δ AP | Log Loss | Δ Log Loss | Brier | Δ Brier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    baseline = result["baseline"]["metrics"]
    lines.append(
        f"| {BASELINE} (reference) | {baseline['roc_auc']:.6f} | — | "
        f"{baseline['average_precision']:.6f} | — | {baseline['log_loss']:.6f} | — | "
        f"{baseline['brier']:.6f} | — |"
    )
    for name, item in result["candidates"].items():
        m, d = item["metrics"], item["delta_vs_reference"]
        lines.append(
            f"| {name} | {m['roc_auc']:.6f} | {d['roc_auc']:+.6f} | "
            f"{m['average_precision']:.6f} | {d['average_precision']:+.6f} | "
            f"{m['log_loss']:.6f} | {d['log_loss']:+.6f} | "
            f"{m['brier']:.6f} | {d['brier']:+.6f} |"
        )
    lines.extend([
        "",
        "## Paired AUC uncertainty",
        "",
        (
            "| Candidate | DeLong 95% CI | DeLong p | Holm p | "
            "Fold×class bootstrap 95% CI | Positive AUC folds |"
        ),
        "|---|---:|---:|---:|---:|---:|",
    ])
    for name, item in result["candidates"].items():
        ci = item["delong"]["ci_95"]
        boot = item["bootstrap_auc"]["ci_95_percentile"]
        lines.append(
            f"| {name} | [{ci[0]:+.6f}, {ci[1]:+.6f}] | "
            f"{item['delong']['p_value_two_sided']:.4g} | "
            f"{item['delong']['p_value_holm']:.4g} | "
            f"[{boot[0]:+.6f}, {boot[1]:+.6f}] | "
            f"{item['fold_stability']['positive_auc_folds']}/5 |"
        )
    lines.extend([
        "",
        "## Interpretation constraints",
        "",
        "- DeLong and bootstrap uncertainty are conditional on the saved OOF predictions. "
        "They do not include variability from retraining the five fold models.",
        "- Bootstrap resampling preserves each frozen fold × TARGET-class stratum and uses "
        "the same sampled rows for every candidate.",
        "- Holm adjustment covers the three pre-specified comparisons against E015.",
        "- Fold-level consistency, AP, Log Loss, Brier, and prediction similarity are "
        "reported alongside AUC; no metric alone automatically promotes a model.",
        "- P4.1 does not fit models, select blend weights, calibrate probabilities, inspect "
        "the locked holdout, generate test predictions, or query the leaderboard.",
        "",
        "## Provisional disposition",
        "",
        "Keep E015 as the reference Champion pending review. Treat E020 as the primary "
        "LightGBM GPU Challenger until paired uncertainty and fold stability are reviewed. "
        "E018 and E019 remain model-family comparisons; no candidate is automatically "
        "promoted by this script.",
        "",
    ])
    return "\n".join(lines)


def run(args: argparse.Namespace) -> dict:
    audit = Path(args.audit_dir)
    p3c_path = audit / "p3c_temporal_summary.json"
    if sha256_file(p3c_path) != P3C_SHA256:
        raise ValueError("P3C summary differs from the frozen reviewed reference")
    p3c = json.loads(p3c_path.read_text(encoding="utf-8"))
    p3c_oof_path = resolve_artifact_path(p3c["oof_path"])
    if sha256_file(p3c_oof_path) != p3c["oof_sha256"]:
        raise ValueError("P3C OOF checksum mismatch")
    if p3c["oof_sha256"] != "e50fcd10358d519e2804c840a265b20cb55efacdef0cd7cf39e67954f1210a07":
        raise ValueError("Unexpected E015 reference OOF fingerprint")

    p2 = verify_reference(
        Path(args.data_dir), Path(args.manifest),
        Path(args.p2_report), Path(args.freeze_dir),
    )
    if p2["freeze"] != p3c["freeze"]:
        raise ValueError("P2 and P3C frozen validation metadata differ")

    p4_catxgb_path = Path(args.p4_catxgb_report)
    p4_lgbm_path = Path(args.p4_lgbm_report)
    catxgb_report, catxgb_oof = load_report(
        p4_catxgb_path, CATXGB_CANDIDATES, P4_CATXGB_OOF_SHA256,
    )
    lgbm_report, lgbm_oof = load_report(
        p4_lgbm_path, LGBM_CANDIDATES, P4_LGBM_OOF_SHA256,
    )
    for report in (catxgb_report, lgbm_report):
        if report.get("freeze") != p3c.get("freeze"):
            raise ValueError("P4 and P3C validation freeze metadata differ")
        if report.get("control_oof_sha256") != p3c["oof_sha256"]:
            raise ValueError("P4 control OOF lineage differs from P3C")

    freeze_dir = Path(args.freeze_dir)
    fold_path = freeze_dir / "fold_assignments.parquet"
    expected_fold_hash = p3c["freeze"]["hashes"]["fold_assignments.parquet"]
    if sha256_file(fold_path) != expected_fold_hash:
        raise ValueError("Frozen fold-assignment checksum mismatch")
    assignments = pl.read_parquet(fold_path).sort("SK_ID_CURR")
    if assignments.height != 246008 or assignments["fold"].null_count():
        raise ValueError("Unexpected frozen development fold assignments")

    labels = (
        scan(Path(args.data_dir), "application_train.csv")
        .select("SK_ID_CURR", "TARGET")
        .join(assignments.lazy(), on="SK_ID_CURR", how="inner")
        .sort("SK_ID_CURR")
        .collect(engine="streaming")
    )
    if labels.height != 246008 or int(labels["TARGET"].sum()) != 19860:
        raise ValueError("Development population or positive count changed")
    if set(labels["TARGET"].unique().to_list()) != {0, 1}:
        raise ValueError("Unexpected target labels")
    ids = labels["SK_ID_CURR"]
    folds = labels["fold"].to_numpy().astype(np.int8)
    y = labels["TARGET"].to_numpy().astype(np.int8)
    if not np.array_equal(ids.to_numpy(), assignments["SK_ID_CURR"].to_numpy()):
        raise ValueError("Target-to-fold alignment mismatch")

    p3c_oof = pl.read_parquet(p3c_oof_path).sort("SK_ID_CURR")
    for name, frame in (("P4 CatBoost/XGBoost", catxgb_oof), ("P4 LightGBM", lgbm_oof)):
        if frame.height != len(y):
            raise ValueError(f"{name}: OOF population mismatch")
        if not np.array_equal(frame["SK_ID_CURR"].to_numpy(), ids.to_numpy()):
            raise ValueError(f"{name}: OOF applicant IDs do not match frozen development IDs")
        if not np.array_equal(frame["fold"].to_numpy().astype(np.int8), folds):
            raise ValueError(f"{name}: OOF fold assignments changed")
        if BASELINE not in frame.columns:
            raise ValueError(f"{name}: missing E015 reference column")

    if not np.array_equal(p3c_oof["SK_ID_CURR"].to_numpy(), ids.to_numpy()):
        raise ValueError("P3C OOF IDs do not match development population")
    if not np.array_equal(p3c_oof["fold"].to_numpy().astype(np.int8), folds):
        raise ValueError("P3C OOF folds do not match frozen assignments")
    reference = p3c_oof[BASELINE].to_numpy().astype(np.float64, copy=False)
    validate_probabilities(reference, BASELINE)
    for name, frame in (("P4 CatBoost/XGBoost", catxgb_oof), ("P4 LightGBM", lgbm_oof)):
        if not np.array_equal(frame[BASELINE].to_numpy(), reference):
            raise ValueError(f"{name}: E015 control predictions differ from P3C")

    candidates = {
        "E018_catboost_gpu": catxgb_oof["E018_catboost_gpu"].to_numpy().astype(
            np.float64, copy=False,
        ),
        "E019_xgboost_gpu": catxgb_oof["E019_xgboost_gpu"].to_numpy().astype(
            np.float64, copy=False,
        ),
        "E020_lightgbm_gpu": lgbm_oof["E020_lightgbm_gpu"].to_numpy().astype(
            np.float64, copy=False,
        ),
    }
    for name, prediction in candidates.items():
        validate_probabilities(prediction, name)

    baseline_metrics = metrics(y, reference)
    for report in (catxgb_report, lgbm_report):
        for metric in METRIC_KEYS:
            if not np.isclose(
                baseline_metrics[metric], report["control_metrics_recomputed"][metric],
                rtol=0, atol=METRIC_RECONCILIATION_ATOL,
            ):
                raise ValueError(f"P4 E015 control {metric} does not reconcile")
    p3c_baseline = next(row for row in p3c["summary"] if row["experiment"] == BASELINE)
    for metric in METRIC_KEYS:
        if not np.isclose(
            baseline_metrics[metric], p3c_baseline[metric],
            rtol=0, atol=METRIC_RECONCILIATION_ATOL,
        ):
            raise ValueError(f"E015 {metric} does not reconcile with P3C summary")
    check_summary_metrics(
        catxgb_report, "E018_catboost_gpu", metrics(y, candidates["E018_catboost_gpu"]),
    )
    check_summary_metrics(
        catxgb_report, "E019_xgboost_gpu", metrics(y, candidates["E019_xgboost_gpu"]),
    )
    check_summary_metrics(
        lgbm_report, "E020_lightgbm_gpu", metrics(y, candidates["E020_lightgbm_gpu"]),
    )

    bootstrap = paired_bootstrap_auc_deltas(
        y, folds, reference, candidates,
        replicates=args.bootstrap_replicates, seed=args.seed,
    )
    reports_by_candidate = {
        "E018_catboost_gpu": catxgb_report,
        "E019_xgboost_gpu": catxgb_report,
        "E020_lightgbm_gpu": lgbm_report,
    }
    p_values = {}
    comparisons = {}
    for name, prediction in candidates.items():
        candidate_metrics = metrics(y, prediction)
        deltas = {
            metric: candidate_metrics[metric] - baseline_metrics[metric]
            for metric in METRIC_KEYS
        }
        delong = delong_auc_difference(y, reference, prediction)
        p_values[name] = delong["p_value_two_sided"]
        fold_rows = []
        fold_auc_deltas = []
        for fold in sorted(np.unique(folds)):
            mask = folds == fold
            ref_fold = metrics(y[mask], reference[mask].astype(np.float64, copy=False))
            # Canonical fold metrics use float64 for every candidate so model comparisons
            # share one numerical evaluation contract.
            cand_fold = metrics(y[mask], prediction[mask].astype(np.float64, copy=False))
            delta_fold = {
                metric: cand_fold[metric] - ref_fold[metric] for metric in METRIC_KEYS
            }
            fold_auc_deltas.append(delta_fold["roc_auc"])
            fold_rows.append({
                "fold": int(fold),
                "rows": int(mask.sum()),
                "positive": int(y[mask].sum()),
                "reference": ref_fold,
                "candidate": cand_fold,
                "delta_candidate_minus_reference": delta_fold,
            })
        # Historical reconciliation is a separate track: P4 computed fold metrics
        # before assigning predictions into its float64 OOF storage array.
        historical_rows = historical_fold_metric_rows(y, folds, prediction, name)
        check_fold_metrics(reports_by_candidate[name], name, historical_rows)
        pearson = float(np.corrcoef(reference, prediction)[0, 1])
        spearman_value = float(spearmanr(reference, prediction).statistic)
        comparisons[name] = {
            "metrics": candidate_metrics,
            "delta_vs_reference": deltas,
            "historical_fold_reconciliation": {
                "status": "EXACT_MATCH",
                "prediction_dtype": HISTORICAL_FOLD_DTYPES[name],
                "absolute_tolerance": METRIC_RECONCILIATION_ATOL,
                "basis": (
                    "Exact replay of all five saved P4 fold metrics across ROC-AUC, "
                    "average precision, Log Loss and Brier using the original model "
                    "prediction dtype."
                ),
            },
            "canonical_analysis": {
                "prediction_dtype": CANONICAL_ANALYSIS_DTYPE,
                "scope": "pooled and fold-level comparative metrics and paired statistics",
            },
            "delong": delong,
            "bootstrap_auc": bootstrap[name],
            "paired_log_loss": paired_loss_summary(y, reference, prediction, "log_loss"),
            "paired_brier": paired_loss_summary(y, reference, prediction, "brier"),
            "prediction_similarity": {
                "pearson": pearson,
                "spearman": spearman_value,
                "mean_absolute_probability_difference": float(
                    np.mean(np.abs(prediction - reference))
                ),
                "median_absolute_probability_difference": float(
                    np.median(np.abs(prediction - reference))
                ),
                "p95_absolute_probability_difference": float(
                    np.quantile(np.abs(prediction - reference), 0.95)
                ),
            },
            "fold_stability": {
                "positive_auc_folds": int(sum(value > 0 for value in fold_auc_deltas)),
                "mean_fold_auc_delta": float(np.mean(fold_auc_deltas)),
                "sd_fold_auc_delta": float(np.std(fold_auc_deltas, ddof=1)),
                "fold_results": fold_rows,
            },
        }
    adjusted = holm_adjust(p_values)
    for name in comparisons:
        comparisons[name]["delong"]["p_value_holm"] = adjusted[name]

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    return {
        "status": "PAIRED_OOF_ADJUDICATION_COMPLETE_PENDING_REVIEW",
        "run_id": run_id,
        "validation_version": p3c["freeze"]["version"],
        "data_version": p3c["freeze"]["data_version"],
        "scope": "within-labelled-distribution; conditional on frozen fold-trained OOF models",
        "population": {
            "rows": int(len(y)),
            "positive": int(y.sum()),
            "negative": int((y == 0).sum()),
            "folds": [
                {
                    "fold": int(k),
                    "rows": int((folds == k).sum()),
                    "positive": int(((folds == k) & (y == 1)).sum()),
                }
                for k in sorted(np.unique(folds))
            ],
        },
        "inputs": {
            "p3c_summary": str(p3c_path),
            "p3c_summary_sha256": sha256_file(p3c_path),
            "p3c_oof": str(p3c_oof_path),
            "p3c_oof_sha256": p3c["oof_sha256"],
            "p4_catxgb_summary": str(p4_catxgb_path),
            "p4_catxgb_summary_sha256": sha256_file(p4_catxgb_path),
            "p4_catxgb_oof": catxgb_report["oof_path"],
            "p4_catxgb_oof_sha256": catxgb_report["oof_sha256"],
            "p4_lgbm_summary": str(p4_lgbm_path),
            "p4_lgbm_summary_sha256": sha256_file(p4_lgbm_path),
            "p4_lgbm_oof": lgbm_report["oof_path"],
            "p4_lgbm_oof_sha256": lgbm_report["oof_sha256"],
            "fold_assignments_sha256": sha256_file(fold_path),
        },
        "baseline": {"experiment": BASELINE, "metrics": baseline_metrics},
        "bootstrap": {
            "replicates": args.bootstrap_replicates,
            "seed": args.seed,
            "resampling": "paired; stratified within fold x TARGET class",
        },
        "multiple_comparison_correction": "Holm across E018, E019 and E020 vs E015",
        "numeric_precision_policy": {
            "historical_fold_metric_replay": HISTORICAL_FOLD_DTYPES,
            "canonical_statistical_analysis_dtype": CANONICAL_ANALYSIS_DTYPE,
            "metric_reconciliation_absolute_tolerance": METRIC_RECONCILIATION_ATOL,
            "pooled_metric_basis": (
                "P4 pooled summaries are recomputed from the float64 OOF storage arrays; "
                "P4 fold_results are recomputed from the original model prediction dtype."
            ),
        },
        "candidates": comparisons,
        "restrictions": [
            "No holdout labels were read or evaluated.",
            "No application_test predictions were generated.",
            "No models were fitted in P4.1.",
            (
                "OOF uncertainty is conditional on the saved fold-trained models and "
                "excludes retraining variability."
            ),
            (
                "Random stratified CV estimates within-labelled-distribution performance, "
                "not test-domain performance."
            ),
            (
                "No candidate is automatically promoted; inspect effect size, uncertainty, "
                "fold stability and secondary metrics."
            ),
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.local.yaml"))
    parser.add_argument(
        "--p2-report", type=Path, default=Path("reports/audits/p2_baseline_summary.json"),
    )
    parser.add_argument("--freeze-dir", type=Path, default=Path("artifacts/validation"))
    parser.add_argument("--audit-dir", type=Path, default=Path("reports/audits"))
    parser.add_argument(
        "--p4-catxgb-report", type=Path,
        default=Path("reports/audits/p4_gpu_summary.json"),
    )
    parser.add_argument(
        "--p4-lgbm-report", type=Path,
        default=Path("reports/audits/p4_gpu_lightgbm_summary.json"),
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.bootstrap_replicates < 100:
        parser.error("--bootstrap-replicates must be at least 100")

    result = run(args)
    audit = Path(args.audit_dir)
    run_id = result["run_id"]
    run_dir = Path("artifacts/experiments") / f"P4.1-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    json_path = audit / f"p4_1_paired_adjudication_{run_id}.json"
    markdown_path = audit / f"P4_1_MODEL_ADJUDICATION_{run_id}.md"
    payload = json.dumps(result, indent=2, allow_nan=False)
    json_path.write_text(payload, encoding="utf-8")
    markdown_path.write_text(build_markdown(result), encoding="utf-8")
    (run_dir / "run.json").write_text(payload, encoding="utf-8")
    print(f"P4.1 status: {result['status']}")
    print(f"Aggregate JSON: {json_path}")
    print(f"Review report: {markdown_path}")
    print("No row-level OOF, holdout or test predictions were exported.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
