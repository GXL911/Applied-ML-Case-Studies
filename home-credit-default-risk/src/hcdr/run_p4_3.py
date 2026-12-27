"""P4.3: fixed-weight ensemble sensitivity and P5 candidate screening.

No weights are fitted or selected in this stage. The predeclared blend grid is
descriptive and exploratory; any shortlisted blend must be evaluated under the
locked holdout protocol in P5.
"""
from __future__ import annotations

import json

import numpy as np

from hcdr.data_audit import sha256_file
from hcdr.run_p2 import metrics
from hcdr.run_p4_2 import BASELINE, CANDIDATES, load_development_inputs

DEFAULT_CANDIDATE_WEIGHTS = (0.10, 0.25, 0.50)
METRIC_DIRECTIONS = {
    "roc_auc": "higher",
    "average_precision": "higher",
    "log_loss": "lower",
    "brier": "lower",
}


def validate_blend_inputs(
    y: np.ndarray,
    folds: np.ndarray,
    predictions: dict[str, np.ndarray],
) -> None:
    if y.ndim != 1 or folds.ndim != 1 or y.size != folds.size:
        raise ValueError("Labels and folds must be aligned one-dimensional arrays")
    if set(np.unique(y).tolist()) != {0, 1}:
        raise ValueError("Both binary classes are required")
    if set(np.unique(folds).tolist()) != {0, 1, 2, 3, 4}:
        raise ValueError("Expected the five frozen development folds")
    required = {BASELINE, *CANDIDATES}
    if set(predictions) != required:
        raise ValueError("Prediction inventory differs from the frozen P4 candidates")
    for name, values in predictions.items():
        if values.ndim != 1 or values.size != y.size:
            raise ValueError(f"{name}: prediction shape does not match labels")
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError(f"{name}: invalid probability predictions")


def _metric_deltas(candidate: dict, reference: dict) -> dict:
    return {key: float(candidate[key] - reference[key]) for key in METRIC_DIRECTIONS}


def _improvement_counts(fold_rows: list[dict]) -> dict:
    counts = {}
    for metric, direction in METRIC_DIRECTIONS.items():
        if direction == "higher":
            counts[metric] = sum(row["delta_vs_E015"][metric] > 0 for row in fold_rows)
        else:
            counts[metric] = sum(row["delta_vs_E015"][metric] < 0 for row in fold_rows)
    return counts


def p5_screen_pass(blend: dict) -> bool:
    """Conservative shortlist screen; not a significance test or model selection."""
    delta = blend["delta_vs_E015"]
    improved = blend["fold_improvement_counts"]
    return bool(
        delta["log_loss"] < 0
        and delta["brier"] < 0
        and improved["roc_auc"] >= 3
        and improved["log_loss"] >= 3
    )


def fixed_weight_sensitivity(
    y: np.ndarray,
    folds: np.ndarray,
    predictions: dict[str, np.ndarray],
    weights: tuple[float, ...] = DEFAULT_CANDIDATE_WEIGHTS,
) -> dict:
    """Evaluate predeclared convex blends without optimizing any weight."""
    validate_blend_inputs(y, folds, predictions)
    if not weights or len(set(weights)) != len(weights):
        raise ValueError("Blend weights must be non-empty and unique")
    if any(not np.isfinite(weight) or weight < 0 or weight > 1 for weight in weights):
        raise ValueError("Candidate weights must lie in [0, 1]")

    baseline_prediction = predictions[BASELINE]
    baseline_metrics = metrics(y, baseline_prediction)
    results = {}

    for candidate_name in CANDIDATES:
        candidate_prediction = predictions[candidate_name]
        candidate_rows = []
        for candidate_weight in weights:
            blended = (
                (1.0 - candidate_weight) * baseline_prediction
                + candidate_weight * candidate_prediction
            )
            if not np.isfinite(blended).all() or ((blended < 0) | (blended > 1)).any():
                raise ValueError("Convex blend generated invalid probabilities")

            pooled = metrics(y, blended)
            fold_rows = []
            for fold in sorted(np.unique(folds).tolist()):
                mask = folds == fold
                fold_metrics = metrics(y[mask], blended[mask])
                reference_fold_metrics = metrics(y[mask], baseline_prediction[mask])
                fold_rows.append({
                    "fold": int(fold),
                    "rows": int(mask.sum()),
                    "positive": int(y[mask].sum()),
                    "metrics": fold_metrics,
                    "delta_vs_E015": _metric_deltas(fold_metrics, reference_fold_metrics),
                })

            item = {
                "candidate": candidate_name,
                "candidate_weight": float(candidate_weight),
                "E015_weight": float(1.0 - candidate_weight),
                "pooled_metrics": pooled,
                "delta_vs_E015": _metric_deltas(pooled, baseline_metrics),
                "fold_results": fold_rows,
                "fold_improvement_counts": _improvement_counts(fold_rows),
            }
            item["p5_screen_pass"] = p5_screen_pass(item)
            candidate_rows.append(item)
        results[candidate_name] = candidate_rows

    return {
        "method": "fixed convex probability blends; no fitted or optimized weights",
        "candidate_weight_grid": [float(weight) for weight in weights],
        "weight_semantics": "candidate contribution; E015 contribution is 1 minus candidate weight",
        "reference_metrics": baseline_metrics,
        "candidate_blends": results,
        "p5_screen_policy": (
            "Shortlist only if pooled Log Loss and Brier both improve and at least "
            "3/5 folds improve in both ROC-AUC and Log Loss. This is a transparent "
            "screening heuristic, not an inferential test or final model selection."
        ),
    }


def candidate_evidence(p4_1: dict, p4_2: dict) -> dict:
    """Join the paired adjudication and complementarity evidence by candidate."""
    groups = p4_2["subgroup_analysis"]["included_groups"]
    output = {}
    for name in CANDIDATES:
        first = p4_1["candidates"][name]
        second = p4_2["models_vs_E015"][name]
        top5 = next(
            row for row in second["prediction_similarity"]["top_k_risk_overlap"]
            if np.isclose(row["fraction"], 0.05)
        )
        tail5 = next(
            row for row in second["high_log_loss_tail"]
            if np.isclose(row["fraction"], 0.05)
        )
        subgroup_directions = {
            "groups_with_higher_auc": 0,
            "groups_with_lower_log_loss": 0,
            "groups_with_lower_brier": 0,
            "groups_evaluated": len(groups),
        }
        for group in groups:
            delta = group["candidates"][name]["delta_vs_E015"]
            subgroup_directions["groups_with_higher_auc"] += int(delta["roc_auc"] > 0)
            subgroup_directions["groups_with_lower_log_loss"] += int(delta["log_loss"] < 0)
            subgroup_directions["groups_with_lower_brier"] += int(delta["brier"] < 0)

        conditional = second["prediction_similarity"]["class_conditional"]
        calibration = second["calibration"]
        output[name] = {
            "p4_1": {
                "delta_vs_E015": first["delta_vs_reference"],
                "delong_ci_95": first["delong"]["ci_95"],
                "delong_p_holm": first["delong"]["p_value_holm"],
                "bootstrap_ci_95": first["bootstrap_auc"]["ci_95_percentile"],
                "bootstrap_positive_fraction": first["bootstrap_auc"]["probability_delta_positive"],
                "positive_auc_folds": first["fold_stability"]["positive_auc_folds"],
            },
            "p4_2": {
                "pearson": second["prediction_similarity"]["pearson"],
                "spearman": second["prediction_similarity"]["spearman"],
                "top_5_percent_jaccard": top5["jaccard"],
                "paired_log_loss_delta": second["paired_log_loss"][
                    "delta_candidate_minus_reference"
                ],
                "paired_brier_delta": second["paired_brier"][
                    "delta_candidate_minus_reference"
                ],
                "reference_worst_5_percent_log_loss_rescue_fraction": (
                    tail5["reference_tail_rescue_fraction"]
                ),
                "reference_worst_5_percent_mean_log_loss": {
                    "E015": tail5["reference_tail_mean_loss_reference"],
                    "candidate": tail5["reference_tail_mean_loss_candidate"],
                },
                "candidate_new_worst_5_percent_rows": tail5["candidate_new_tail_rows"],
                "class_conditional_similarity": {
                    label: {
                        "pearson": conditional[label]["pearson"],
                        "spearman": conditional[label]["spearman"],
                    }
                    for label in ("0", "1")
                },
                "calibration": {
                    "E015_ece": calibration["reference"]["expected_calibration_error"],
                    "candidate_ece": calibration["candidate"]["expected_calibration_error"],
                    "delta_ece_candidate_minus_E015": (
                        calibration["candidate"]["expected_calibration_error"]
                        - calibration["reference"]["expected_calibration_error"]
                    ),
                    "E015_calibration_in_large": calibration["reference"][
                        "calibration_in_large_prediction_minus_observed"
                    ],
                    "candidate_calibration_in_large": calibration["candidate"][
                        "calibration_in_large_prediction_minus_observed"
                    ],
                },
                "subgroup_directions": subgroup_directions,
            },
        }
    return output


def build_markdown(result: dict) -> str:
    lines = [
        "# P4.3 — Ensemble Feasibility & Fixed-Weight Sensitivity",
        "",
        f"- Run: {result['run_id']}",
        f"- P4.1 source run: {result['p4_1_run_id']}",
        f"- P4.2 source run: {result['p4_2_run_id']}",
        f"- Population: {result['population']['rows']:,} development OOF rows; "
        f"{result['population']['positive']:,} positives",
        "- Scope: frozen development OOF only; no model fitting, holdout or test evaluation",
        "",
        "## Candidate evidence",
        "",
        "| Model | Δ AUC | Holm p | Pearson | Top 5% Jaccard | Worst 5% rescue |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, item in result["candidate_evidence"].items():
        first, second = item["p4_1"], item["p4_2"]
        lines.append(
            f"| {name} | {first['delta_vs_E015']['roc_auc']:+.6f} | "
            f"{first['delong_p_holm']:.6g} | {second['pearson']:.4f} | "
            f"{second['top_5_percent_jaccard']:.4f} | "
            f"{second['reference_worst_5_percent_log_loss_rescue_fraction']:.2%} |"
        )

    lines.extend([
        "",
        "## Fixed-weight blend sensitivity",
        "",
        (
            "| Candidate | Candidate weight | Δ AUC | Δ AP | Δ Log Loss | Δ Brier | "
            "AUC folds improved | Log Loss folds improved | P5 screen |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for name, rows in result["blend_sensitivity"]["candidate_blends"].items():
        for item in rows:
            delta = item["delta_vs_E015"]
            counts = item["fold_improvement_counts"]
            lines.append(
                f"| {name} | {item['candidate_weight']:.0%} | "
                f"{delta['roc_auc']:+.6f} | {delta['average_precision']:+.6f} | "
                f"{delta['log_loss']:+.6f} | {delta['brier']:+.6f} | "
                f"{counts['roc_auc']}/5 | {counts['log_loss']}/5 | "
                f"{'PASS' if item['p5_screen_pass'] else '—'} |"
            )

    lines.extend([
        "",
        "## P5 ensemble shortlist",
        "",
    ])
    if result["p5_screen_candidates"]:
        for item in result["p5_screen_candidates"]:
            lines.append(
                f"- {item['candidate']} with candidate weight "
                f"{item['candidate_weight']:.0%} (E015 weight {item['E015_weight']:.0%})."
            )
    else:
        lines.append("- No fixed-weight blend passed the predeclared P5 screening heuristic.")

    lines.extend([
        "",
        "## Decision",
        "",
        "- E015_recent remains the P4 Champion; no candidate is automatically promoted.",
        "- No blend weight is selected in P4.3.",
        "- The fixed-weight grid is a sensitivity analysis, not an unbiased performance estimate.",
        "- Any shortlisted blend must be frozen before the locked holdout is opened in P5.",
        "- Do not tune blend weights against the locked holdout.",
        "",
        "## Limitations",
        "",
        "- Results are conditional on the existing fold-trained OOF predictions.",
        "- The fixed-weight grid was inspected on development OOF and is exploratory.",
        "- The P5 screen is a predeclared heuristic, not a significance test.",
        "- No retraining variability, locked-holdout performance or "
        "official-test performance is estimated.",
        "",
    ])
    return "\n".join(lines)


def run(args, p4_2_result: dict, loaded_inputs=None) -> dict:
    p4_1_path = args.p4_1_json
    p4_1 = json.loads(p4_1_path.read_text(encoding="utf-8"))
    if p4_2_result.get("status") != "ERROR_COMPLEMENTARITY_DIAGNOSTICS_COMPLETE_PENDING_REVIEW":
        raise ValueError("P4.2 did not complete successfully")
    if p4_2_result.get("p4_1_run_id") != p4_1.get("run_id"):
        raise ValueError("P4.2 was not generated from the selected P4.1 report")
    integrity = p4_2_result.get("input_integrity", {})
    required_integrity = (
        "id_unique", "id_sets_identical", "folds_identical",
        "e015_control_predictions_exact", "target_join_exact", "p4_1_metrics_reconciled",
    )
    if not all(integrity.get(key) is True for key in required_integrity):
        raise ValueError("P4.2 input-integrity gate is incomplete")

    p4_2_path = args.audit_dir / f"p4_2_error_complementarity_{p4_2_result['run_id']}.json"
    if not p4_2_path.is_file():
        raise FileNotFoundError(f"P4.2 aggregate JSON not found: {p4_2_path}")

    if loaded_inputs is None:
        report, y, folds, ids, predictions, _ = load_development_inputs(
            p4_1_path, args.data_dir, args.freeze_dir,
        )
    else:
        report, y, folds, ids, predictions, _ = loaded_inputs
    if report["run_id"] != p4_1["run_id"]:
        raise ValueError("P4.1 report changed during P4 finalization")

    sensitivity = fixed_weight_sensitivity(y, folds, predictions)
    shortlist = [
        {
            "candidate": name,
            "candidate_weight": item["candidate_weight"],
            "E015_weight": item["E015_weight"],
            "delta_vs_E015": item["delta_vs_E015"],
            "fold_improvement_counts": item["fold_improvement_counts"],
        }
        for name, rows in sensitivity["candidate_blends"].items()
        for item in rows if item["p5_screen_pass"]
    ]

    run_id = p4_2_result["run_id"]
    result = {
        "status": "ENSEMBLE_FEASIBILITY_COMPLETE_PENDING_REVIEW",
        "run_id": run_id,
        "p4_1_run_id": p4_1["run_id"],
        "p4_2_run_id": p4_2_result["run_id"],
        "validation_version": p4_1["validation_version"],
        "data_version": p4_1["data_version"],
        "scope": "development OOF only; fixed-weight sensitivity; no final model selection",
        "population": {
            "rows": int(y.size),
            "positive": int(y.sum()),
            "negative": int((y == 0).sum()),
            "folds": [int(value) for value in sorted(np.unique(folds).tolist())],
        },
        "input_integrity": {
            "p4_1_report_sha256": sha256_file(p4_1_path),
            "p4_2_report_sha256": sha256_file(p4_2_path),
            "p3c_oof_sha256": p4_1["inputs"]["p3c_oof_sha256"],
            "p4_catxgb_oof_sha256": p4_1["inputs"]["p4_catxgb_oof_sha256"],
            "p4_lgbm_oof_sha256": p4_1["inputs"]["p4_lgbm_oof_sha256"],
            "fold_assignments_sha256": p4_1["inputs"]["fold_assignments_sha256"],
            "development_rows": int(ids.size),
            "target_positive": int(y.sum()),
            "target_and_fold_alignment_reverified": True,
        },
        "candidate_evidence": candidate_evidence(p4_1, p4_2_result),
        "blend_sensitivity": sensitivity,
        "p5_screen_candidates": shortlist,
        "decision": {
            "champion": BASELINE,
            "champion_retained": True,
            "blend_weights_selected": False,
            "holdout_opened": False,
            "p5_ensemble_shortlist_count": len(shortlist),
            "interpretation": (
                "P4.3 reports a predeclared fixed-weight sensitivity grid. The shortlist "
                "is exploratory and only determines which fixed blends may be considered "
                "for a separately frozen P5 evaluation. It does not promote a model."
            ),
        },
        "restrictions": [
            "No model was fitted or retrained.",
            "No blend weight was optimized or selected.",
            "No locked holdout IDs or labels were evaluated.",
            "No application_test rows or predictions were used.",
            "No calibration transform was fitted.",
            "No row-level predictions, customer IDs or labels were exported.",
            "All results are conditional on the saved fold-trained OOF models.",
        ],
    }

    args.audit_dir.mkdir(parents=True, exist_ok=True)
    run_dir = args.experiment_dir / f"P4.3-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    json_path = args.audit_dir / f"p4_3_ensemble_feasibility_{run_id}.json"
    markdown_path = args.audit_dir / f"P4_3_ENSEMBLE_FEASIBILITY_{run_id}.md"
    payload = json.dumps(result, indent=2, allow_nan=False)
    json_path.write_text(payload, encoding="utf-8")
    markdown_path.write_text(build_markdown(result), encoding="utf-8")
    (run_dir / "run.json").write_text(payload, encoding="utf-8")
    print(f"P4.3 status: {result['status']}")
    print(f"Aggregate JSON: {json_path}")
    print(f"Review report: {markdown_path}")
    print(f"P5 ensemble shortlist: {len(shortlist)} fixed blends")
    print("No blend weights selected; no holdout or test data used.")
    return result
