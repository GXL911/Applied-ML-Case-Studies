"""One-command P4 finalization: run P4.2 diagnostics and P4.3 feasibility.

P4.0 GPU model fits and P4.1 paired adjudication are frozen inputs and are not
rerun. This command performs no model training and does not open the holdout.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from hcdr.data_audit import sha256_file
from hcdr.run_p4_2 import load_development_inputs
from hcdr.run_p4_2 import run as run_p4_2
from hcdr.run_p4_3 import run as run_p4_3

REVIEWED_P4_1 = "p4_1_paired_adjudication_20261126T172125285024Z.json"
REVIEWED_P4_1_SHA256 = "10c36ce4996f2105d7f120629e7dc39ec1b4eb27624a95509f728fd08ca57ac8"


def select_p4_1_report(audit_dir: Path, explicit: Path | None = None) -> Path:
    path = explicit if explicit is not None else audit_dir / REVIEWED_P4_1
    if not path.is_file():
        raise FileNotFoundError(f"P4.1 report not found: {path}")
    if explicit is None and sha256_file(path) != REVIEWED_P4_1_SHA256:
        raise ValueError("Default P4.1 report differs from the reviewed artifact")
    return path


def build_final_markdown(result: dict) -> str:
    p4_3 = result["p4_3"]
    lines = [
        "# P4 — Final Research Adjudication",
        "",
        f"- Run: {result['run_id']}",
        f"- P4.1 source: {result['p4_1_run_id']}",
        f"- P4.2 status: {result['p4_2_status']}",
        f"- P4.3 status: {result['p4_3_status']}",
        f"- Development population: {result['population']['rows']:,} rows; "
        f"{result['population']['positive']:,} positives",
        "- Scope: development OOF only; no model retraining, locked holdout or test evaluation",
        "",
        "## Stage completion",
        "",
        "| Stage | Disposition |",
        "|---|---|",
        "| P4.0 GPU model experiments | Complete; historical OOF artifacts frozen |",
        "| P4.1 paired OOF adjudication | "
        f"{'Reviewed artifact' if result['p4_1_reviewed'] else 'Diagnostic input'} |",
        "| P4.2 error complementarity | Executed; aggregate diagnostics generated |",
        "| P4.3 ensemble feasibility | Executed; fixed-weight sensitivity generated |",
        "",
        "## Candidate dispositions",
        "",
        (
            "| Model | P4 role | Δ AUC | Holm p | Pearson | Top 5% Jaccard | "
            "Worst 5% rescue | Δ Log Loss | Δ Brier | Δ ECE |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in p4_3["candidate_evidence"].items():
        first, second = item["p4_1"], item["p4_2"]
        if name == "E018_catboost_gpu":
            role = "Diversity candidate"
        elif name == "E019_xgboost_gpu":
            role = "Negative control"
        else:
            role = "Same-family comparator"
        lines.append(
            f"| {name} | {role} | {first['delta_vs_E015']['roc_auc']:+.6f} | "
            f"{first['delong_p_holm']:.6g} | {second['pearson']:.4f} | "
            f"{second['top_5_percent_jaccard']:.4f} | "
            f"{second['reference_worst_5_percent_log_loss_rescue_fraction']:.2%} | "
            f"{second['paired_log_loss_delta']:+.6f} | "
            f"{second['paired_brier_delta']:+.6f} | "
            f"{second['calibration']['delta_ece_candidate_minus_E015']:+.6f} |"
        )

    lines.extend([
        "",
        "## Class-conditional prediction similarity",
        "",
        "| Model | TARGET=0 Pearson | TARGET=0 Spearman | TARGET=1 Pearson | TARGET=1 Spearman |",
        "|---|---:|---:|---:|---:|",
    ])
    for name, item in p4_3["candidate_evidence"].items():
        conditional = item["p4_2"]["class_conditional_similarity"]
        lines.append(
            f"| {name} | {conditional['0']['pearson']:.4f} | "
            f"{conditional['0']['spearman']:.4f} | "
            f"{conditional['1']['pearson']:.4f} | "
            f"{conditional['1']['spearman']:.4f} |"
        )

    lines.extend([
        "",
        "## Exploratory subgroup direction counts",
        "",
        "| Model | Groups evaluated | Higher AUC | Lower Log Loss | Lower Brier |",
        "|---|---:|---:|---:|---:|",
    ])
    for name, item in p4_3["candidate_evidence"].items():
        subgroup = item["p4_2"]["subgroup_directions"]
        lines.append(
            f"| {name} | {subgroup['groups_evaluated']} | "
            f"{subgroup['groups_with_higher_auc']} | "
            f"{subgroup['groups_with_lower_log_loss']} | "
            f"{subgroup['groups_with_lower_brier']} |"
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
    for name, rows in p4_3["blend_sensitivity"]["candidate_blends"].items():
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

    shortlist = p4_3["p5_screen_candidates"]
    lines.extend([
        "",
        "## Final P4 decision",
        "",
        "- **E015_recent remains the Champion.** This is a development-stage "
        "decision, not a locked-holdout confirmation.",
        "- E018 remains the principal heterogeneous-model diversity candidate.",
        "- E019 remains a negative control; no further standalone search "
        "is justified by P4.1.",
        "- E020 remains a same-family GPU comparator; no standalone promotion "
        "is supported by P4.1.",
        "- No ensemble weight is selected in P4.",
        f"- Fixed blends passing the P5 screening heuristic: {len(shortlist)}.",
        "",
        "### P5 handoff",
        "",
    ])
    if shortlist:
        for item in shortlist:
            lines.append(
                f"- Consider {item['candidate']} at candidate weight "
                f"{item['candidate_weight']:.0%} as an exploratory P5 candidate."
            )
        lines.append(
            "- Freeze the primary candidate and comparison protocol before opening "
            "the locked holdout. Do not use the holdout to search across weights."
        )
    else:
        lines.append(
            "- No fixed blend passed the predeclared screen. Carry E015 alone into P5 unless "
            "a separately justified experiment is registered before holdout access."
        )

    lines.extend([
        "",
        "## Reproducibility and restrictions",
        "",
        "- P4.1 is reused; it is not rerun.",
        "- P4.2 verifies OOF hashes, IDs, folds, E015 controls, TARGET join and P4.1 metrics.",
        "- P4.3 evaluates only fixed weights 10%, 25% and 50% candidate contribution.",
        "- The fixed-weight grid is exploratory and is not an unbiased performance "
        "estimate after inspecting multiple blends.",
        "- No GPU training, holdout evaluation, test prediction or calibration "
        "fitting occurs in this command.",
        "- Raw OOF files and row-level diagnostics remain local; only aggregate "
        "reports are exported.",
        "",
        "## P5 is the next stage",
        "",
        "P5 must freeze one primary candidate or a small predeclared shortlist, "
        "train the selected base pipelines on development data, generate predictions "
        "for the locked holdout, and evaluate it once. After that decision, refit the "
        "selected pipeline on all labelled training rows and generate the official test "
        "submission.",
        "",
    ])
    return "\n".join(lines)


def run(args: argparse.Namespace) -> dict:
    p4_1_path = select_p4_1_report(args.audit_dir, args.p4_1_json)
    input_hash = sha256_file(p4_1_path)
    reviewed = input_hash == REVIEWED_P4_1_SHA256
    p4_2_args = argparse.Namespace(
        p4_1_json=p4_1_path,
        data_dir=args.data_dir,
        manifest=args.manifest,
        freeze_dir=args.freeze_dir,
        audit_dir=args.audit_dir,
        experiment_dir=args.experiment_dir,
        min_subgroup_rows=args.min_subgroup_rows,
        min_subgroup_positive=args.min_subgroup_positive,
        skip_history_flags=args.skip_history_flags,
    )
    print("[P4 final] Loading and verifying frozen OOF inputs once...", flush=True)
    loaded_inputs = load_development_inputs(
        p4_1_path, args.data_dir, args.freeze_dir,
    )
    print("[P4 final] Frozen OOF input verification complete.", flush=True)
    p4_2_result = run_p4_2(p4_2_args, loaded_inputs=loaded_inputs)

    p4_3_args = argparse.Namespace(
        p4_1_json=p4_1_path,
        data_dir=args.data_dir,
        freeze_dir=args.freeze_dir,
        audit_dir=args.audit_dir,
        experiment_dir=args.experiment_dir,
    )
    p4_3_result = run_p4_3(
        p4_3_args, p4_2_result, loaded_inputs=loaded_inputs,
    )

    if (
        p4_2_result["input_integrity"]["p4_1_report_sha256"] != input_hash
        or p4_3_result["input_integrity"]["p4_1_report_sha256"] != input_hash
    ):
        raise ValueError("P4.1 evidence changed during finalization")
    run_id = p4_2_result["run_id"]
    p4_2_path = args.audit_dir / f"p4_2_error_complementarity_{run_id}.json"
    p4_3_path = args.audit_dir / f"p4_3_ensemble_feasibility_{run_id}.json"
    result = {
        "status": "P4_FINALIZATION_COMPLETE_PENDING_REVIEW",
        "run_id": run_id,
        "p4_1_run_id": p4_2_result["p4_1_run_id"],
        "p4_1_reviewed": reviewed,
        "p4_2_status": p4_2_result["status"],
        "p4_3_status": p4_3_result["status"],
        "population": p4_3_result["population"],
        "inputs": {
            "p4_1_json": str(p4_1_path),
            "p4_1_sha256": input_hash,
            "p4_2_json": str(p4_2_path),
            "p4_2_sha256": sha256_file(p4_2_path),
            "p4_3_json": str(p4_3_path),
            "p4_3_sha256": sha256_file(p4_3_path),
        },
        "p4_2": p4_2_result,
        "p4_3": p4_3_result,
        "final_decision": {
            "champion": "E015_recent",
            "champion_retained": True,
            "ensemble_weights_selected": False,
            "locked_holdout_opened": False,
            "p5_screen_candidate_count": len(p4_3_result["p5_screen_candidates"]),
        },
        "restrictions": [
            "P4.0 and P4.1 were reused; no previous model experiment was rerun.",
            "P4.2 and P4.3 are diagnostics only; no model fitting or GPU training occurred.",
            "No locked holdout or official test data was evaluated.",
            "No final ensemble weights were selected.",
            "No row-level predictions, customer IDs or labels were exported.",
        ],
    }

    args.audit_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.audit_dir / f"p4_final_adjudication_{run_id}.json"
    markdown_path = args.audit_dir / f"P4_FINAL_ADJUDICATION_{run_id}.md"
    payload = json.dumps(result, indent=2, allow_nan=False)
    json_path.write_text(payload, encoding="utf-8")
    markdown_path.write_text(build_final_markdown(result), encoding="utf-8")
    run_dir = args.experiment_dir / f"P4-FINAL-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "run.json").write_text(payload, encoding="utf-8")

    print(f"P4 final status: {result['status']}")
    print(f"P4.2 report: {p4_2_path}")
    print(f"P4.3 report: {p4_3_path}")
    print(f"P4 final JSON: {json_path}")
    print(f"P4 final review: {markdown_path}")
    print(f"P5 ensemble shortlist: {result['final_decision']['p5_screen_candidate_count']}")
    print("P4.0/P4.1 were not rerun; no model fitting, holdout or test evaluation occurred.")
    return result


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
