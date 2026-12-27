# P1 final execution and review contract (v1.0)

P1.5A, P1.5B and P1.6 completed on the local data. P1 received a conditional pass for research use. P2 uses the reviewed P1 gate already on disk. [P1 review](../reports/audits/P1_FINAL_REVIEW.md) · [P2 runbook](P2_RUNBOOK.md)

## One command

After reviewing the competition rules at https://www.kaggle.com/competitions/home-credit-default-risk/rules and confirming applicable data use restrictions:

    git pull --ff-only
    python -m hcdr.finish_p1 --terms-reviewed

If the terms have not yet been reviewed, omit the flag. Diagnostics still run, but the final gate is blocked on the attestation. Do not attest on someone else's behalf. The existing manifest's retrieval method and timestamp were generic/audit-time metadata; the operator previously reported KaggleHub download, actual download timestamp unknown.

This command rehashes the 10 CSVs, checks the application population, runs pytest and Ruff, executes P1.5A and P1.5B, verifies the audit evidence, and runs a resource probe.

The `--output-dir` supplies the existing P1.2–P1.4 aggregate evidence. New P1.5 CSVs and the attempt result go to `artifacts/experiments/P1-<run_id>/`. Open its `run.json` for the result of that attempt. The first passing attempt can populate the fixed `p1_final_gate.json` path if it is vacant. An existing gate and the earlier audit CSVs keep their original bytes. A nonzero exit identifies a blocked attempt. P2 continues to require the exact reviewed gate fingerprint.

## P1.5B experiment contract

Domain label is 0 for official train, 1 for official test; risk TARGET is never read by this module. IDs are only used for deterministic alignment and source flags, never model features. No risk model, no leaderboard interaction, no probability reweighting. Full observed population; shared three-fold stratified shuffled CV (seed 2026), fixed LightGBM 100 trees, no early stopping or hyperparameter search. Vocabulary fitted on each domain training fold, unseen/null categories map to missing. Numeric finite values including sentinels retained. Four scenarios:

| Scenario | Inputs |
|---|---|
| history_flags_only | 8 raw source/parent-gap presence flags |
| availability_only | 120 application missing/nonfinite indicators + 8 flags |
| application_raw | 120 original non-ID application columns |
| application_plus_history | 120 original columns + 8 flags |

All scenarios use the same OOF domain folds. Report pooled ROC-AUC, AP, log loss, fold AUC mean/SD and per-fold scores. Chance ranking AUC 0.5; constant domain AP reference = 48744/356255 (about 0.1368). Model gain is descriptive, not causal or an independent test of feature relevance; correlated variables can share gain. Difference between scenarios is not a causal decomposition. Availability-only includes both missingness and source flags; raw includes missingness implicitly. Domain OOF fold assignment does not define the risk-validation folds. Pooled OOF scores are not independent observations; no formal CI based on three folds. No AUC threshold is an automatic pass/fail criterion, and high domain AUC alone does not establish concept shift or invalidate random CV.

## P1.6 gate

Machine checks: exact reported data fingerprint and file hashes; application/submission integrity; test/lint exit status; expected report inventory; selected FK/ownership/mask/time arithmetic; drift and domain coverage/ranges; no prohibited raw/local paths tracked by Git; explicit terms attestation. Existing aggregate evidence is reused, not independently regenerated. Counts are tied to this version. Rehash proves the current data agrees with manifest, not that every legacy report was generated from these exact bytes. Reviewer must check domain summaries and open restrictions. Conditional-pass-pending-review is not an unconditional P1 pass.

Accepted restrictions from earlier audits: no raw data mutation; bureau mapping and conservative relative-time filters before aggregation; no monetary installment sums or raw deduplication until semantics verified; no production PIT claim; no automatic feature drops, imputation or clipping from descriptive drift; no inference of natural-person identity or temporal ordering from IDs. Rare-category detailed support, all-column quantiles, raw-token audit and full feature-level eligibility remain incomplete; carry relevant checks into P2/P3 before using the fields. No target-conditioned exploration until development split frozen. Resource probe is three bureau columns and one count aggregation, not end-to-end P3 memory; original compressed archive size unknown, full benchmark deferred until P3 pipeline exists.

## P2 handoff

P2 materialized the 80/20 stratified split and five stratified development folds with seed 2026. Its AUC estimates performance within the labelled distribution. A separate domain-score sensitivity study remains open. [P2 baseline review](../reports/audits/P2_BASELINE_REVIEW.md)
