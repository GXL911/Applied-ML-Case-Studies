# Competition Research Standards

Version: 1.0  
Status: Proposed repository-wide standard

## 1. Purpose

Every competition in this repository is treated as an end-to-end applied machine-learning research project, not merely a leaderboard submission.

The common lifecycle is:

Problem reconstruction → data provenance and audit → validation design → baseline → feature/model research → controlled evaluation → submission → postmortem.

## 2. Non-negotiable principles

1. **Problem before model.** Reconstruct the target, prediction unit, decision time, metric, and data-generating process before training.
2. **Validation before feature search.** Define and document the validation protocol before iterative feature/model selection.
3. **Data grain is explicit.** Every table and feature has a declared grain, key, and aggregation path.
4. **Point-in-time validity is audited.** Competition-valid features and real-world decision-time-valid features must not be conflated.
5. **One experiment, one primary intervention.** Avoid changing data, features, validation, and model settings simultaneously.
6. **Failures are retained.** Rejected and inconclusive experiments remain in the registry.
7. **Leaderboard is secondary evidence.** Public leaderboard feedback must not replace local validation or become a repeated tuning oracle.
8. **Reproducibility is mandatory.** Results are tied to data fingerprints, code commit, config, seed, validation version, and environment.
9. **Claims require evidence.** Feature importance is not causal importance; correlation is not causation.
10. **Data rights are respected.** Raw competition data and restricted row-level artifacts stay out of Git.

## 3. Evidence levels

Use these labels in reports and decision logs:

- **E0 — Hypothesis:** plausible mechanism, not yet tested.
- **E1 — Descriptive:** supported by data profiling or exploratory analysis.
- **E2 — Cross-validated:** supported by the pre-registered development validation.
- **E3 — Locked holdout:** confirmed once on the untouched holdout.
- **E4 — External / temporal:** tested on an independent external or time-separated dataset.
- **E5 — Operational:** demonstrated in a monitored production-like environment.

Do not describe E2 evidence as external validity or production readiness.

## 4. Experiment statuses

- **PROPOSED:** hypothesis and protocol written, not run.
- **RUNNING:** execution started with recorded configuration.
- **ACCEPTED:** evidence supports retaining the change for the stated scope.
- **REJECTED:** evidence does not support the change.
- **INCONCLUSIVE:** evidence is insufficient or uncertainty is too large.
- **DEFERRED:** blocked by dependencies or resource constraints.
- **INVALID:** protocol violation, data defect, leakage, or execution failure invalidates the result.

## 5. Required experiment metadata

Every experiment must record:

- experiment ID and title;
- research question and falsifiable hypothesis;
- intervention and control;
- data version and feature-registry version;
- validation version and fold manifest;
- Git commit and configuration hash;
- random seed and package/environment version;
- metrics with uncertainty where appropriate;
- runtime, peak memory, and hardware;
- artifact locations and checksums;
- interpretation, limitations, and decision.

## 6. Data and artifact policy

- Raw data is local-only and ignored by Git.
- Do not commit full row-level predictions, OOF arrays, or trained models by default.
- Commit code, schemas, metadata-only manifests, aggregate reports, and appropriately licensed documentation.
- Before publishing derived artifacts, review competition rules, data terms, privacy, and re-identification risk.
- Keep machine-specific absolute paths out of tracked files.

## 7. Review gates

A phase is complete only when its documented acceptance criteria pass. A later phase cannot retroactively repair an undocumented validation or data-quality defect.

## 8. Competition-specific extensions

Each project may add stricter rules, but may not weaken these repository-wide standards without a documented decision and rationale.
