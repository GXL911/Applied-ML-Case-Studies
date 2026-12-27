# HCDR-01 — Project Charter

Version: 1.0  
Date: 2026-11-25  
Status: Approved project scope; operational assumptions remain subject to P1 audit

## 1. Project definition

**Project:** Home Credit Default Risk  
**Type:** End-to-end applied machine-learning research and competition reproduction  
**Prediction task:** Binary classification of the competition-defined payment-difficulty target  
**Primary metric:** ROC-AUC  
**Repository status:** Private research workspace

The project is not defined as “maximize a leaderboard score at any cost.” It is defined as building a traceable, reproducible, and critically evaluated prediction system.

## 2. Problem statement

For each current loan application i, estimate:

P(TARGET_i = 1 | information available for application i)

The model's output is a score or estimated probability. Ranking quality, probability calibration, and decision utility are distinct properties and must be evaluated separately.

## 3. Objectives

1. Reconstruct the competition's target, metric, rules, and data structure.
2. Audit source tables, data grain, keys, joins, missingness, anomalies, and temporal semantics.
3. Pre-register a leakage-aware validation design.
4. Establish transparent baselines.
5. quantify the incremental predictive value of historical data sources.
6. Compare model families under matched validation conditions.
7. Evaluate calibration, errors, robustness, and subgroup behaviour.
8. Produce a reproducible final prediction pipeline and research report.
9. Preserve reusable code and standards for later competitions.

## 4. Out of scope for v1

- Production deployment or real lending decisions.
- Causal claims about why applicants experience payment difficulty.
- Training a large neural network from scratch.
- Unbounded hyperparameter search.
- Repeated tuning against the public leaderboard.
- Regulatory certification or a claim of fairness compliance.
- Treating competition feature availability as proof of real-world point-in-time availability.

## 5. Research questions

See docs/RESEARCH_QUESTIONS.md. The primary questions concern:
- application-only baseline performance;
- incremental value of each historical table;
- representation of historical payment and credit behaviour;
- model-family differences;
- discrimination versus calibration;
- robustness and subgroup error patterns;
- sources of model errors and gains.

## 6. Data scope

The expected source files are listed in the project README. The local files, their fingerprints, and their actual schema will be recorded in the data manifest after download. Published row and column counts are provisional reference checks, not substitutes for local verification.

## 7. Validation commitment

The proposed primary design is a stratified 80/20 development/locked-holdout split of the labelled training set, with five-fold stratified CV inside the 80% development partition. Seed 2026 is proposed. The design must be reviewed against duplicate/group structure, train/test distribution, and temporal semantics before it is frozen.

The locked holdout is used once for final confirmation of a frozen candidate. It is not a tuning set.

## 8. Deliverables

- Source and data manifest.
- Data inventory and audit report.
- Frozen validation protocol and split manifest.
- Baseline and OOF predictions.
- Feature registry and feature ablation report.
- Experiment registry with accepted, rejected, and inconclusive results.
- Model comparison, calibration, error, and robustness reports.
- Final model and validated submission file.
- Model card, reproducibility manifest, final research report, and postmortem.

## 9. Success criteria

The project succeeds when:
- data and transformations are traceable;
- leakage risks are explicitly assessed;
- validation is fixed before iterative modeling;
- baseline and candidate experiments are reproducible;
- feature/model claims are supported by controlled comparisons;
- final predictions pass structural and numerical checks;
- a clean rerun reproduces the reported result within documented tolerance;
- limitations and negative findings are reported honestly.

There is no arbitrary minimum AUC graduation threshold. Performance is reported against local baselines and uncertainty, not forced to match a historical leaderboard score.

## 10. Risks and controls

| Risk | Control |
|---|---|
| Temporal or target leakage | Point-in-time audit and fold-safe feature generation |
| Join multiplication | Grain/key contracts and row-count assertions |
| Validation overfitting | Locked holdout and limited access |
| Public leaderboard overfitting | No iterative LB tuning |
| Feature explosion | Feature registry and ablation |
| Unreproducible experiments | Commit/config/seed/data fingerprints |
| Misleading fairness claims | Group-level metrics with sample sizes and limitations |

## 11. Governance

Every phase has a gate in docs/PHASE_PLAN.md. Decisions that change scope, data, or validation must be recorded in docs/DECISION_LOG.md. No phase is considered complete based only on a successful notebook execution.
