# Experiment Protocol

Version: HCDR-EXP-v1.0  
Status: Required for every experiment

## 1. Experiment rule

One experiment must answer one primary research question. Do not simultaneously change the validation split, feature set, model family, and tuning strategy unless the experiment is explicitly designed as a factorial study.

## 2. ID convention

Use sequential IDs: HCDR-E001, HCDR-E002, ...

An ID is never reused, including after a failed run.

## 3. Required pre-registration

Before execution, record:
- ID and title;
- research question;
- hypothesis and mechanism;
- control and intervention;
- data, feature, and validation versions;
- primary and secondary metrics;
- falsification condition;
- expected compute budget.

## 4. Required run metadata

Record:
- Git commit;
- config file and config hash;
- dataset manifest/version;
- feature-registry version;
- validation version and fold IDs;
- random seed;
- Python and package versions;
- model parameters;
- training and inference runtime;
- peak memory and hardware;
- metrics per fold and aggregate;
- artifact paths and checksums;
- interpretation and decision.

## 5. Baseline sequence

Suggested initial sequence:
- E001: DummyClassifier baseline.
- E002: regularized Logistic Regression, application-only.
- E003: LightGBM, application-only.
- E004: application ratio / domain features.
- E005 onward: one historical feature family per experiment.
- Later: CatBoost comparison, temporal representations, ablation, calibration, and ensemble.

This sequence is a plan, not evidence that any feature family will improve performance.

## 6. Feature registry

Every feature must include:
- stable feature ID and name;
- source table and source columns;
- row grain before aggregation;
- aggregation path and output grain;
- formula and missing-value semantics;
- point-in-time availability status;
- expected dtype and range;
- owning experiment;
- tests and known limitations.

Feature statuses: PROPOSED, IMPLEMENTED, VALIDATED, ACCEPTED, REJECTED, DEPRECATED.

## 7. Result statuses

- ACCEPTED: supported for the stated use and validation scope.
- REJECTED: evidence does not support retaining it.
- INCONCLUSIVE: evidence is insufficient.
- DEFERRED: not run due to dependency/resource limits.
- INVALID: protocol or data defect invalidates the run.

Never delete a failed or invalid run. Explain it.

## 8. Comparison rules

- Same folds for comparable experiments.
- Same target definition and evaluation code.
- Same sample population.
- Report fold-level values and uncertainty.
- Compare paired OOF predictions where possible.
- Account for compute cost and complexity.
- Do not infer causality from feature importance.

## 9. Artifact layout

Each experiment should have a metadata record, config, concise result summary, and links to locally stored predictions/OOF/model artifacts. Large artifacts are not committed by default.

## 10. Ensemble gate

Only test blending after:
- individual candidates are stable;
- OOF prediction files are aligned by applicant ID;
- prediction correlation and complementary error patterns are inspected;
- blending weights are selected using development OOF only;
- the ensemble is compared with its strongest component.

## 11. Reproducibility gate

A result is reproducible only when a clean run using the recorded code, config, seed, data version, and validation manifest reproduces its metrics within a pre-declared tolerance.
