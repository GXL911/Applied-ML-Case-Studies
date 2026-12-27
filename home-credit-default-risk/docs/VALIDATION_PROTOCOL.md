# Validation Protocol

Version: HCDR-VAL-v1.0  
Status: Approved primary design after P1 conditional review; exact assignments pending local freeze

## 1. Objective

Estimate generalization to unseen application records while preventing feature, target, and validation leakage. The official competition metric is ROC-AUC; secondary metrics assess probability quality and error behaviour.

## 2. Primary design

Proposed design on the labelled application_train population:

1. Reserve 20% as a stratified, locked holdout.
2. Use the remaining 80% as the development partition.
3. Run five-fold StratifiedKFold on the development partition.
4. Use random_state=2026 and shuffle=true for the initial split and CV.
5. Persist exact applicant IDs and fold assignments before model iteration.

P1 confirms unique application IDs and measurable domain shift (domain OOF AUC 0.86253), but no reliable natural-person grouping or absolute-time split. Random stratified CV is approved as a within-labelled-distribution estimate, not a test-domain estimate. P2 freezes exact assignments before risk fitting; stable ID sorting is only for reproducibility, not temporal inference. See P1_FINAL_REVIEW.md and P2_RUNBOOK.md.

## 3. Holdout policy

The holdout is not a tuning set.

- Do not use holdout labels for feature selection, hyperparameter tuning, threshold selection, calibration fitting, or repeated model comparisons.
- Select one frozen candidate using development CV evidence.
- Run the locked holdout evaluation once for final confirmation.
- If the holdout result triggers a model change, record that the holdout is now exposed; do not continue calling it an untouched holdout. Redesign validation or report the limitation.
- For the final competition submission, retrain the frozen pipeline on all labelled rows only after the holdout report is finalized.

## 4. Cross-validation policy

- Use identical fold assignments across comparable experiments.
- Every development sample must receive exactly one OOF prediction per experiment.
- Fit learned preprocessing only on each fold's training partition.
- Any target encoding must be generated out-of-fold within the training partition.
- Aggregations based only on an applicant's own historical records may be precomputed if they are deterministic and point-in-time valid; global statistics or learned transforms must be fitted without validation-fold leakage.
- Keep applicant IDs and labels out of feature transformations.
- Store split manifests and OOF predictions outside Git by default.

## 5. Early stopping

Do not use the outer validation fold both to select the best iteration and to report an unbiased fold score without accounting for that selection.

Preferred options:
- create an inner early-stopping split inside each outer training fold; or
- select iteration counts through a nested or separate development procedure, then evaluate the fixed count on the outer fold.

Record the chosen method for every model family.

## 6. Metrics

Primary:
- ROC-AUC.

Secondary:
- Average Precision / PR-AUC;
- Log Loss;
- Brier Score;
- calibration curve and calibration slope/intercept;
- precision, recall, FPR, and FNR at explicitly stated thresholds.

Always report sample count and positive count. ROC-AUC measures ranking, not probability calibration or business utility.

## 7. Uncertainty and comparisons

- Report fold-level metrics and mean/dispersion.
- For the locked holdout, calculate a bootstrap confidence interval for ROC-AUC.
- For a pre-specified pairwise comparison, use paired resampling of the same holdout observations.
- Report effect size and uncertainty; do not call a tiny or uncertain difference a meaningful win.
- Avoid unplanned repeated comparisons on the locked holdout.

## 8. Calibration

Calibration is secondary to the competition's ranking metric and must not contaminate evaluation.

Fit Platt scaling or isotonic regression using development-only out-of-fold predictions or a dedicated development calibration split. Apply the frozen calibration mapping to holdout predictions. Record the exact fitting protocol.

## 9. Sensitivity analyses

After the primary protocol is frozen, optional analyses may include:
- alternative random seeds;
- repeated stratified CV;
- group split if P1 discovers repeated applicants or related entities;
- time/block stress tests only if a defensible temporal proxy is established.

These are separate validation versions or sensitivity studies. Do not silently replace the primary protocol after seeing results.

## 10. Submission and leaderboard

- Public leaderboard is external, noisy, and not a tuning oracle.
- Limit submissions to meaningful checkpoints.
- Never select features solely because the public score increased.
- Verify the submission against sample_submission before upload.

## 11. Freeze checklist

Before the first model fit, approve:
- labelled population and exclusions;
- duplicate/group audit outcome;
- train/holdout ID files;
- fold manifest;
- metric implementation;
- preprocessing/encoding rules;
- early-stopping policy;
- holdout access policy;
- protocol version and Git commit.
