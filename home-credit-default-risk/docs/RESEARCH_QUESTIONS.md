# Research Questions and Hypotheses

Version: 1.0  
Status: Pre-registered questions; hypotheses are testable, not assumed true

| ID | Question | Primary comparison | Evidence sought |
|---|---|---|---|
| RQ01 | How much signal is available from current application data alone? | Dummy / logistic / tree baseline on application features | CV ROC-AUC and secondary metrics |
| RQ02 | What incremental value do historical data sources add? | Application-only vs one historical family added at a time | Paired OOF differences and ablation |
| RQ03 | How should historical behaviour be represented? | Direct vs two-stage vs recency/window aggregation | Matched-budget feature experiments |
| RQ04 | Which model families handle this feature space best? | Logistic Regression, LightGBM, CatBoost | Matched folds, runtime, metrics |
| RQ05 | Does better ranking imply better probability estimates? | Raw vs calibrated predictions | Log Loss, Brier, calibration curves |
| RQ06 | How stable are errors across subgroups and feature-availability strata? | Group and missingness-stratified evaluation | Counts, ROC-AUC, AP, calibration, FPR/FNR |
| RQ07 | Which signals explain improvements and failures? | Ablation, error slices, disagreement analysis | Reproducible evidence and counterexamples |

## RQ01 — Application-only baseline

**Hypothesis:** Current application fields contain predictive signal beyond the majority-class baseline.

**Experiments:** Dummy baseline, regularized logistic regression, LightGBM with application-only features.

**Falsification:** Performance is not meaningfully better than the trivial baseline, or gains fail to reproduce across folds.

## RQ02 — Historical information

**Hypothesis:** At least some historical credit and payment tables add incremental predictive information beyond current application fields.

**Experiments:** Add one feature family at a time: Bureau, Bureau Balance, Previous Application, POS Cash, Credit Card, Installments.

**Controls:** Identical folds, fixed baseline configuration, explicit join coverage, and point-in-time review.

**Falsification:** Incremental gain is unstable, disappears under leakage controls, or fails on the locked holdout.

## RQ03 — Historical representation

**Hypothesis:** Recency-aware and two-stage aggregations may retain useful behaviour patterns that global means conceal.

**Experiments:** Count/statistical aggregation; loan-level then applicant-level aggregation; recent-window and trend features.

**Falsification:** Added complexity yields no robust improvement or increases instability/resource cost without a justified benefit.

## RQ04 — Model families

**Hypothesis:** Tree boosting may capture nonlinearities and interactions that a linear model misses, while a linear baseline may remain competitive on selected signals.

**Experiments:** Logistic Regression, LightGBM, CatBoost, and optionally XGBoost.

**Falsification:** The more complex model does not improve the pre-specified metric or robustness enough to justify cost.

## RQ05 — Calibration

**Hypothesis:** A model optimized for ranking may not produce well-calibrated probabilities.

**Experiments:** Raw probability versus Platt scaling and isotonic regression, fitted without holdout leakage.

**Falsification:** Calibration does not improve proper scoring rules or is unstable across folds.

## RQ06 — Robustness and subgroup behaviour

**Hypothesis:** Aggregate metrics may hide material differences across applicant and data-availability strata.

**Experiments:** Pre-specified age, income, contract, gender, and external-score-availability slices, subject to sample-size and interpretation safeguards.

**Falsification:** No stable differences are observed, or apparent gaps are explained by sampling uncertainty.

## RQ07 — Error analysis

**Hypothesis:** False negatives, false positives, and model disagreements cluster in identifiable feature or data-quality slices.

**Experiments:** Error slicing, residual analysis, prediction disagreement, missingness-stratified review.

**Falsification:** Slices do not replicate or provide no actionable explanation.

## Interpretation constraint

These are predictive research questions. Feature importance, SHAP values, or model coefficients do not establish causal effects or justify individual lending decisions.
