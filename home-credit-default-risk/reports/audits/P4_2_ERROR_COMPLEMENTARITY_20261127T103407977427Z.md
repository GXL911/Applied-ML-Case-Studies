# P4.2 — Error Complementarity & Model Diagnostics

- Run: 20261127T103407977427Z
- P4.1 source run: 20261126T172125285024Z
- Population: 246,008 development OOF rows; 19,860 positives
- Scope: frozen development OOF only; no fitting, holdout or test evaluation

## Reference

- E015 ROC-AUC: 0.785220
- E015 AP: 0.278001
- E015 Log Loss: 0.237786
- E015 Brier: 0.066081

## Candidate diagnostics

| Model | Δ AUC | Δ AP | Δ Log Loss | Δ Brier | Pearson | Spearman | Top 5% Jaccard |
|---|---:|---:|---:|---:|---:|---:|---:|
| E018_catboost_gpu | -0.000994 | +0.000803 | +0.000164 | -0.000050 | 0.9500 | 0.9490 | 0.6514 |
| E019_xgboost_gpu | -0.002325 | -0.002797 | +0.000906 | +0.000151 | 0.9659 | 0.9667 | 0.7029 |
| E020_lightgbm_gpu | +0.000080 | +0.000430 | -0.000071 | -0.000020 | 0.9895 | 0.9872 | 0.8294 |

## Error-tail complementarity

| Model | Tail | Overlap Jaccard | Reference-tail rescued | New candidate-tail rows |
|---|---:|---:|---:|---:|
| E018_catboost_gpu | 1% | 0.6662 | 74.85% | 493 |
| E018_catboost_gpu | 5% | 0.8707 | 62.34% | 850 |
| E018_catboost_gpu | 10% | 0.8922 | 57.16% | 1401 |
| E019_xgboost_gpu | 1% | 0.7198 | 42.83% | 401 |
| E019_xgboost_gpu | 5% | 0.8933 | 46.74% | 693 |
| E019_xgboost_gpu | 10% | 0.9070 | 48.67% | 1200 |
| E020_lightgbm_gpu | 1% | 0.8169 | 54.65% | 248 |
| E020_lightgbm_gpu | 5% | 0.9390 | 52.15% | 387 |
| E020_lightgbm_gpu | 10% | 0.9515 | 51.72% | 612 |

## Subgroup coverage

- Defined groups: 70
- Reported groups: 69
- Excluded for insufficient support: 1

Subgroup metrics are exploratory and descriptive. They are not causal findings, fairness certification, or confirmatory tests.

## Decision boundary

- Prediction diversity is not equivalent to useful error complementarity.
- A candidate is not promoted by correlation, top-K overlap, or subgroup results alone.
- Any later blend or stacking experiment requires a separate pre-registered design and out-of-sample weight selection.
- All diagnostics are conditional on the frozen OOF predictions and do not include model retraining variability.
