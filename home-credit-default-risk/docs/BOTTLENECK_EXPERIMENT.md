# E015 bottleneck experiments

Use HCDR-VAL-v1.0 and its five frozen development folds. The verified P3C E015
predictions are the control. The payment experiment independently refit this
control and reproduced all predictions exactly. Reuse its frozen E015 inputs
and keep the original fold-local categorical encoding, seed, subsampling,
1,200 trees and other LightGBM settings.

| Arm | Experiment ID | Inputs | Maximum leaves |
| --- | --- | --- | --- |
| A | HCDR-E015 | Historical E015 | 31 |
| B | HCDR-E021 | E015 plus the two active-bureau ratios | 31 |
| C | HCDR-E022 | E015 | 63 |
| D | HCDR-E023 | E015 plus the two active-bureau ratios | 63 |
| E | HCDR-E024 | E015 minus `BB`, `W_BB_3` and `W_BB_12` | 31 |
| F | HCDR-E025 | E plus `BB_AVAILABLE` | 31 |

## Activity and capacity

The source grain is a bureau loan. Use the existing strict historical filter
on `DAYS_CREDIT` and `DAYS_CREDIT_UPDATE`. Keep `CREDIT_ACTIVE == 'Active'`
rows with finite `AMT_CREDIT_SUM_DEBT >= 0` and finite `AMT_CREDIT_SUM > 0`
on the same row. At the application grain add two float32 fields:

- `BUR_ACTIVE_DEBT_CREDIT_RATIO` is the sum of eligible debt divided by the
  sum of eligible credit amounts.
- `BUR_ACTIVE_MAX_LOAN_DEBT_CREDIT_RATIO` is the maximum eligible row ratio.

Both fields are null if no loan qualifies. A reported zero balance is a valid
zero. Ratios may exceed one. The main comparisons are B−A and C−A. D−C and
D−B repeat each intervention at the other factor level. Report
`(D−C)−(B−A)` as a descriptive interaction, overall and by fold. Repeat the
paired comparisons within the applications with at least one qualifying loan.

If the matched feature contrasts fail to show a repeatable gain, the observed
representation gap alone does not support promoting the feature. A capacity
gain can also come with a calibration or runtime cost, which will be reported.

## Bureau monthly-history coverage

This is a separate experiment sharing control A. E−A measures the change
after removing the whole `bureau_balance` feature family. F−E isolates its
availability indicator. A−F measures the remaining contribution of the monthly
features beyond the indicator. Report the contrasts overall and within
`BB_AVAILABLE` strata fixed from E015. The indicator is constant within each
stratum but can still change model fitting on the whole development set.

## Evaluation and execution

Primary metric is pooled development ROC-AUC. Report paired DeLong intervals
conditional on the saved predictions, fold-level AUC and positive and total
counts. Adjust the pooled paired p-values with Holm within each study.
Subgroup comparisons and fold variation support interpretation. Report average
precision, log loss and Brier score as secondary metrics. The intervals do not
account for training or split variation. Holdout and Kaggle scoring are outside
this run.

Run `python -m hcdr.run_bottlenecks --workers 5` from the project directory in
the CPU research environment. Expect 25 new fits with four threads each, taking
several minutes. Each completed fit saves its validation predictions. Use
`--resume` with the printed run directory to resume the same experiment.
Row-level artifacts stay under `artifacts/experiments`. The aggregate outcome
goes to `reports/audits`.
