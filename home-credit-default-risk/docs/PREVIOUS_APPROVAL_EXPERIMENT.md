# Latest approved application experiment

The question is whether the pairing of requested and final credit amounts in the
latest prior approval adds ordering information beyond recency, product and
amount availability. Use HCDR-VAL-v1.0 on the five frozen development folds.
Reuse E021 and its two activity ratios, 31-leaf LightGBM, 1,200 trees, original
seed and fold-local categorical encoding. Each new arm appends one field to its
predecessor. All comparisons use the same applicants and folds.

| Arm | Add to previous arm | Competing explanation |
| --- | --- | --- |
| E021 | Control | Existing application and historical features |
| E028 | Days since latest unique prior approval | The signal is recency or availability of a unique latest approval |
| E029 | Latest approved product | The signal is which product was approved |
| E030 | Availability of the two usable amounts | The signal is amount validity or missingness |
| E031 | Direction of the credit change | Below, equal and above request are sufficient |
| E032 | Magnitude of the credit change | The degree of the change adds signal after accounting for its direction |

Select rows with an approved status and `DAYS_DECISION < 0` from
`previous_application.csv`. Choose the latest approved decision day per
`SK_ID_CURR` before examining either amount. A tied latest approved day or no
approved row leaves all new fields missing. A unique chosen row keeps its
recency and product even when either amount is invalid. An eligible amount pair
has finite, positive `AMT_APPLICATION` and `AMT_CREDIT` on that same row. The
availability flag is zero or one for a chosen row and missing otherwise.
Direction is −1, 0 or +1 from comparing the two raw amounts. Magnitude is
`abs(log(AMT_CREDIT) - log(AMT_APPLICATION))`. Both amount features are missing
without a usable pair. Product is categorical, with its vocabulary encoded on
the training rows of each fold. These are applicant-local features. The date
is relative to application, as documented in the source data dictionary.

## Readout

Primary metric is pooled development ROC-AUC. Compare the five successive steps,
and the planned combined amount contrast E032−E030. Use paired DeLong 95%
intervals conditional on the fixed OOF predictions, Holm correction for the six
overall comparisons, and report all fold effects. Average precision, log loss
and Brier are secondary. Look at the usable-amount cohort and at its consumer,
cash and revolving product strata. Cohort results are descriptive. A pooled
gain with positive paired interval, Holm p below 0.05 and at least four positive
folds supports the corresponding incremental effect on these development folds.
If direction helps with little incremental magnitude gain, prefer the smaller
representation. If amount gains are absent overall and within usable pairs,
retain the earlier arm and keep the result as evidence on this specific
definition. Feature subsampling and refitting are part of each intervention.
Performance differences do not identify lending motives or causal effects.

Run `python -m hcdr.run_previous_approval --workers 5`. Expect 25 new fits
with four threads each. The runner checkpoints every fold, supports `--resume`,
and saves development evidence and source checksums. Holdout and external
leaderboard scores remain outside this study.
