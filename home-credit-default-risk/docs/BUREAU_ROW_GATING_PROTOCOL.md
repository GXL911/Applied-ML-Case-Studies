# Exploratory multi-loan bureau feature

The original bureau experiment recorded different directions for one and
multiple eligible loans. This follow-up keeps the original nested predictions
and trains one E030 extension, E037. The mean score is supplied only for
applicants with at least two eligible bureau loans. All other rows have a
missing value for the new feature. E030 already receives the eligible loan
count. The applicant model and frozen folds are identical to the prior study.

Compare against E030 and E035 using paired OOF AUC, interval and fold deltas.
Report the covered/one/multiple cohorts and the two composition stresses.
The rule was motivated by the same development sample. Treat the result as an
exploratory test whose confirmation needs independent observations or scoring.

Run `python scripts/run_bureau_row_gate.py` in the CPU research environment.
