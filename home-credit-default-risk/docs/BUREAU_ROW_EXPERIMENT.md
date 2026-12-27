# Learn a bureau loan representation on the frozen E030 folds

Compare three application models with the same 31-leaf, 1,200-tree configuration
and frozen development folds. Use only `bureau.csv` for the new feature path.
The row fields are the five numeric columns and the status already summarized
in the E015 bureau block. Reuse its strict `DAYS_CREDIT < 0` and
`DAYS_CREDIT_UPDATE < 0` filters. Loan and application identifiers are keys.

| Arm | Extra columns over E030 | Hypothesis |
| --- | --- | --- |
| E030 | — | Existing applicant-level aggregates give an adequate representation |
| E035 | Mean of learned loan scores | Learning how fields occur together on each loan adds signal |
| E036 | Mean and maximum of learned loan scores | The most concerning loan adds information beyond the mean |

On reference rows, attach the current owner's `TARGET` and fit a fixed
150-tree, 15-leaf CPU LightGBM. Each applicant has equal total training weight
before normalization to mean row weight one. Encode only `CREDIT_ACTIVE` as a
category, using the reference sample. These scores describe a current-owner
label from a loan row. They have no calibration interpretation for old loans.
Applications without eligible rows receive missing features.

For each outer fold `k`, rows of each training application in fold `j` receive
scores from a model which excludes both `j` and `k`. Outer validation receives
scores from a model excluding `k`. Keep every loan of an applicant in the same
fold. Store five single-fold exclusions and ten pair-fold exclusions. The
pair exclusions are shared because both withheld folds can be scored from the
same reference without introducing label access.

Evaluate 10 application fits using paired OOF AUC, 95% conditional DeLong
intervals and Holm adjustment for E035−E030, E036−E035 and E036−E030. Check
each fold, all bureau-covered applications and the one-loan and multiple-loan
cohorts. Report row score AUC after applicant aggregation for context, along
with two existing composition stresses. Evidence for promotion calls for a
positive ordinary OOF interval, positive fold direction in at least four of
five folds, and positive point estimates under both stresses. Training of a
candidate for Kaggle and external scoring are separate stages.

Run `python -m hcdr.run_bureau_row --workers 5`. Resume completed partitions
and folds with `--resume`. Row-level artifacts and predictions stay local.

[Olivier's account of testing bureau and previous-application predictions](https://www.kaggle.com/c/home-credit-default-risk/discussion/64821) ·
[Prior bureau aggregation](../src/hcdr/relational_features.py) ·
[Composition stresses](DOMAIN_SENSITIVITY.md)
