# P1.4B — Temporal exception impact review

Date: 2026-11-25. Data version: 8d51d902f6cc3c0dd6e3b48378b7adc6afa8d3abfa98b17bd273d12ac3f9b654 (operator-reported; not independently rehashed).
Evidence: uploaded p1_4b_exception_impact.csv (20 x 6); prior P1.4A time and chronology profiles and P1.2 FK counts. Reviewer read all 20 rows. No duplicate table/check keys; nonnegative counts and row >= entity >= mapped application counts. New local pytest/Ruff result was not supplied in this turn.

## Observed exceptions

| Table / check | Rows | Keys | Mapped applications | Unmapped rows |
|---|---:|---:|---:|---:|
| bureau / update_positive |17|17|17|0|
| bureau / update_zero |605|605|436|0|
| bureau / credit_zero |25|25|24|0|
| bureau / conservative_exclusion_union |646|646|476|0|
| bureau / end_before_credit |20|20|20|0|
| bureau / update_before_credit |135|135|129|0|
| bureau / enddate_beyond_100_years |134|134|117|0|
| bureau / actual_end_beyond_100_years |1|1|1|0|
| bureau / update_beyond_100_years |95|95|90|0|
| bureau_balance / month_zero_all |610965|610965|129829|22443|
| bureau_balance / month_zero_unmapped |22443|22443|0|22443|
| bureau_balance / month_zero_mapped |588522|588522|129829|0|
| bureau_balance / unsafe_parent_all_months |3926|381|273|0|
| bureau_balance / unsafe_parent_month_zero_overlap |363|363|259|0|
| bureau_balance / unmapped_all_months |3120184|43041|0|3120184|
| bureau_balance / conservative_exclusion_union |3712269|631581|129831|3120184|
| previous_application / drawing_before_decision |7|7|7|0|
| previous_application / first_version_due_positive |224392|224392|171430|0|
| installments / payment_earlier_than_minus_2922 |10713|10032|9704|0|
| installments / payment_date_null |2905|1344|1249|0|

## Reconciliation and interpretation

Bureau: 17 + 605 + 25 - 646 = 1 overlapping row; cannot identify which update category overlaps the credit-zero row. Union is 646/1,716,428 = 0.0376363% rows, 476/356,255 = 0.1336122% applications. Retained 1,715,782 rows under the named filters. Extreme-date and chronology checks are separate diagnostics, not part of this union; their overlaps are unknown.

Bureau balance: 610,965 = 22,443 + 588,522. Row union = 3,120,184 + 588,522 + 3,926 - 363 = 3,712,269. Distinct bureau-key union = 43,041 + 588,522 + 381 - 363 = 631,581. The month-zero key count equals row count under observed monthly key uniqueness. Unmapped and unsafe-parent sets are disjoint by construction. The union includes 129,831 mapped application IDs, or 36.4433% of full population; only two additional application IDs beyond the month-zero mapped set. This does not imply all these applications lose their entire history or change model predictions.

Competition mapping-only usable input: 24,179,741 rows. Conservative input after named exclusions: 23,587,656 rows, 86.4019% raw retention. Incremental temporal exclusion 592,085 rows = 2.44868% mapped input. Record-level impact differs from entity-level impact. Require P3 per-application history availability and feature-delta audit. No actual feature table generated.

Previous: positive original-version due fields affect 171,430 application IDs (48.1200% of combined population); field semantic ambiguity remains material. Do not treat positive planned dates as proven leakage, or expected termination as actual closure. Seven drawing/decision reversals, retained in raw.

Installments: 10,713 rows with actual dates earlier than -2922 (0.0787408% raw rows), 10,032 previous IDs, 9,704 applications (2.72389% full population). Earlier-than-window is an exploratory flag, not evidence of future leakage or invalidity. Need within-loan chronology, parent coverage and possible historical window differences before using recency. Missing actual payment dates: 2,905 rows, 1,344 previous IDs, 1,249 applications; retain observed schedule separately, do not equate missing actual payment with nonpayment. Key here means SK_ID_PREV, not distinct installment grouping keys.

## Disposition

Close P1.4 relative-time diagnostic work with explicit restrictions, not a production PIT certification. Two tracks: Competition Reproduction and Conservative Relative-time. Conservative bureau snapshot filter excludes update >=0 or credit date >=0; for this observed dataset the audited union uses credit date ==0 because no positive credit dates exist. Future implementation must handle null/nonfinite and changed distributions explicitly. Mapped balance: exclude month >=0 and unsafe parent IDs; unmapped cannot be used for applicant aggregation in either track. Keep chronology/range anomalies flagged and their field-specific transformations unresolved; no unverified monetary sums, exact-duplicate removal or ambiguous lifecycle feature use in conservative track. All eligibility rules must be enforced before aggregation; no raw rows or application samples deleted. No production arrival/version timestamps available.

Next P1.5A: target-free, marginal application feature distribution diagnostics (numeric empirical KS, categorical TV and support, missingness difference); no ID or TARGET input, no model fitting. P1.5B multivariate domain validation planned separately. P1.6 remains open including provenance/terms, resource benchmark, unresolved feature dispositions and validation protocol approval.
