# P1.3B — Joint missingness, conditional diagnostics and numeric tails

Date: 2026-11-25. Data version: 8d51d902f6cc3c0dd6e3b48378b7adc6afa8d3abfa98b17bd273d12ac3f9b654 (operator-reported earlier; not independently rehashed).
Evidence: uploaded p1_3b_joint_masks.csv (42 x 7), p1_3b_conditional_counts.csv (175 x 7), p1_3b_numeric_tails.csv (13 x 11); local pytest 14/14, Ruff pass. Reviewer independently read all CSV rows and checked aggregate arithmetic; raw records unavailable.

## Verification

All joint counts satisfy all_true + mixed_rows + all_false = rows and any_true = all_true + mixed_rows. All conditional rates equal flagged_rows / rows * 100; counts within bounds; grouped denominators reconcile to table population for each metric. No duplicate report keys. All 13 quantile sequences monotonic and finite counts <= rows. Aggregate conditional totals reconcile with earlier profile counts for the reported metrics.

## Joint masks

41 of 42 selected checks have mixed_rows = 0 (not a random sample of all possible masks).
- All 14 housing AVG/MODE/MEDI triplets match within both splits. 42 individual explicit missing indicators can be represented by 14 group indicators on the observed data; this does not imply numerical values are redundant or that new data obeys the invariant.
- Bureau request windows and social circle groups match within each split.
- Employment sentinel = 365243 and organization = XNA masks match exactly: 55,374 train, 9,274 test.
- Previous interest-rate pair, down-payment pair and six lifecycle null masks match exactly: 1,664,263; 895,844; 673,065 rows, respectively.
- Card six channel fields and regularity pair match exactly: 749,816 and 305,236 rows.
- POS counts differ on 210 rows: 25,974 both null, 97 only CNT_INSTALMENT null, 113 only CNT_INSTALMENT_FUTURE null, 9,975,174 neither. Keep separate masks.
- Installment actual date and amount null masks coincide on 2,905 rows. Neither schedule field null. With prior repeated-group evidence, actual-null rows fall in singleton candidate groups, assuming identical data version.

## Conditional mechanisms

### Application
Employment sentinel occurs exclusively in Pensioner and Unemployed in observed data. Train Pensioner 55,352/55,362, Unemployed 22/22; test Pensioner 9,273/9,273, Unemployed 1/1. Not proof of employment history or exact source meaning; do not treat sentinel as duration. Ten train pensioners lack sentinel. Separate cleaned duration and indicator; preserve organization category.

Car age is null for all N rows (202,924 train, 32,311 test); only 5/104,587 and 1/16,433 Y rows are null. Structural not-applicable vs unknown among car owners is a useful representation, subject to field semantics.

EXT_SOURCE_1 missing rate: train 56.381073%, test 42.122107%. Main income strata have lower test missingness: Working 53.192 -> 37.631%; Commercial associate 49.849 -> 35.424%; Pensioner 76.789 -> 65.728%; State servant 49.210 -> 33.012%. Direct standardization using test income weights and train conditional rates gives 56.610735%. Decomposition (test minus train): composition +0.229663 pp; within-stratum residual -14.488628 pp; total -14.258965 pp. Descriptive one-variable standardization, not causal adjustment or proof of source-policy change. Train-only strata have zero test weight. No TARGET used.

### Previous
All 633,433 non-Approved rows (Canceled 316,319; Refused 290,678; Unused offer 26,436) have all six lifecycle fields null. Among 1,036,781 Approved rows, 39,632 (3.8226%) also have all six null, 997,149 have all six non-null; sentinel states are additional. All five lifecycle sentinel counts occur in Approved. FIRST_DRAWING sentinel 934,444 (90.1294% of Approved). Both interest rates observed only in 5,951 Approved rows. Down payment missing: Approved 36.1118%, Canceled 99.7967%, Refused 69.9489%, Unused offer 9.2374%. Approval status strongly associated with field availability but does not prove loan disbursement or missingness mechanism class.

### Bureau
DAYS_ENDDATE_FACT null: Active 628,638/630,607 (99.6878%), Closed 125/1,079,273 (0.0116%), Sold 4,879/6,527 (74.7510%), Bad debt 11/21. Active has 1,969 non-null and Closed has 125 null; not a deterministic equivalence. Investigate temporal semantics; do not impute a closed date from status.

### Card/POS
Card limit zero: Active 700,153/3,698,436 (18.9311%), Completed 52,837/128,918 (40.9850%); total 753,823. Guard ratios; do not equate zero limit with closed. Card channel-null 19.5139% Active, 17.6895% Completed, 43.7873% Signed. Status explains some variation but not complete mechanism. Rare groups need denominator context.
POS CNT_INSTALMENT null: Active 26/9,151,119, Completed 0/744,883, Approved 2,804/4,917, Signed 20,266/87,260, Returned to store 2,961/5,461. The status condition is strongly associated with missingness. No causal interpretation.

## Selected numeric tails

| Table / column | Median | P95 | P99 | P99.9 | Max |
|---|---:|---:|---:|---:|---:|
| Train income |147150|337500|472500|900000|117000000|
| Test income |157500|360000|517500|900000|4410000|
| Train credit |513531|1350000|1854000|2517300|4050000|
| Test credit |450000|1258650|1864152|2156400|2245500|
| Bureau credit sum |125518.5|1350000|3700916 (rounded)|11021000 (rounded)|585000000|
| Bureau max overdue |0|14220.45|41988.75|211324.2 (rounded)|115987185 (approximate; see CSV)|
| Card DPD |0|0|274|1492|3260|
| POS DPD |0|0|235|2214|4231|

Train income max / p99.9 = 130; bureau credit max / p99.9 about 53.08; bureau max-overdue max / p99.9 about 548.86. Quantiles do not establish number of exceptional rows or data error. For overdue, quantiles are conditional on 591,940 finite rows, not all bureau rows. DPD p95=0 in card and POS; zero mass plus a long right tail. Do not clip automatically; compare raw/log/robust transformations on dev, fit any thresholds on fold training only.

## Disposition

P1.3 targeted quality review closes with explicit restrictions: no automatic cleaning, missingness categories not equivalent, sentinel-aware duration candidate, safe ratios, grouped indicators only where verified, exact duplicates and payment additivity blocked until separately checked. No proof of MCAR/MAR/MNAR, causality, time availability or predictive value. P1.4 next: relative-time field dictionary, sign/sentinel and chronology diagnostics, same-period ambiguity, missing observation timestamps. P1.5: shift beyond availability. Full P1 and validation freeze not approved.
