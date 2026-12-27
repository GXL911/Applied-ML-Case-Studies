# P1.3A — Column quality profile: independent review

Date: 2026-11-25. Data version: 8d51d902f6cc3c0dd6e3b48378b7adc6afa8d3abfa98b17bd273d12ac3f9b654 (reported earlier; not independently rehashed).
Evidence: operator-uploaded p1_3_column_profile.csv and p1_3_table_summary.csv. Reviewed all 338 rows / 23 columns with pandas. Raw records unavailable to reviewer. No new local pytest output supplied in this turn.

## Reconciliation

- 338 unique table/column pairs across eight tables; 167 have missing rows, 76 >=50% missing, none 100%.
- Rebuilt every summary column from profiles; all eight summaries agree (floating-point rounding tolerance).
- missing_rows = null_rows + nan_rows (where not applicable NaN count treated as zero). All rates equal missing_rows / rows * 100.
- For fields with numeric sign counts, zero + negative + positive + missing + infinite = rows.
- Parsed NaN and infinity counts zero; raw NA/NaN/empty tokens may already be normalized. All quantile columns empty (not run).
- Application train/test 121 common columns including ID, excluding TARGET; inferred dtypes match.
- No target association analysis; no cleaning or feature selection.

| Table | Columns | With missing | >=50% | Max missing % |
|---|---:|---:|---:|---:|
| application_train |121|67|41|69.8723|
| application_test |121|64|29|68.7162|
| bureau |17|7|2|71.4735|
| bureau_balance |3|0|0|0|
| previous_application |37|16|4|99.6437|
| POS |8|2|0|0.2608|
| card |23|9|0|19.9981|
| installments |8|2|0|0.021352|

## Material findings

### Q01 — Application co-missingness hypotheses and split shift (high)
14 housing AVG/MODE/MEDI triplets each have equal missing counts within both splits, e.g. COMMONAREA 214865 train / 33495 test. Six AMT_REQ_CREDIT_BUREAU windows each have 41519 / 6049 missing; four social-circle fields each 1021 / 29. Equal marginals do not prove row-level co-missingness. Check mask equality, not correlation of aggregate percentages. OWN_CAR_AGE 65.9908% / 66.2892%; test conditional on FLAG_OWN_CAR.
Of 121 shared columns, 63 have lower missing rates in test, 4 higher, 54 equal; 12 cross the >=50% threshold from train to test. EXT_SOURCE_1 56.3811% / 42.1221% (-14.2590 pp), EXT_SOURCE_2 0.2146% / 0.0164%, EXT_SOURCE_3 19.8253% / 17.7827%. No automatic deletion, no assumption that EXT_SOURCE scores are observed at decision time; audit semantics. Test 11 FLAG_DOCUMENT fields are constant zero while train has both values (2,10,12,13,14,15,16,17,19,20,21). FLAG_DOCUMENT_16 has 3053 positives in train. Record support shift for P1.5. Never select features just because test is constant. Training-only fit and locked holdout policy remain.

### Q02 — DAYS_EMPLOYED special code (high)
Train 55374 / 307511 = 18.0072%; test 9274 / 48744 = 19.0259% equal 365243. Every positive DAYS_EMPLOYED value is 365243; ORGANIZATION_TYPE XNA counts exactly match in each split. Marginal equality is not proof of same-row match or cause. Candidate representation: raw unchanged; separate flag and cleaned duration after field semantic review; don't include sentinel in duration arithmetic. Verify co-occurrence and income type strata.
Train CODE_GENDER XNA 4, NAME_FAMILY_STATUS Unknown 2. Keep as explicit categories for review, not automatic row deletion.

### Q03 — Previous lifecycle and category codes (high)
Both interest-rate fields 1664263 missing (99.6437%); 5951 observed each. AMT_DOWN_PAYMENT / RATE_DOWN_PAYMENT 895844 each (53.6365%). Five DAYS lifecycle fields + NFLAG_INSURED_ON_APPROVAL each 673065 missing (40.2981%). Assess joint masks and condition on NAME_CONTRACT_STATUS, not automatic high-missingness drop.
| Field | 365243 count | Other positive count |
|---|---:|---:|
| DAYS_FIRST_DRAWING |934444|0|
| DAYS_FIRST_DUE |40645|0|
| DAYS_LAST_DUE_1ST_VERSION |93864|224392|
| DAYS_LAST_DUE |211221|0|
| DAYS_TERMINATION |225913|0|
DAYS_FIRST_DRAWING has only 62705 non-null non-sentinel rows. Future scheduled maturity is not equivalent to future realized events. Field-level time semantics must be reviewed. NAME_CASH_LOAN_PURPOSE XNA 677918, XAP 922661; CODE_REJECT_REASON XAP 1353093, XNA 5244. Markers remain explicit, not generic null. Check status-conditional frequencies.

### Q04 — Bureau and behavioral tables (medium/high)
Bureau AMT_ANNUITY 71.4735% missing, AMT_CREDIT_MAX_OVERDUE 65.5133%, DAYS_ENDDATE_FACT 36.9170%; test CREDIT_ACTIVE conditional missingness. DAYS_CREDIT_UPDATE 17 positive rows (max 372), DAYS_CREDIT_ENDDATE 602603 positive; audit event vs plan availability. Negative debt 8418 and limit 351; do not clamp without semantics.
Card 6 channel-specific drawing amount/count fields each 749816 missing (19.5249%); AMT_INST_MIN_REGULARITY and CNT_INSTALMENT_MATURE_CUM each 305236 (7.9482%); AMT_PAYMENT_CURRENT 767988 (19.9981%). Check row-level masks/status. AMT_BALANCE negative 2345; AMT_RECIVABLE negative 109338; AMT_TOTAL_RECEIVABLE negative 109330; negative accounting values not automatically errors. Zero limits 753823; ratio denominators must be guarded.
POS installment count fields missing 26071 and 26087; not equal, joint mask unknown. MAX SK_DPD 4231; verify distribution/status before outlier treatment.
Bureau balance has no column missing but 3120184 unmapped rows from P1.2; column completeness does not imply referential completeness. MONTHS_BALANCE=0 in 610965 rows; decision-day availability unresolved.

### Q05 — Installments grain update (high)
DAYS_INSTALMENT and AMT_INSTALMENT have zero parsed missing across all 13605401 rows, resolving the prior schedule-null limitation. DAYS_ENTRY_PAYMENT and AMT_PAYMENT each 2905 missing (0.021352%); their masks may differ. P1.2 repeated groups have no missing actual date/amount, so missing actual fields occur in singleton candidate groups. All observed schedule days and actual payment days negative (max -1); this supports prior-event interpretation but not a proof of availability. AMT_INSTALMENT zero 290, AMT_PAYMENT zero 1440; no observed negatives. Exact full-row duplicates and amount additivity not established. Guard ratios against zero denominator; no raw-key deduplication.

### Q06 — Extreme values / support (medium)
Train AMT_INCOME_TOTAL max 117000000 versus test 4410000; min 25650 / 26941.5. Bureau AMT_CREDIT_SUM max 585000000; card SK_DPD max 3260. These are flags, not verified errors. Need quantiles and frequency/conditional context before transformation or clipping. No automatic outlier removal.

## Disposition
P1.3A profile and internal reconciliation PASS. P1.3 remains open. Next targeted P1.3B: joint missing masks, conditional rates, schedule/actual payment missingness, focused quantiles; field dictionary review and temporal audit separately. No model fit, no target access, no raw data export. Full P1 and validation freeze not approved.
