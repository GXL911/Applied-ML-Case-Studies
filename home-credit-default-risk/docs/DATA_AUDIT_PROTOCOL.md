# Data Audit Protocol

Version: HCDR-DATA-v1.0  
Status: Required before feature engineering

## 1. Audit objectives

Establish what each file represents, what one row means, how records relate, which fields are missing or anomalous, and whether each feature is valid at the intended prediction time.

## 2. Expected source inventory

| File | Expected grain | Candidate key / relation |
|---|---|---|
| application_train.csv | one labelled current application | SK_ID_CURR |
| application_test.csv | one unlabelled current application | SK_ID_CURR |
| bureau.csv | one external credit record | SK_ID_BUREAU; applicant FK SK_ID_CURR |
| bureau_balance.csv | one monthly status per bureau record | SK_ID_BUREAU + MONTHS_BALANCE (verify) |
| previous_application.csv | one previous application | SK_ID_PREV; applicant FK SK_ID_CURR |
| POS_CASH_balance.csv | one monthly POS/cash record | SK_ID_PREV + MONTHS_BALANCE (verify) |
| credit_card_balance.csv | one monthly card record | SK_ID_PREV + MONTHS_BALANCE (verify) |
| installments_payments.csv | one instalment/payment event | candidate composite key; verify duplicates |
| HomeCredit_columns_description.csv | one dictionary entry | field-name semantics |
| sample_submission.csv | one test prediction row | SK_ID_CURR |

Expected row and column counts from historical descriptions are reference checks only. Record actual local values and investigate discrepancies.

## 3. Provenance and integrity

- Record official source URL, retrieval timestamp, archive/file names, byte sizes, and SHA-256.
- Preserve downloaded originals as read-only.
- Record Python/library versions and extraction method.
- Verify archive integrity and CSV parse success.
- Never place raw data or row-level derived data in Git.

## 4. Schema and grain

For every file:
- actual row and column count;
- column names, types, and nullability;
- candidate primary key and uniqueness rate;
- duplicate rows and duplicate-key counts;
- min/max and representative values for numeric/date-like fields;
- category cardinality and rare levels;
- documented grain and unresolved ambiguity.

Do not assume a candidate key is unique merely because its name resembles an ID.

## 5. Referential integrity and joins

For each relationship:
- count child rows;
- count distinct parent keys;
- count unmatched foreign keys;
- calculate match coverage;
- inspect null foreign keys;
- verify expected one-to-many or many-to-one cardinality;
- record row count before and after every join.

Do not join raw one-to-many tables directly to the application table. Aggregate at the child entity grain, then to SK_ID_CURR, then join the one-row-per-applicant result.

Required invariant after final feature assembly:
- exactly one row per SK_ID_CURR;
- no unexpected row multiplication;
- target and identifier alignment preserved.

## 6. Missingness and anomalies

For each column report:
- missing count and rate;
- zero count and rate;
- unique count;
- quantiles and range;
- suspicious sentinels;
- invalid or impossible values;
- category values such as XNA;
- missingness association with TARGET on labelled development data.

Do not automatically convert sentinel values such as 365243 to missing without field-specific semantic review. Distinguish zero, missing, unknown, not applicable, and sentinel encodings.

## 7. Temporal and point-in-time audit

For each relative-time field:
- inspect the official field definition;
- record units and reference event;
- profile sign, range, sentinel values, and missingness;
- determine whether it describes an event before or after the current application;
- distinguish planned contractual dates from realised future outcomes;
- document whether the field could be known at application time.

Do not infer temporal availability from sign alone. Where the dataset's relative-time convention or event chronology is ambiguous, mark the field **UNRESOLVED** and exclude it from the strict point-in-time feature set until resolved.

Maintain two explicitly named feature tracks if necessary:
1. **Competition-reproduction track:** follows the competition's published data convention.
2. **Point-in-time track:** includes only fields defensibly available at the prediction cutoff.

Never present the first as proof of real-world deployment validity.

## 8. Target and distribution audit

- Confirm TARGET values and positive/negative counts.
- Check duplicate SK_ID_CURR across labelled and test sets.
- Compare train/test feature distributions.
- Check category levels absent from one split.
- Inspect ID ordering, but do not treat ID as time without evidence.
- Quantify missingness and distribution shift.
- Record whether the official train/test construction supports the proposed validation design.

## 9. Resource audit

Record:
- compressed and extracted sizes;
- read time;
- peak RAM;
- intermediate Parquet size;
- aggregation runtime;
- storage budget;
- chosen chunking/engine.

Prefer Polars or DuckDB for large files. Keep transformations deterministic and tested.

## 10. Required outputs

- data inventory;
- schema report;
- key/duplicate report;
- referential-integrity report;
- missingness/anomaly report;
- temporal availability register;
- train/test drift report;
- resource benchmark;
- unresolved issue list;
- signed-off P1 gate decision.

## 11. P1 exit criteria

P1 passes only when every source file has an audited grain and schema, critical joins have measured coverage and cardinality, unresolved time semantics are explicitly isolated, raw data is protected, and all material anomalies have a disposition (resolved, accepted with rationale, or blocked).
