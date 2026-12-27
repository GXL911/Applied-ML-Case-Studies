# P1.2 — Candidate Key Audit

- Project: HCDR-01 / Home Credit Default Risk
- Data version: `8d51d902f6cc3c0dd6e3b48378b7adc6afa8d3abfa98b17bd273d12ac3f9b654`
- Audit date: 2026-11-25
- Status: **Partial pass — five candidate keys unique in observed data; installments grain unresolved**
- Evidence source: locally executed Polars audit; aggregate output supplied by project operator.

## 1. Method

For each candidate key, the audit measured:
- total row count;
- rows with at least one incomplete key component;
- complete-key row count;
- number of distinct complete key combinations;
- duplicate excess rows, defined as complete-key rows minus distinct complete keys.

For a candidate key with multiplicity three, the group contributes two duplicate excess rows. This metric is not the number of duplicated groups.

## 2. Results

| Table | Candidate key | Rows | Incomplete-key rows | Distinct complete keys | Duplicate excess rows | Result |
|---|---|---:|---:|---:|---:|---|
| bureau | `SK_ID_BUREAU` | 1,716,428 | 0 | 1,716,428 | 0 | UNIQUE IN OBSERVED DATA |
| bureau_balance | `SK_ID_BUREAU + MONTHS_BALANCE` | 27,299,925 | 0 | 27,299,925 | 0 | UNIQUE IN OBSERVED DATA |
| previous_application | `SK_ID_PREV` | 1,670,214 | 0 | 1,670,214 | 0 | UNIQUE IN OBSERVED DATA |
| POS_CASH_balance | `SK_ID_PREV + MONTHS_BALANCE` | 10,001,358 | 0 | 10,001,358 | 0 | UNIQUE IN OBSERVED DATA |
| credit_card_balance | `SK_ID_PREV + MONTHS_BALANCE` | 3,840,312 | 0 | 3,840,312 | 0 | UNIQUE IN OBSERVED DATA |
| installments_payments | `SK_ID_PREV + NUM_INSTALMENT_VERSION + NUM_INSTALMENT_NUMBER` | 13,605,401 | 0 | 12,951,918 | 653,483 | GRAIN REVIEW REQUIRED |

The duplicate excess in `installments_payments` is approximately 4.80% of all rows.

## 3. Interpretation

### 3.1 Five tables

The proposed key combinations for `bureau`, `bureau_balance`, `previous_application`, `POS_CASH_balance`, and `credit_card_balance` are unique in this observed data version, and all key components are populated.

This is empirical uniqueness, not a declaration of database-level constraints or a guarantee about future data versions.

### 3.2 Installments payments

The proposed three-column combination is **not unique**. There are 13,605,401 rows but only 12,951,918 distinct complete combinations, yielding 653,483 duplicate excess rows.

This does not establish data corruption. It also does not tell us how many candidate-key groups are duplicated, their multiplicity distribution, or whether repeated rows represent multiple payment events, exact duplicate records, or another grain detail.

The table's row grain remains **UNRESOLVED** pending a targeted diagnostic of repeated candidate-key groups and payment-event fields.

## 4. Required follow-up

1. Count duplicated candidate-key groups and inspect their multiplicity distribution.
2. Within repeated groups, measure distinct counts for `DAYS_INSTALMENT`, `DAYS_ENTRY_PAYMENT`, `AMT_INSTALMENT`, and `AMT_PAYMENT`.
3. Determine whether repeated rows are exact full-row duplicates or distinct payment events.
4. Inspect a small, non-sensitive sample of repeated groups locally; do not commit row-level records.
5. Decide the correct event grain and aggregation semantics before building installment features.

## 5. Restrictions

- Do not drop duplicate rows at this stage.
- Do not treat the three-column combination as a primary key.
- Do not aggregate installments until the row grain and payment-event semantics are documented.
- Do not claim that the five unique keys establish referential integrity; foreign-key checks are a separate audit.

## 6. Phase decision

P1.2 candidate-key audit is **partially passed**. Five candidate keys are unique in observed data. The installments table is not failed as a dataset; its candidate key and row grain require further investigation. Foreign-key integrity remains pending.
