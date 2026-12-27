# P1.2.1 — Installments grain diagnostic

- Date: 2026-11-25
- Data version: `8d51d902f6cc3c0dd6e3b48378b7adc6afa8d3abfa98b17bd273d12ac3f9b654` (reported dataset version; not rehashed in this run)
- Source: operator-provided aggregate console output from local Polars execution.
- Disposition: candidate key is not a row key; repeated payment-related observations strongly supported; exact event semantics unresolved.

## Observed results

| Metric | Value |
|---|---:|
| Raw rows | 13,605,401 |
| Distinct candidate keys (previous audit) | 12,951,918 |
| Repeated candidate-key groups | 640,905 |
| Rows in repeated groups | 1,294,388 |
| Duplicate excess rows | 653,483 |
| Groups with multiple non-null payment dates | 640,238 |
| Groups with more than one distinct four-field payload | 640,905 |
| Missing payment dates in repeated groups | 0 |
| Missing payment amounts in repeated groups | 0 |
| Maximum multiplicity | 12 |

Candidate key: SK_ID_PREV + NUM_INSTALMENT_VERSION + NUM_INSTALMENT_NUMBER.
Payload: DAYS_INSTALMENT, DAYS_ENTRY_PAYMENT, AMT_INSTALMENT, AMT_PAYMENT.

## Multiplicity distribution (repeated groups only)

| Rows per group | Groups |
|---:|---:|
| 2 | 629,210 |
| 3 | 11,000 |
| 4 | 578 |
| 5 | 70 |
| 6 | 34 |
| 7 | 7 |
| 8 | 4 |
| 9 | 1 |
| 12 | 1 |

Reconciliation: sum of group counts = 640,905; weighted sum = 1,294,388; excess = 653,483. Both previous and current audit reconcile. Repeated groups represent 4.95% of distinct candidate keys and 9.51% of raw rows. 98.18% of repeated groups have multiplicity two; 99.90% have multiple payment dates.

## Findings and limitations

- All repeated groups have at least two distinct payload combinations. This rules out every row in any repeated group being identical on those four fields, but does NOT rule out identical rows within a mixed group. SK_ID_CURR was not included in the payload.
- 667 repeated groups do not have multiple payment dates; payment dates are non-null in those groups. They need not be errors.
- The console display truncated the counts of groups with multiple schedule dates, schedule amounts and payment amounts. Retrieve the complete local CSV before adjudicating schedule stability.
- Repeated observations are consistent with multiple payments per candidate installment. They do not prove unique payment-event identity, additive transaction amounts, or absence of reversals/cumulative records.
- Preserve raw rows; do not deduplicate on the candidate key, sum scheduled amounts per raw row, or sum payments as a validated financial ledger before checking semantics.
- Final grain and monetary aggregation policy remain unresolved. Foreign-key and applicant consistency checks may proceed independently.

## Next actions

1. Read the full p1_2_installments_group_summary.csv; inspect field dictionary descriptions.
2. Quantify exact full-row duplicate excess and mixed groups if needed; inspect payment amounts locally against schedule amounts for stable schedules, with null/negative handling and as-of cutoff.
3. Run P1.2.2 FK integrity audit, including direct applicant links and SK_ID_PREV-to-SK_ID_CURR consistency.
4. Decide event-level versus installment-level feature definitions during grain/temporal review; no automatic deduplication.
