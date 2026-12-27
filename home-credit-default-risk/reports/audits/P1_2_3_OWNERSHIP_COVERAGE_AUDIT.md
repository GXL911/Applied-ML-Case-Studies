# P1.2.3 — Ownership, source coverage and installment follow-up

Date: 2026-11-25. Data version: 8d51d902f6cc3c0dd6e3b48378b7adc6afa8d3abfa98b17bd273d12ac3f9b654 (operator-reported; not independently rehashed).
Evidence: operator console output of hcdr.ownership_audit and complete installment summary CSV text. Local pytest 8/8; Ruff passes. Raw data not accessible to reviewer.

## Ownership

| Scope | Distinct previous IDs | Conflicting IDs | Maximum owners | Incomplete distinct pairs |
|---|---:|---:|---:|---:|
| previous | 1670214 | 0 | 1 | 0 |
| pos | 936325 | 0 | 1 | 0 |
| card | 104307 | 0 | 1 | 0 |
| installments | 997752 | 0 | 1 | 0 |
| all_sources | 1719013 | 0 | 1 | 0 |
| all_sources_orphan_prev | 48799 | 0 | 1 | 0 |

The observed functional dependency SK_ID_PREV -> SK_ID_CURR holds across these four tables, including IDs absent from previous_application. Union size reconciles: 1,670,214 + 48,799 = 1,719,013. The additional IDs represent 2.8388% of the observed union. This is not proof of natural-person identity or unseen-data constraints.

## Source coverage by split (applicant/application-ID level, no target used)

| Source | Train covered / 307511 | Test covered / 48744 | Train % | Test % | Test - Train pp |
|---|---:|---:|---:|---:|---:|
| bureau | 263491 | 42320 | 85.6851 | 86.8209 | 1.1359 |
| previous | 291057 | 47800 | 94.6493 | 98.0634 | 3.4141 |
| pos | 289444 | 47808 | 94.1248 | 98.0798 | 3.9550 |
| card | 86905 | 16653 | 28.2608 | 34.1642 | 5.9034 |
| installments | 291643 | 47944 | 94.8399 | 98.3588 | 3.5189 |
| pos_orphan_prev | 27784 | 5746 | 9.0351 | 11.7881 | 2.7530 |
| card_orphan_prev | 9163 | 2205 | 2.9797 | 4.5236 | 1.5439 |
| installments_orphan_prev | 29748 | 5479 | 9.6738 | 11.2404 | 1.5666 |

Orphan coverage is proportion of all application IDs in that split with at least one orphan previous ID in the given source. It is not the row orphan rate. Bureau balance applicant coverage was not measured by this script. All five main source counts reconcile with P1.2.2. Evidence demonstrates empirical source-availability shift, not concept shift, target shift, temporal split, or CV invalidity. P1.5 should profile other features and run target-free adversarial validation with ID exclusion and out-of-fold evaluation; no test-domain tuning against the leaderboard.

## Installment follow-up (supersedes truncated output limitation)

| Metric | Value |
|---|---:|
| duplicate_key_groups | 640905 |
| rows_in_duplicate_groups | 1294388 |
| max_group_multiplicity | 12 |
| groups_multiple_payment_dates | 640238 |
| groups_multiple_payment_amounts | 638836 |
| groups_multiple_schedule_dates | 0 |
| groups_multiple_schedule_amounts | 0 |
| groups_identical_payload | 0 |
| groups_distinct_payload | 640905 |
| null_payment_date_rows | 0 |
| null_payment_amount_rows | 0 |
| duplicate_excess_rows | 653483 |

99.896% of repeated groups have different payment dates; 99.677% have different payment amounts. No repeated group has more than one distinct non-null scheduled date or amount. This strongly supports a schedule versus payment-record distinction. The prior aggregation dropped null schedule values before counting unique values; missing schedule fields remain unchecked. All repeated groups have distinct payloads but some mixed groups could contain exact duplicate rows. Payment additivity, reversals/cumulative amounts and time eligibility remain unverified.

## Disposition

Ownership gate passes on observed data. Accept D-0007 structural join policy with a union-of-observed-IDs spine and explicit source flags; no raw data changed. Structural P1.2 review may close with tracked exceptions: unmapped bureau balance isolated, installment monetary/event semantics blocked until P1.3/P1.4, train/test shift tracked for P1.5. Do not freeze validation yet. Full P1 is not passed.
