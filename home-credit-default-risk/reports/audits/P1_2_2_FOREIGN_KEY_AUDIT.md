# P1.2.2 — Foreign-key integrity audit

- Date: 2026-11-25
- Data version: 8d51d902f6cc3c0dd6e3b48378b7adc6afa8d3abfa98b17bd273d12ac3f9b654 (operator-reported; not independently rehashed)
- Evidence: operator-uploaded aggregate p1_2_foreign_key_audit.csv from hcdr.relational_audit; CSV arithmetic independently reconciled.
- Disposition: audit executed; four incomplete intermediate relationships require explicit handling.

| Child -> parent | Child rows | Matched rows | Orphan rows | Distinct child keys | Orphan keys | Parent coverage % |
|---|---:|---:|---:|---:|---:|---:|
| bureau -> application | 1716428 | 1716428 | 0 | 305811 | 0 | 85.8405 |
| bureau_balance -> bureau | 27299925 | 24179741 | 3120184 | 817395 | 43041 | 45.1143 |
| previous_application -> application | 1670214 | 1670214 | 0 | 338857 | 0 | 95.1164 |
| POS -> previous | 10001358 | 9660797 | 340561 | 936325 | 37422 | 53.8196 |
| POS -> application | 10001358 | 10001358 | 0 | 337252 | 0 | 94.6659 |
| card -> previous | 3840312 | 2757496 | 1082816 | 104307 | 11372 | 5.5643 |
| card -> application | 3840312 | 3840312 | 0 | 103558 | 0 | 29.0685 |
| installments -> previous | 13605401 | 12354575 | 1250826 | 997752 | 38847 | 57.4121 |
| installments -> application | 13605401 | 13605401 | 0 | 339587 | 0 | 95.3213 |

All null foreign-key row counts are zero. For the three matched previous-application links, owner_missing_rows = owner_mismatch_rows = 0; matched rows equal owner_consistent_rows. This does NOT validate ownership consistency for orphan previous IDs. All nine row/key/parent reconciliations pass.

## Differential multiplicity

| Table | Orphan row % | Orphan key % | Rows per orphan key | Rows per matched key |
|---|---:|---:|---:|---:|
| bureau_balance | 11.4293 | 5.2656 | 72.4933 | 31.2257 |
| POS | 3.4051 | 3.9967 | 9.1006 | 10.7473 |
| card | 28.1960 | 10.9024 | 95.2177 | 29.6712 |
| installments | 9.1936 | 3.8935 | 32.1988 | 12.8840 |

Total 5,794,387 rows fail their intermediate-parent match, counting each table once. Of these, 2,674,203 rows in POS/card/installments have a valid direct application link. Bureau_balance has no direct applicant key; 3,120,184 rows cannot be safely assigned using supplied bureau mapping.

Observed multiplicity differences indicate selection on record count, not a proven missingness mechanism, account age, delinquency difference, or target effect.

## Provisional join contract

- bureau and previous_application: aggregate by SK_ID_CURR.
- bureau_balance: join only mapped bureau IDs to bureau, aggregate to applicant; isolate unmapped rows from applicant features, retain raw data and audit counts. Never fabricate owner mappings.
- POS/card/installments: preserve direct SK_ID_CURR as the applicant link; do not require previous_application match for source-only aggregation. For within-loan aggregation use (SK_ID_CURR, SK_ID_PREV) until global cross-source ownership is verified. Use left join to attach optional previous metadata and explicit match flag; matched-only features are a separate population. Do not imply time eligibility or installment amount additivity.
- Final application-level assembly must preserve row counts and unique SK_ID_CURR. Unreferenced parent keys mean no observed child in this extract, not necessarily no historical activity.
- Before accepting this contract, test whether a previous ID maps to multiple applicants within or across sources, including orphan IDs. Profile source coverage separately in train and test without targets. Confirm installment grain and temporal semantics independently.

## Evidence boundaries

Ruff passed locally per operator output. New synthetic pytest result not supplied in this turn. This is not a P1 gate pass or validation freeze. No raw data or row-level identifiers are archived.
