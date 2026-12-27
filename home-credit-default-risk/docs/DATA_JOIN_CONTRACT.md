# HCDR Data Join Contract v1.1

Status: structurally accepted for the observed data version (2026-11-25), feature/time eligibility pending P1.3/P1.4. Supersedes the provisional join handling in D-0007; no feature results implied.

- Application spine: 356,255 unique SK_ID_CURR across train and test. Preserve split membership and input row count. Never merge TARGET into historical tables.
- Bureau: 1,716,428 observed unique SK_ID_BUREAU; direct owner link to application complete.
- Bureau balance: observed key (SK_ID_BUREAU, MONTHS_BALANCE); 3,120,184 rows lack an observed bureau owner mapping. Preserve raw rows and isolate from applicant features. Never infer owners.
- Previous entity spine: union distinct (SK_ID_PREV, SK_ID_CURR) from previous_application, POS_CASH_balance, credit_card_balance, installments_payments. Observed size 1,719,013, including 48,799 IDs without previous_application metadata. Verify non-null keys, one owner per previous ID and all owners in application on each rebuild. Store HAS_PREVIOUS, HAS_POS, HAS_CARD, HAS_INSTALLMENTS flags; missing metadata is null, not invented.
- POS and card: observed monthly key (SK_ID_PREV, MONTHS_BALANCE). Source-only aggregation may preserve direct owner links, including IDs missing previous metadata. Optional parent attributes use left joins with match flag.
- Installments: candidate grouping key (SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER); not a raw-row key. Stable non-null schedule values within repeated groups support schedule/payment separation. Preserve rows. Monetary sums, exact duplicate policy and time eligibility remain blocked.
- Aggregate historical sources before joining to application. Enforce one output row per SK_ID_CURR, no row multiplication, no unmatched output keys, no label misalignment. No raw many-to-many joins.
- All source flags describe observation in this extract, not a verified absence/presence of real-world products. No flag is automatically point-in-time valid.
- Train/test source coverage shift is tracked in P1.5; validation remains proposed. Do not infer temporal ordering from IDs.
- The spine is a planned P3 implementation, not an existing generated table.

Evidence: reports/audits/P1_2_CANDIDATE_KEY_AUDIT.md, P1_2_1_INSTALLMENTS_GRAIN_DIAGNOSTIC.md, P1_2_2_FOREIGN_KEY_AUDIT.md, P1_2_3_OWNERSHIP_COVERAGE_AUDIT.md.
