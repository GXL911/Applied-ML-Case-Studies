# P3B — direct relational feature batch

Run from home-credit-default-risk: git pull --ff-only; python -m hcdr.run_p3b.
Preserve reviewed P2 and P3A reports and OOF artifacts. Hashes and frozen assignments verified; E004A OOF metrics replayed locally. No new split, model search, early stopping, holdout evaluation or test predictions. Same 1200-tree config and software versions. E004C is numerical AUC best; E004A selected as simpler control given C-A +.0000804 AUC with mixed secondary metrics and 2/5 improving folds.

| Experiment | History block added to 128-column E004A |
|---|---|
| E005 | Bureau snapshot |
| E006 | Bureau balance |
| E007 | Previous application |
| E008 | POS monthly |
| E009 | Credit card monthly |
| E010 | Installment payment-record timing |
| E011 | All six blocks |

35 fits, same five folds. Independent blocks, not a greedy sequential pipeline. E006 requires eligible Bureau IDs for ownership, but does not include Bureau snapshot numeric features. E011 tests combined value; individual deltas are not additive or causal.

## Registry and constraints

All blocks direct group-by SK_ID_CURR, one row per application. Before aggregation restrict to development IDs, apply conservative relative-time predicates, no labels in history blocks. No many-to-many joins. Bureau balance maps via unique eligible SK_ID_BUREAU; unmapped records cannot enter. POS/card/installments use verified direct owner IDs including missing previous-parent IDs. No metadata imputation or automatic dedup. Raw history never modified. Negative date/month predicates exclude null and nonfinite; actual information arrival not certified. No application deletion.

Every block has ROWS (eligible raw records), ENTITIES (distinct Bureau or Previous IDs), AVAILABLE (eligible rows >0). All explicit counts are zero when absent; value summaries/rates remain null. For each listed numeric field: finite mean, max, count (N). Rates average valid observations only; no valid denominator -> null. Direct monthly statistics weight observed records, not loans equally. Source units unchanged.

- BUR: DAYS_CREDIT and DAYS_CREDIT_UPDATE <0 required. DAYS_CREDIT, AMT_CREDIT_SUM, AMT_CREDIT_SUM_DEBT, AMT_CREDIT_SUM_OVERDUE, CREDIT_DAY_OVERDUE; Active/Closed proportions among nonnull statuses, positive overdue days among finite values. No ambiguous end dates.
- BB: MONTHS_BALANCE <0, eligible mapped parent. Month stats, share of status 1–5 among numeric status 0–5, C and X proportions among nonnull statuses, count of numeric statuses. Numeric status is ordinal source code; do not infer exact days.
- PREV: DAYS_DECISION <0. Decision date, application/credit/annuity/down-payment amount; Approved/Refused/Canceled/Unused offer shares of nonnull statuses. No ambiguous lifecycle fields.
- POS: MONTHS_BALANCE <0. Month, SK_DPD, SK_DPD_DEF, CNT_INSTALMENT, CNT_INSTALMENT_FUTURE; positive DPD rate.
- CARD: MONTHS_BALANCE <0. Month, SK_DPD, SK_DPD_DEF, AMT_BALANCE, AMT_CREDIT_LIMIT_ACTUAL, AMT_TOTAL_RECEIVABLE; positive DPD rate. No monetary time-sums.
- INST: both actual and scheduled days <0, finite. Actual day and signed payment lag (actual minus scheduled); early and late record rates. No money, no settlement claim, no dedup, no schedule-completion inference. Missing payment rows excluded only from this realized-timing block. Raw records may represent partial payments.

Numeric aggregation excludes nonfinite values, no clipping or unverified field-specific recodes. Count/availability reflect eligible records, not proven events. No use of later observation dates or unverified PIT claims. These are initial conservative candidate representations; more elaborate features deferred. Report raw vs eligible application coverage for five directly mapped blocks and eligible coverage for BB (raw mapped BB development coverage not recomputed here).

## Evaluation

Primary pooled OOF AUC vs E004A; AP/log loss/Brier, fold deltas, raw and eligible availability slices (each class >=20 for metrics). No automatic promotion based on tiny AUC deltas. Full feature names/missing counts and resource times in JSON. Keep artifacts/experiments/P3B-<run_id>/oof.parquet local. Upload only reports/audits/p3b_relational_summary.json. Five synthetic tests cover filtering, zero vs null, rate denominator, parent mapping and installment timing. Actual tests/fit pending.

Next P3C: two-level aggregation vs direct, time-window representations, matched conservative/competition comparison (including coverage and feature deltas), selected family combinations; domain-score stress and calibration later. No claim of test performance.
