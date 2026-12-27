# P1 final review — conditional closure

Date: 2026-11-25. Operator run commit: be99598800bda59384ae1fc827bbcc540d6b3014.
Data version: 8d51d902f6cc3c0dd6e3b48378b7adc6afa8d3abfa98b17bd273d12ac3f9b654.
Evidence: operator-uploaded p1_final_gate.json plus p1_5b_domain_folds.csv and p1_5b_domain_importance.csv. Reviewer independently read all three, recomputed both CSV SHA-256 values and matched report index, reconciled all 12 fold records and all 80 embedded top-gain records. 384 importance records, unique feature/scenario counts as specified, gain sums approximately one. Raw data not available to reviewer.

## P1.5 results

| Domain scenario | Pooled OOF AUC | Mean fold AUC | Fold SD | AP | Log loss |
|---|---:|---:|---:|---:|---:|
| history_flags_only | .5551626862 | .5555600024 | .0027079254 | .1644961047 | .3944017448 |
| availability_only | .6145464140 | .6147630441 | .0020363903 | .2091067841 | .3867615344 |
| application_raw | .8599689864 | .8600023901 | .0017654774 | .4876703984 | .2941739177 |
| application_plus_history | .8625296613 | .8625521219 | .0018473638 | .4944493817 | .2925079906 |

All 356255 observations OOF per scenario, 48744 positive domain labels, AP chance reference .1368233428. Shared 3 folds: 118752, 118752, 118751; 16248 test rows each. Application plus history vs raw AUC +.002560675. No risk TARGET in domain fitting. Gain is descriptive, not causal attribution or risk feature relevance. Negative categorical code warning expected under the stated missing/unknown encoding contract. Same printed metrics in two operator runs; no full artifact comparison across runs.

Marginal profiles: 104 numeric, 16 categorical. Largest numeric KS: AMT_REQ_CREDIT_BUREAU_QRT .258065; MON .156221; AMT_CREDIT .116153; AMT_GOODS_PRICE .112771; FLAG_EMAIL .105926. Largest categorical TV: NAME_CONTRACT_TYPE .086207. EXT_SOURCE_1 missing delta -14.258965 pp but observed-value KS .017241. Eleven document flags constant only in test. Application raw top normalized gain: QRT .163021, AMT_CREDIT .143241, MON .138806, AMT_ANNUITY .128281, AMT_GOODS_PRICE .077006, NAME_CONTRACT_TYPE .072269, FLAG_EMAIL .064525; top four .5733484, top seven .7871487. Availability-only leading gain missing_EXT_SOURCE_1 .358028. These are distribution diagnostics, not evidence of concept shift, causal mechanisms, or performance on test TARGET.

## Final gate evidence and disposition

Operator gate: CONDITIONAL_PASS_PENDING_REVIEW, terms attestation true, original manifest flag false (attestation supersedes it for this run; not independently verified reading). 10 file hashes reverified by operator, exact observed fingerprint; 2,684,261,617 bytes. 307511 labelled, 48744 test, 24825 positives (8.07288%). 31 tests and Ruff passed; tracked changes empty. Report index 19 files, 1215 aggregate records; historical reports not all independently re-executed or bound to a prior run fingerprint. Resource probe: three-column bureau read .064445 s; count aggregation .018122 s; temporary parquet .267974 s, 10,302,808 bytes; process peak RSS 505,114,624 bytes (~481.7 MiB), free disk ~224.43 GiB. Domain subprocess 30.196 s; probe is not peak resource use of domain or P3 pipeline. Original retrieval timestamp and compressed archive size unknown.

Reviewer decision: CONDITIONAL_PASS for P1 research use, not production/credit decision certification. P1.5A/B complete; P1.6 review complete. Keep raw immutable, isolate unmapped bureau rows, enforce conservative relative-time filters before aggregation, block installment monetary sums and unverified dedup, no production PIT claim. Target-conditioned audit deferred to development. All-column exact duplicates/quantiles/raw token semantics and true-person grouping unresolved; require relevant field-level checks before P3 use. Preserve random stratified primary CV as within-labelled-distribution estimate; prespecify source/missingness/loan-type subgroup diagnostics and separate domain-score sensitivity (not automatic reweighting). P2 exact assignments must be materialized and validated before fitting. No holdout or leaderboard selection.
