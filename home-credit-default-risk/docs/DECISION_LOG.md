# Decision Log

Append-only record. Do not rewrite historical decisions; supersede them with a new entry.

## D-0001 — Project scope

- Date: 2026-11-25
- Status: ACCEPTED
- Decision: Treat Home Credit Default Risk as the first complete Kaggle research project, from data audit through final research report.
- Rationale: The multi-table structure enables research into data engineering, feature representation, validation, and tabular modeling.
- Consequences: No modeling begins before data audit and validation gates.

## D-0002 — Repository data policy

- Date: 2026-11-25
- Status: ACCEPTED
- Decision: Raw competition data and row-level derived artifacts remain local and are excluded from Git.
- Rationale: Data rights, repository hygiene, and reproducibility metadata should be separated.
- Consequences: Track hashes, schemas, manifests, code, and aggregate reports only.

## D-0003 — Proposed validation design

- Date: 2026-11-25
- Status: PROPOSED — pending P1 review
- Decision: Start from a stratified 80/20 development/locked-holdout split with five-fold stratified CV inside development; seed 2026.
- Rationale: Provides development iteration and a one-time final confirmation set.
- Open checks: repeated entities, duplicate IDs, official train/test construction, defensible temporal structure, and feature availability.
- Consequences: Do not generate model results until the protocol is frozen after audit.

## D-0004 — CPU-first processing

- Date: 2026-11-25
- Status: ACCEPTED
- Decision: Use CPU-first tabular processing with Polars/DuckDB, Parquet, scikit-learn, and LightGBM; add CatBoost for comparison.
- Rationale: Initial bottleneck is multi-table data processing, not neural-network acceleration.
- Consequences: Record RAM, IO, and runtime before considering GPU use.

## Open decisions

- Exact local Python version and lockfile tool.
- Whether any duplicate/group structure requires a group-aware split.
- Final competition-reproduction vs point-in-time feature inclusion rules.
- Whether optional XGBoost or Optuna is justified after baseline.


## D-0005 — P1.2 candidate-key audit disposition

- Date: 2026-11-25
- Status: ACCEPTED — partial audit disposition
- Decision: Record five candidate keys as unique in the observed data version. Keep the `installments_payments` row grain unresolved because the proposed three-column key has 653,483 duplicate excess rows.
- Rationale: Candidate-key multiplicity does not by itself prove corruption; repeated rows may represent distinct payment events. The supplied audit does not yet measure duplicated groups or distinguish exact duplicates from distinct payment records.
- Consequences: Do not deduplicate or aggregate `installments_payments` until targeted group-level diagnostics are complete. Foreign-key integrity remains a separate pending audit.
- Evidence: `reports/audits/P1_2_CANDIDATE_KEY_AUDIT.md`.

## D-0006 — Installments repeated-observation diagnostic

- Date: 2026-11-25
- Status: ACCEPTED — provisional structural interpretation, financial semantics unresolved
- Evidence: 640,905 repeated candidate-key groups; 1,294,388 rows in these groups; 640,238 groups have multiple non-null payment dates; all repeated groups have multiple distinct four-field payloads. Multiplicity distribution reconciles with the prior 653,483 duplicate excess rows.
- Decision: preserve raw records; do not deduplicate on the candidate installment key. Treat it as a grouping key, not a row primary key. Proceed with FK integrity independently.
- Limitations: console omitted schedule-date/amount and payment-amount counts; mixed groups may still contain exact duplicate rows; payment additivity and point-in-time eligibility are not established.
- Evidence report: reports/audits/P1_2_1_INSTALLMENTS_GRAIN_DIAGNOSTIC.md.
- Next executable audit: python -m hcdr.relational_audit; synthetic tests added, execution pending in project environment.

## D-0007 — Intermediate-parent gaps and provisional join policy

- Date: 2026-11-25
- Status: PROPOSED — evidence-backed, pending cross-source ownership checks and temporal review
- Evidence: all five direct applicant relationships have 100% child-row match; four intermediate relationships have orphan rows (bureau_balance 3,120,184; POS 340,561; card 1,082,816; installments 1,250,826). Matched POS/card/installment rows show zero parent-owner mismatches. The uploaded aggregate CSV reconciles row, key and parent counts.
- Decision: preserve source-only POS/card/installment records through their direct applicant keys; use (SK_ID_CURR, SK_ID_PREV) for provisional within-loan grouping; optional previous metadata must be joined without silently dropping records. Isolate bureau_balance rows that lack a bureau owner mapping from applicant features; retain their raw records. Do not fabricate mappings.
- Limitations: orphan ownership across sources, missingness mechanism, installment financial semantics and time availability remain unresolved. No P1 gate pass or validation freeze.
- Next audit: python -m hcdr.ownership_audit; inspect all-source previous-ID conflicts and train/test source coverage. Two synthetic tests added; execution pending.
- Report: reports/audits/P1_2_2_FOREIGN_KEY_AUDIT.md.

## D-0008 — Ownership closure and source availability shift

- Date: 2026-11-25
- Status: ACCEPTED — structural join contract only; feature eligibility pending
- Evidence: 1,719,013 distinct previous IDs across four sources, 48,799 absent from previous_application, zero conflicts or incomplete pairs; all five source coverage counts reconcile across train/test; test coverage exceeds train for all eight measured source/orphan flags. Local pytest 8/8 and Ruff pass.
- Decision: accept DATA_JOIN_CONTRACT.md v1.1 for observed data, including a planned union-of-observed-IDs spine and isolation of unmapped bureau_balance rows. Do not infer nonexistent metadata. P1.2 structural audit may close with documented exceptions; installment event identity, schedule missingness, monetary aggregation and temporal eligibility remain blocked. Track empirical source-availability shift in P1.5; do not freeze validation or infer concept/target shift.
- Evidence update: full installment summary shows 0 groups with multiple distinct non-null schedule dates/amounts and 638,836 groups with differing payment amounts. This supports schedule/payment separation but not validated payment additivity or absence of exact duplicate rows.
- Next: P1.3A aggregate column profiling via python -m hcdr.quality_audit; labels excluded. Exact numeric quantiles optional with bounded batches; no cleaning or feature selection. New tests not yet executed locally.
- Report: reports/audits/P1_2_3_OWNERSHIP_COVERAGE_AUDIT.md.

## D-0009 — Column profiling disposition and targeted missingness investigation

- Date: 2026-11-25
- Status: ACCEPTED — P1.3A profile reconciliation only; P1.3 not closed
- Evidence: two uploaded aggregate CSVs; 338 unique table/column profiles, 167 with parsed missing values, 76 with at least 50% missing, zero fully missing. All eight table summaries, missing rates and numeric sign partitions independently reconciled.
- Findings: equal marginal missing counts in housing triplets, previous lifecycle/rates, card drawing channels, installment actual fields; EXT_SOURCE_1 train/test missingness difference -14.259 pp; 11 document flags constant zero only in test; 365243 employment sentinel counts equal organization XNA marginals. Previous lifecycle sentinels and positive non-sentinel dates require semantic audit. Installment scheduled date and amount both have zero parsed missing.
- Decision: preserve raw values and defer imputation, dropping, clipping, and feature selection. Verify row-level mask agreement and status-conditional rates; obtain focused tail quantiles. Record source and feature support shift for P1.5. Do not interpret missingness as proof of causality or point-in-time availability. Keep installment monetary aggregation blocked pending semantics and exact duplicate checks.
- Next: python -m hcdr.quality_followup --tails. Three new synthetic tests, not yet executed. No new local pytest output for P1.3A supplied in this turn. Full P1 not passed; validation remains proposed.
- Evidence: reports/audits/P1_3A_COLUMN_PROFILE_REVIEW.md.

## D-0010 — Joint missingness and conditional quality review

- Date: 2026-11-25
- Status: ACCEPTED — targeted P1.3 review complete with tracked exceptions; not full P1 approval
- Evidence: three uploaded aggregate CSVs; 42 joint checks (41 with zero mixed rows; POS 210 mixed rows), 175 conditional records, 13 numeric tail profiles. Local pytest 14/14 and Ruff pass. Aggregate report reconciliations independently verified.
- Decision: retain verified group-level missing indicators as candidate representation, separate POS masks, distinguish car-age not-applicable from owner-missing, exclude employment sentinel from duration arithmetic in candidate transformed features, guard zero denominators. Preserve originals; no automatic feature drops or clipping. Lifecycle null and sentinel states remain distinct. No outcome labels used.
- Shift: income-type standardization does not explain EXT_SOURCE_1 missingness difference (composition +0.2297 pp, within-stratum residual -14.4886 pp); carry into P1.5. Not causal evidence.
- Exceptions: installment exact full-row duplicate count, monetary additivity, raw missing-token semantics, and feature time availability remain unresolved. No monetary aggregation or production validity claim. Full P1 not passed and validation remains proposed.
- Next: P1.4A via python -m hcdr.temporal_audit; read local field dictionary with explicit encoding fallback, measure sign/sentinel and pairwise relative chronology; do not equate future planned dates with realized leakage. Four synthetic tests added, local execution pending. Do not commit extracted dictionary until redistribution rules verified.
- Evidence: reports/audits/P1_3B_JOINT_MISSINGNESS_REVIEW.md.

## D-0011 — Relative-time diagnostics and conservative eligibility policy

- Date: 2026-11-25
- Status: ACCEPTED — P1.4A audit evidence; conservative feature policy proposed pending P1.4B and feature register
- Evidence: 25 time profiles, 7 chronology comparisons, 20 dictionary definitions covering 18 field names. All aggregate partitions reconcile and all 25 field counts match P1.3A. Local pytest 18/18 and Ruff pass.
- Decision: distinguish event, planned, reporting and availability times. Positive planned dates are not automatically leakage; future bureau updates (17 rows) and ambiguous same-day updates (605) require snapshot-level isolation in a conservative track. Bureau month zero (610,965 rows) requires a conservative exclusion; quantify overlap with unmapped and unsafe-parent rows first. No raw rows changed.
- Limitations: dictionary wording for DAYS_LAST_DUE_1ST_VERSION ambiguous; DAYS_TERMINATION is expected termination, not verified actual closure. No ingestion/version timestamps to certify production PIT. Payment timing rates are raw-row-weighted, not obligation settlement rates. Exact duplicate policy and payment additivity remain blocked.
- Next: python -m hcdr.temporal_followup. Quantify distinct entity/application impact and exclusions/overlap, keep all outputs aggregate-only. Three new synthetic tests added; local execution pending. P1.5 and validation freeze not approved.
- Report: reports/audits/P1_4A_TEMPORAL_REVIEW.md. Verbatim field dictionary remains local pending redistribution review.

## D-0012 — Temporal exception impact and P1.4 disposition

- Date: 2026-11-25
- Status: ACCEPTED — relative-time diagnostic work complete with restrictions; no verified production PIT claim
- Evidence: operator-uploaded p1_4b_exception_impact.csv, 20 checks. Bureau union 646 rows / 476 applications; bureau_balance union 3,712,269 rows / 631,581 bureau IDs / 129,831 mapped applications. Mapping-only input 24,179,741 rows; conservative input 23,587,656 rows (592,085 incremental exclusions, 2.44868% of mapped input). Aggregate arithmetic reconciled. No new local pytest/Ruff result supplied in this turn.
- Decision: retain Competition Reproduction and Conservative Relative-time tracks. In conservative track exclude nonnegative bureau update/credit dates and nonnegative balance months; exclude child enrichment from unsafe parent snapshots; unmapped balance rows are outside applicant features in both tracks. Rules must be applied before aggregation. Explicitly validate null/nonfinite handling when feature code is implemented. Do not delete application rows or raw data. P3 must compare coverage and feature deltas between tracks.
- Exceptions: previous original-version due semantic ambiguity affects 171,430 applications; 10,713 installment payment rows precede -2922 days and 2,905 have no actual date. These are diagnostic flags, not proven leakage/errors. Payment additivity, exact duplicates, and source arrival/version timestamps remain unresolved. Extreme-date/chronology flags are not silently included in the reported exclusion unions.
- Next: P1.5A via python -m hcdr.drift_audit. Compare 120 raw non-ID application fields using exact numeric empirical KS, categorical TV/support and excluded-value rate differences; no TARGET or ID input, no model fitting. Four new synthetic tests added, not yet run. P1.5B multivariate domain validation and P1.6 final audit remain pending; validation not frozen.
- Report: reports/audits/P1_4B_EXCEPTION_IMPACT_REVIEW.md.

## D-0013 — Consolidated P1 final execution

- Date: 2026-11-25
- Status: IMPLEMENTED — actual domain run and final review pending
- Decision: deliver P1.5A, P1.5B and P1.6 in one local command rather than requiring separate turns. Domain model uses four fixed scenarios, shared three-fold OOF, seed 2026, 100 LightGBM trees, fold-local category vocabulary, no risk TARGET or identifier features. Record fold/pooled metrics and descriptive normalized gain; no automatic AUC pass threshold or density-ratio weighting.
- Final gate: verify ten file hashes against the observed data version and local manifest, population/label counts, pytest/Ruff, existing report inventory and selected arithmetic, fresh marginal and domain metrics, resource probe, and raw/local Git tracking restrictions. Terms confirmation requires operator attestation. Output one aggregate JSON; conditional pass remains pending review. Original download timestamp unknown; reported retrieval method KaggleHub. Historical reports not all tied to a verified run fingerprint; current hash verification does not retrospectively establish that linkage.
- P2 proposal: retain existing stratified 80/20 and five-fold development CV as the primary within-labelled-distribution estimate pending review. Prespecify domain/source sensitivity diagnostics; no holdout use for tuning. Freeze assignments and pipeline in P2 before risk-model fitting. No production PIT claim or installment amount aggregation; full resource measurement deferred to P3.
- Evidence: docs/P1_FINAL_RUNBOOK.md, src/hcdr/adversarial_validation.py, src/hcdr/finish_p1.py, tests/test_finish_p1.py. Six synthetic tests added (31 total expected). Neither new tests nor actual domain metrics executed by reviewer; local raw files unavailable.

## D-0014 — P1 conditional closure and P2 batch delivery

- Date: 2026-11-25
- Status: ACCEPTED for P1 research use; P2 design approved, local freeze and risk baseline execution pending.
- Evidence: local run at be99598800bda59384ae1fc827bbcc540d6b3014, 31 tests and Ruff pass, 10/10 raw SHA-256 checks, terms attestation true, 19 reports / 1215 aggregate records. Uploaded fold and gain CSV hashes match gate index; 12 fold metrics and 80 embedded gain entries cross-checked. Domain pooled AUC .5551627/.6145464/.8599690/.8625297. Raw data unavailable to reviewer. Gate report SHA-256 54378fa31edbd8635c133841e7da8186e6eea170a150964b4ee08a38938c98dd.
- Decision: close P1.5 and P1.6 with previously tracked restrictions. Approve HCDR-VAL-v1.0 random stratified design for within-labelled-distribution evaluation only; materialize exact IDs and folds locally before fitting. Do not infer calendar/group split, concept shift, or test performance. Preserve locked holdout, no tuning on test or holdout. Domain-score sensitivity remains planned separately; baseline subgroup checks include source flags, loan type, EXT_SOURCE_1 availability.
- Next: python -m hcdr.run_p2. Deliver E001 prior, E002 regularized logistic, E003 fixed 1200-tree LightGBM on shared five development folds. Application-only; sentinel-aware employment representation, fold-local preprocessing; no hyperparameter search or early stopping. Six new synthetic tests (37 expected) not executed by reviewer. P2 exact assignments and model metrics not yet available.
- Evidence: reports/audits/P1_FINAL_REVIEW.md, docs/P2_RUNBOOK.md, src/hcdr/run_p2.py, tests/test_run_p2.py.

## D-0015 — P2 baseline acceptance and P3A feature-family batch

- Date: 2026-11-25
- Status: ACCEPTED for development baseline comparison; P3A implemented, not executed.
- Evidence: uploaded p2_baseline_summary.json SHA-256 ca36caf60e1d6573c5e7409a1ecb0ddbd2c3f3cf518a35ce2279abb4509bd3f9. Five folds, 246008 development rows / 19860 positives; 61503 locked holdout; no holdout evaluation/test predictions reported. Independently reconciled all 15 fold and 60 subgroup counts and additive metrics, fold AUC mean/SD. E003 OOF AUC .75612250 vs E002 .74809277; all five folds improve; logistic converged. No independently replayed row-level predictions or assignments yet. P2 success implies mandatory test/lint exited zero, exact console test count not supplied.
- Decision: E003 is development baseline champion, not final model. Keep E002 as linear reference. P1 restrictions and domain shift scope unchanged. Freeze hashes recorded in P2 report, no re-splitting or holdout use. Resource peak 5.469 GiB. No claim of production readiness or calibration superiority.
- Next: python -m hcdr.run_p3a; four preregistered E004A-D scenarios (ratios, score summaries, combined, query-family removal sensitivity), 20 fixed LightGBM fits. Verify source manifest, frozen assignments, original P2 report, stored reference OOF metrics, config and environment. No risk test/holdout evaluation. Five added tests, local execution pending. E004 subdivisions chosen to preserve E005 onward for relational experiments. Domain-score stress test deferred; no inference of target-domain benefit from query ablation alone.
- Evidence: reports/audits/P2_BASELINE_REVIEW.md, docs/P3A_RUNBOOK.md, src/hcdr/run_p3a.py, tests/test_run_p3a.py.

## D-0016 — P3A acceptance and P3B direct relational experiments

- Date: 2026-11-25
- Status: ACCEPTED for P3A development research; P3B implemented, local execution pending.
- Evidence: uploaded P3A summary SHA-256 9b83a3ec56f10e7ad113c62392b5218ae2e408174007cc29c440b55dfb739b55. E004A .764688257, E004B .756342922, E004C .764768659, E004D .755393234. A improves all five folds and 19/20 reported subgroup AUCs; C-A only +.000080402 AUC, mixed secondary metrics and 2/5 fold improvements. No independent row-level OOF replay by reviewer.
- Decision: E004C numerical AUC record; E004A parsimonious reference for E005–E011. B inconclusive; D not promoted, keep as sensitivity candidate. No statistical equivalence or test-domain performance claim. Retain frozen folds, raw data and original reports.
- Next: python -m hcdr.run_p3b. Six independent conservative relative-time history blocks plus combined, 35 fixed LightGBM fits. Direct application-level aggregation, eligible Bureau parent mapping, preserve verified orphan ownership, installment record timing only (no monetary sums/dedup). Five synthetic tests added, not yet run. Full two-level/time-window and competition-vs-conservative comparison deferred to P3C; domain-score stress and paired uncertainty remain pending. No holdout or competition predictions.
- Evidence: reports/audits/P3A_APPLICATION_REVIEW.md, docs/P3B_RUNBOOK.md, src/hcdr/relational_features.py, src/hcdr/run_p3b.py, tests/test_relational_features.py.

## D-0017 — P3B acceptance and P3C representation batch

- Date: 2026-11-25
- Status: ACCEPTED for development research; P3C implemented, local execution pending.
- Evidence: p3b_relational_summary.json SHA-256 d22c6b04b7244c450000710a039f9bb369e34077bb5f3fce3f540d99e0c80a23, 47 local tests and Ruff pass, 35 folds/256 subgroup records reconciled, 105 new history features. E011 AUC .783069442 vs E004A .764688257 (+.018381186), all five folds and all 32 overlapping subgroup AUCs improve. No row-level independent reviewer replay. Peak RSS 3.755 GiB, elapsed 850.721s.
- Decision: E011 development champion and P3C control. E006 BB standalone weak, CARD eligible subgroup gain +.010758 despite overall +.002662. Test conditional ablations, not automatic source deletion. E012 no BB; E013 no BB/CARD; E014 hierarchy extension; E015 recent windows; E016 both; E017 isolated relaxed BUR/BB eligibility sensitivity (diagnostic only, not promotion candidate). E017 is not full competition-track comparison or proof of PIT. All models fixed config and frozen folds, 30 new fits. Four added tests unexecuted by reviewer (51 expected). No holdout/test predictions or installment monetary aggregation. Domain-score stress and paired uncertainty still pending.
- Evidence: reports/audits/P3B_RELATIONAL_REVIEW.md, docs/P3C_RUNBOOK.md, src/hcdr/temporal_features.py, src/hcdr/run_p3c.py, tests/test_temporal_features.py. Default conservative behavior of existing bureau functions preserved; optional relaxed flag added.

## D-0018 — GPU-first execution after P3B

- Date: 2026-11-25
- Status: IMPLEMENTED for P3C; actual hardware execution pending.
- Decision: operator requests use of local RTX 4070 8GB. Keep CPU data engineering; GPU default for LightGBM P3C, native Windows OpenCL. Require successful NVIDIA device preflight and no silent CPU fallback. Preserve old CPU reference, raw hashes, frozen folds, learning parameters; refit E011_gpu_control in each fold for matched-backend comparison. Report separate historic CPU deltas and measured fold times. GPU accumulation may be nondeterministic; max_bin=255 default, 63 explicit distinct experiment only. Do not install or change packages without diagnosing backend failure. CatBoost/XGBoost CUDA to be implemented in P4.
- Evidence: src/hcdr/compute.py, src/hcdr/run_p3c.py, tests/test_compute.py, docs/GPU_EXECUTION_POLICY.md. Four new CPU-only configuration tests; 55 total expected. No real GPU execution performed by reviewer, speedup and GPU peak memory not verified. CPU option remains explicit; prior P1–P3B artifacts unchanged.

## D-0019 — P3C acceptance and P4 GPU model research

- Date: 2026-11-25
- Status: ACCEPTED for P3C development research; P4 code delivered, local execution pending.
- Evidence: uploaded P3C JSON SHA-256 3dd250dd634d49f9d859d6e72a2ca19b9baeecda58e93b960960f91e6e947f5d, CPU run before GPU migration at 3b5fc154dc9363cc595d933e658804a68dcc3a0c. Reconciled 30 fold records, 224 subgroup records and 18 profiles / 197 distinct historical columns; row-level artifacts not independently accessible. E015 .785220155 (+.002150713 vs E011), 5/5 fold improvements, 31/32 subgroup AUC improvements and best AP/log loss/Brier. E016 reserve, E017 diagnostic only. 1066.925s elapsed, 7.322s feature build, 4.023 GiB process peak. BB eligibility changes 70247 application feature vectors, 151 lose all mapped history; not evidence of actual leakage.
- Decision: freeze E015 289 feature representation for P4. Do not repeat completed CPU P3C. Default E018 CatBoost CUDA and E019 XGBoost CUDA (10 fits), optional E020 LightGBM OpenCL (5 fits) to avoid OpenCL compatibility blocking CUDA alternatives. Explicit GPU probes, no silent CPU training fallback, fixed learner configs, identical folds, original OOF replay. Different pipelines not matched compute or pure hardware comparison; no automatic promotion or hyperparameter search. Four new synthetic tests (59 expected), not executed by reviewer; actual GPU compatibility and speed unverified. Optional dependencies must preserve core baseline versions. E015 CPU is historical comparator.
- Evidence: reports/audits/P3C_TEMPORAL_REVIEW.md, src/hcdr/run_p4.py, tests/test_run_p4.py, docs/P4_RUNBOOK.md. P5 domain stress, uncertainty and calibration remain pending. Holdout remains locked, no production PIT claim.


## D-0020 — P4.1 paired OOF adjudication implementation

- Date: 2026-11-26
- Status: IMPLEMENTED — local execution and evidence review pending.
- Scope: compare E018 CatBoost CUDA, E019 XGBoost CUDA and E020 LightGBM OpenCL against E015 LightGBM CPU on the same 246,008-row development OOF population and frozen five-fold assignments.
- Frozen artifacts: P3C OOF SHA-256 e50fcd10358d519e2804c840a265b20cb55efacdef0cd7cf39e67954f1210a07; E018/E019 P4 OOF SHA-256 de42540afdf8dad840269e4e3aeb0c95df872452ed44f35b3ce9023280344bc3; E020 P4 OOF SHA-256 b4e6d1efac6edb41da1deb3382654fee243efaaeebf3afec78b14bed462d113d. P4 runs were produced at commit d62335636488d1bd4d800f68a8a817c64c581573.
- Decision: add a non-training adjudication stage with P2 manifest/freeze re-verification, P3C/P4 lineage and OOF hash checks, exact E015 control-prediction equality, pooled and fold-level metric reconciliation, paired DeLong AUC comparisons, Holm correction, fold-by-class paired bootstrap intervals, paired Log Loss/Brier deltas, and prediction similarity diagnostics.
- Restrictions: no new model fits, no holdout evaluation, no test predictions, no blend-weight selection, and no automatic candidate promotion. Uncertainty is conditional on saved fold-trained OOF predictions and does not include retraining variability.
- Provisional roles remain unchanged: E015 reference Champion; E020 primary LightGBM GPU Challenger; E018/E019 model-family comparisons. These roles must be revisited after the aggregate report is inspected.
- Evidence: src/hcdr/run_p4_1.py, tests/test_run_p4_1.py, docs/P4_1_RUNBOOK.md. GitHub Actions attempts completed before any job steps were reported; no automated test/lint result is available from those runs. Local pytest/Ruff and P4.1 execution remain pending.
- Next: in the existing Windows environment, run pytest, Ruff, then python -m hcdr.run_p4_1 --bootstrap-replicates 1000 --seed 2026. Review and share the aggregate JSON/Markdown outputs; do not rerun P1–P4 or unlock the holdout.


## D-0021 — Separate historical P4 metric replay from canonical P4.1 comparison

- Date: 2026-11-26
- Status: IMPLEMENTED — local tests, Ruff and full P4.1 rerun pending.
- Trigger: P4.1 initially stopped at E019 fold 0 Log Loss reconciliation. A read-only diagnostic recomputed all five folds and all four metrics (ROC-AUC, Average Precision, Log Loss, Brier) for E018/E019/E020 using float32 and float64.
- Empirical historical fold dtypes: E018 CatBoost GPU = float64 (all 20 fold-metric values exactly reproduced); E019 XGBoost GPU = float32 (all 20 exactly reproduced); E020 LightGBM GPU = float64 (all 20 exactly reproduced).
- Mechanism: P4 initializes candidate OOF storage with np.full(..., np.nan), hence float64. P4 computes each fold's metrics directly on the model's prediction array before assigning that array into OOF storage. P4 pooled summary metrics are then computed from the float64 OOF storage. Therefore fold-level and pooled historical metrics have different dtype provenance.
- Decision: retain strict absolute tolerance 1e-12. Historical fold reconciliation now casts the saved OOF candidate values to the empirically established original per-model dtype before recomputing the four saved P4 fold metrics. Pooled summary reconciliation remains float64 because it reflects the persisted P4 OOF arrays. Canonical P4.1 comparative metrics, fold deltas, paired DeLong, Bootstrap, paired loss and prediction similarity use float64 for every model.
- No model was retrained, no OOF artifact or historical P4 report was modified, no holdout was opened, and no test predictions were generated.
- Evidence: src/hcdr/run_p4_1.py (historical_fold_metric_rows and numeric_precision_policy), tests/test_run_p4_1.py (model-specific dtype replay and unknown-model guard), docs/P4_1_RUNBOOK.md. The user-provided local diagnostic established the dtype mapping; local regression suite and full P4.1 run remain to be executed after pulling.
- Next: git pull --ff-only; run pytest and Ruff; rerun P4.1 once; inspect exact historical replay status and aggregate report. Do not proceed to P5 until reviewed.


## D-0022 — P4.2 frozen-OOF error complementarity diagnostics

- Date: 2026-11-27
- Status: IMPLEMENTED — local tests, Ruff and real-data execution pending.
- Trigger: P4.1 was accepted for diagnostic review; the three OOF artifacts were independently checked by the operator and contain 246,008 unique, identical applicant IDs, identical folds, exact E015 control predictions and valid probabilities.
- Research question: determine whether E018 CatBoost GPU, E019 XGBoost GPU or E020 LightGBM GPU supplies incremental information beyond E015, especially on high-loss development cases. Prediction diversity alone is not evidence of useful complementarity.
- Decision: implement a non-training P4.2 stage that verifies P4.1 report lineage, all three OOF SHA-256 values, frozen development fold hash, exact ID/fold alignment, exact E015 reference predictions, TARGET join, and pooled metric reconciliation. TARGET is joined from application_train.csv using only the frozen development fold assignments (246,008 rows / 19,860 positives); the locked holdout assignment file is not loaded.
- Diagnostics: overall and class-conditional prediction correlations; absolute probability and rank displacement; top 1%/5%/10% risk overlap; paired row-level Log Loss/Brier differences and distributions; worst-loss-tail overlap and reference-tail rescue rates; equal-frequency calibration diagnostics; exploratory application and source-coverage subgroups with minimum support.
- Restrictions: no model fitting/retraining, no holdout or test evaluation, no test predictions, no blend/stacking weight search, no calibration fitting, and no row-level/customer-level exports. Historical source flags describe coverage in the supplied extract and are not certified point-in-time availability. Subgroup comparisons are exploratory, not causal, fairness certification or confirmatory tests. Paired loss normal intervals are iid descriptive references only.
- Evidence: local operator output for OOF integrity audit (all checks PASS); src/hcdr/run_p4_2.py, tests/test_run_p4_2.py, docs/P4_2_RUNBOOK.md. GitHub Actions runs for the new commits ended before any job steps were reported (runner_id 0 / empty steps); this is not evidence of code tests passing or failing. Local pytest/Ruff and the full P4.2 run remain required.
- Next: git pull --ff-only; run pytest and Ruff; run python -m hcdr.run_p4_2. Review aggregate JSON and Markdown before deciding whether P4.3 Ensemble Feasibility is justified. Do not rerun P1–P4, unlock holdout, or start P5 model fitting.


## D-0023 — One-command P4 finalization and fixed-weight ensemble feasibility

- Date: 2026-11-27
- Status: IMPLEMENTED — local tests, Ruff and one full real-data execution pending.
- Decision: freeze P4.0 GPU experiments and P4.1 paired adjudication as existing inputs; execute P4.2 error-complementarity diagnostics and P4.3 fixed-weight ensemble sensitivity through one command, then generate a consolidated P4 final adjudication.
- P4.3 design: evaluate only predeclared convex blends with candidate contributions of 10%, 25% and 50% for E018, E019 and E020. Do not optimize or select weights. A P5 screening heuristic requires pooled Log Loss and Brier improvement and improvement in ROC-AUC and Log Loss in at least three of five folds; a pass is an exploratory holdout candidate, not a model promotion or inferential result.
- Rationale: remove repeated manual handoffs while preserving the locked holdout, exact OOF lineage, and separation between exploratory development diagnostics and final evaluation.
- Consequences: python -m hcdr.run_p4_final runs P4.2, P4.3 and the consolidated P4 report. P1/P2/P3/P4.0/P4.1 are not rerun. No GPU training, holdout evaluation, test prediction, calibration fitting or row-level export occurs.
- Evidence: existing run_p4_2.py and P4_2_RUNBOOK.md; new run_p4_3.py, run_p4_final.py, tests and P4_FINAL_RUNBOOK.md.
- Open gate: run local pytest and Ruff, execute the one-command pipeline on the frozen local data, and review the aggregate P4 final JSON/Markdown before entering P5.


## D-0024 — P4 execution hardening after first local run

- Date: 2026-11-27
- Status: IMPLEMENTED — user-side pytest, Ruff and full P4 rerun pending.
- Observed evidence: the first local run passed 89 tests, but Ruff reported 25 style violations. P4.2 then reached model_diagnostics and was interrupted inside the first Top-K np.argsort; no P4.2 aggregate report was completed.
- Diagnosis: the traceback proves the process was interrupted while NumPy was sorting; it does not prove a NumPy defect or data-integrity failure. The implementation redundantly sorted the same reference/candidate vectors once per Top-K fraction and once per loss-tail fraction.
- Changes: Top-K and loss-tail routines now compute each stable descending order once per vector and reuse prefixes for the 1%, 5% and 10% cutoffs. Stable tie-breaking and ascending row order for loss-tail reductions are preserved. Added tie-focused regression tests.
- Orchestration: P4 Final now loads and verifies the frozen P4.1/OOF inputs once, then passes the same in-memory arrays to P4.2 and P4.3, avoiding a second full OOF load/hash/ID/TARGET reconciliation.
- Observability: P4.2 prints progress at feature/history/subgroup/model stages and reports subgroup/model elapsed times.
- Lint: addressed the 25 reported Ruff issues (unused cand_idx and E501 line lengths) in run_p4_2.py, run_p4_3.py, and run_p4_final.py.
- Validation: old and optimized Top-K/loss-tail implementations were compared on random and tie-heavy arrays up to 246,008 rows; aggregate outputs matched exactly in the local numerical check. The new tie cases are covered by pytest. The actual project pytest/Ruff/full-data run remains pending on the user's Windows environment.


## D-0025 — P4.2 / P4.3 / P4 Final real-data execution

- Date: 2026-11-27
- Status: EXECUTED — aggregate reports generated; scientific review pending.
- Local validation: pytest 91 passed in 3.28s. Ruff reported one remaining I001 import-order issue in run_p4_final.py; the import block was corrected in commit fe05f583f918c2e44d90df63e984fe2259cf80af. A post-fix local Ruff result is still required.
- P4.2 execution: frozen OOF inputs and TARGET alignment verified; 70 subgroup definitions processed (69 included, 1 excluded for insufficient support); subgroup metrics 6.5s; E018/E019/E020 diagnostics each 1.0s; P4.2 total 12.3s. Status ERROR_COMPLEMENTARITY_DIAGNOSTICS_COMPLETE_PENDING_REVIEW.
- P4.3 execution: all nine predeclared blends (3 candidates × 10%, 25%, 50% candidate contribution) were included in the P5 screening shortlist. This means all nine passed the implemented screening heuristic; it does not select a weight or establish holdout performance. Status ENSEMBLE_FEASIBILITY_COMPLETE_PENDING_REVIEW.
- P4 Final: P4_FINALIZATION_COMPLETE_PENDING_REVIEW. Run ID 20261127T103407977427Z. Aggregate JSON and Markdown reports generated. E015 remains Champion; no blend weight selected; P4.0/P4.1 not rerun; no model fitting, locked-holdout or test evaluation performed.
- Review gate: inspect the generated P4 final JSON and Markdown, including per-candidate paired deltas, class-conditional similarity, error-tail rescue, calibration, subgroup directions, and all nine blend rows, before registering P5. Do not open the locked holdout before the P5 candidate/protocol is frozen.


## D-0026 — P5 one-shot Holdout protocol and implementation

- Date: 2026-11-27
- Status: IMPLEMENTED — P5 runner, tests, runbook and phase documentation committed; full local validation and real-data execution pending.
- Trigger: P4 Final generated its aggregate adjudication on 2026-11-27. P4 retained E015_recent as the Development Champion, did not select ensemble weights, and left the locked Holdout unopened.
- Evidence: reports/audits/p4_final_adjudication_20261127T103407977427Z.json (SHA-256 eb3287a3dbc1a7aaa6696430e51cc827207adc24ffac38984c8077a829dd98ca); P4.3 contains nine predeclared fixed blends, all passing its exploratory screen.
- Candidate selection: carry one candidate into P5: 50% E015_recent + 50% E018_catboost_gpu. It is the highest pooled-ROC-AUC row across all nine Development OOF blends (ΔAUC +0.002144276; ΔAverage Precision +0.004437362; ΔLog Loss -0.000876376; ΔBrier -0.000240787), with all four metrics improving in 5/5 folds. This is Development-OOF model selection and is subject to grid-selection optimism; it is not an unbiased OOF performance estimate. E015 remains the P4 Champion/reference.
- Primary P5 rule: perform one paired DeLong comparison of the frozen 50:50 blend against E015 on the locked Holdout. Confirm the blend only if the point-estimate AUC delta is positive and the paired DeLong 95% confidence interval lower bound is strictly above zero; otherwise retain E015. Secondary metrics use a predeclared paired, class-stratified bootstrap (1,000 replicates, seed 2026) and do not drive retuning.
- Data isolation: P5 prepare reads no Holdout TARGET, fits only on the 246,008 Development rows, and freezes component/blend predictions for the 61,503 Holdout IDs. Adjudication verifies P1–P4 lineage, source/configuration hashes, the prediction hash and the frozen Holdout IDs, then creates the Holdout-consumed marker before its only TARGET read.
- One-shot controls: a local-checkout prediction-freeze marker binds the only permitted prediction set to one run ID; a separate local-checkout consumed marker records Holdout access. These are not server-side or cross-clone locks. If the prediction marker exists, do not create another prediction run; if the consumed marker exists, Holdout cannot be reused. Do not delete or reset either marker.
- P6 is separate from P5: after the aggregate adjudication is reviewed and explicit approval is supplied, refit the selected pipeline on all 307,511 labelled rows and generate the official Test submission in sample_submission order. No official Test labels are available.
- Restrictions: raw data, OOF files, Holdout predictions, customer IDs and row-level diagnostics remain local and are not committed. No calibration, threshold, feature, weight or model tuning is permitted on Holdout.
- Validation performed by this reviewer: Python compilation passed and 11 targeted P5 helper tests passed with a lightweight Polars import stub. The reviewer runtime lacked Polars, PyArrow and Ruff and had no package-network access; therefore this is not a full project test/lint run and no real-data P5 execution has been performed.
- GitHub Actions: the push workflow was triggered twice and both attempts ended before any job steps or logs were produced (`steps=null`, no runner logs). This is not evidence that lint/tests passed or that the code failed; CI execution remains unverified.
- Next: sync this branch locally; run the full project pytest and Ruff suite in the existing Python 3.11/3.12 environment; inspect required local P3C/P4 OOF artifacts and raw data manifest; then run `python -m hcdr.run_p5 --stage prepare`. Do not run adjudication until the frozen predictions and run metadata have been reviewed.

## D-0027 — Close the first research pass through E039

- Date 2026-11-29. First research pass closed. E039 is the highest recorded Private submission (0.79164) and E030 the highest Public submission (0.79906). Both scores refer to the saved Kaggle receipts for this project.
- The later local P5 run already consumed the locked holdout and retained E015 under its frozen bootstrap rule. The canonical repository runner uses DeLong, as recorded in D-0026. Its prepare and evaluation paths respect the archived local access marker. Resume instructions in D-0026 reflect the earlier state. [Local execution record](P5_LOCAL_EXECUTION.md) · [Canonical procedure](P5_RUNBOOK.md)
- A clean checkout passed Ruff and 131 tests. With the matching local raw inputs and saved models, the verifier replayed all nine scored submissions exactly. Historical training replay remains open because the P5 runtime source fingerprint is unresolved. [Replay script](../scripts/verify_release_replay.py)
- The closeout records the bottlenecks, failed experiments and one controlled POS comparison for a possible second pass. [Closeout](../reports/P7_E039_CLOSEOUT.md) · [Reasoning walkthrough](FROM_PROBLEM_TO_E039.md)
