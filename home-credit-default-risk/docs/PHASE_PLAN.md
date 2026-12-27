# Phase Plan and Acceptance Gates

- Version 1.1
- Original planning horizon of approximately 8–10 weeks for the first complete research pass

| Phase | Focus | Indicative effort | Required outputs | Exit gate |
|---|---|---:|---|---|
| P0 | Project initialization | 2–3 days | repository, environment, data source and manifest template | clean project bootstrap and data policy |
| P1 | Data reconstruction and audit | 1–1.5 weeks | inventory, schema, keys, joins, missingness, temporal and drift reports | material data issues resolved or explicitly blocked |
| P2 | Validation and baseline | about 1 week | frozen split manifest, Dummy, Logistic, LightGBM, OOF | validation integrity and reproducible baselines |
| P3 | Relational feature research | about 2 weeks | feature registry, table-family aggregates, ablations | each family has an incremental-value disposition |
| P4 | Model research | about 1 week | matched model comparison, OOF diagnostics, bounded ensemble sensitivity | development candidate frozen for one independent evaluation |
| P5 | Critical evaluation | about 1 week | one-shot locked-Holdout adjudication, uncertainty and limitations | primary decision recorded; Holdout permanently closed |
| P6 | Finalization | 3–5 days | full-labelled-data refit, official Test predictions, submission checks | inference and submission reproducible |
| P7 | Reporting and postmortem | 3–5 days | final report, model card, reproduction manifest | independent review passes |

## Current execution state

- P0–P3: completed for the current research pass, with the documented data/temporal limitations retained.
- P4: P4.0/P4.1 GPU model experiments and paired OOF adjudication are frozen. P4.2/P4.3/P4 Final ran on 2026-11-27 and generated aggregate reports. E015 remains the development Champion; no final blend weight was selected by P4.
- P5: the E015 / E018 50:50 comparison was executed once under the recorded local bootstrap rule. The paired interval included zero and E015 was retained. [Recorded execution](P5_LOCAL_EXECUTION.md)
- P6: thirteen submissions were scored. E030 leads Public at 0.79906 and E039 leads Private at 0.79164. [Final results](../reports/P7_E039_CLOSEOUT.md)
- P7: the walkthrough, model card, final checks and online follow-up are archived. The replay entry points cover the first nine and the last four submissions. Exact historical training replay remains open. [Final checks](../reports/P7_FINAL_CHECKS.md)

## P0 — Project initialization

- establish repository structure and documentation;
- configure Python project and local environment;
- confirm Kaggle account/data access;
- download official files locally;
- record metadata and SHA-256 fingerprints;
- verify storage and memory budget.

**Gate:** project can be initialized from a clean checkout; no raw data is tracked.

## P1 — Data audit

Complete all checks in `DATA_AUDIT_PROTOCOL.md`. Do not begin broad feature engineering before the P1 gate.

**Gate:** table grains, keys, join cardinality, major anomalies, temporal semantics, and unresolved issues are documented. No production point-in-time claim is made where source-arrival/version timestamps are unavailable.

## P2 — Validation and baseline

Review and freeze `VALIDATION_PROTOCOL.md` after P1. Create immutable applicant split and fold manifests. Build Dummy, Logistic Regression, and LightGBM baselines.

**Gate:** full OOF coverage; no fold leakage; same split reused across comparable experiments. The current `HCDR-VAL-v1.0` estimate is scoped to the labelled Home Credit distribution and does not establish official Test performance.

## P3 — Relational features

Add one historical family at a time. Start with robust simple aggregates, then test two-stage and recency-aware representations. Preserve competition-reproduction and point-in-time feature tracks separately when needed.

**Gate:** each family has an incremental-value result and a clear accept/reject/inconclusive disposition. Preserve unresolved installment event identity, additivity, and source-time limitations.

## P4 — Model research

Compare model families and run a bounded tuning budget only after feature quality is understood. Keep the E015 CPU LightGBM reference distinct from the GPU E020 implementation; do not silently substitute one backend for the other.

P4.3 evaluated only the predeclared 10%, 25%, and 50% candidate contributions for E018, E019, and E020. All nine blends passed the screening heuristic, but that screen did not select a weight or establish Holdout performance. E015 remains the P4 Champion.

**Gate:** the P5 candidate and evaluation protocol are frozen using Development evidence only, with one candidate carried to the untouched Holdout.

## P5 — Critical evaluation / locked-Holdout adjudication

The steps below describe the repository procedure. The actual local comparison used a bootstrap primary rule as documented in [P5 local execution](P5_LOCAL_EXECUTION.md). Its access marker permanently closes the original split for new adjudication in this checkout.

1. Verify the P1–P4 evidence chain, frozen split, raw-data manifest, OOF hashes, model definitions, and environment.
2. Rebuild the frozen 289-feature E015 representation. Reconcile Development feature profiles against P3C.
3. Fit E015 CPU LightGBM and E018 GPU CatBoost on the 246,008 Development rows only.
4. Freeze both component predictions and the 50:50 blend for the 61,503 Holdout IDs. Do not read Holdout TARGET during this stage.
5. Verify the frozen protocol, source-code/configuration hashes, prediction hash, and Holdout ID hash.
6. Atomically consume the local-checkout Holdout lock before the first Holdout TARGET read. Run one paired DeLong comparison for ROC-AUC and one predeclared 1,000-replicate paired class-stratified bootstrap for secondary metrics.
7. If the paired DeLong 95% CI lower bound for the blend-minus-E015 AUC difference is strictly positive and the point estimate is positive, confirm the blend. Otherwise retain E015.

No weight search, model tuning, calibration, threshold selection, or subgroup-driven model selection is permitted on Holdout. The lock is local to one repository checkout; it is not a server-side or cross-clone lock. If the process fails after the lock is created, treat Holdout as consumed. A new validation design is required for another confirmatory evaluation.

**Gate:** aggregate adjudication report reviewed; primary decision and limitations recorded; Holdout marked permanently unavailable for further model selection.

## P6 — Finalization

The recorded full-data fits used the P6 entry points in the project README. The `final-refit` stage in `P5_RUNBOOK.md` applies to that runbook's own protocol and artifacts.

- Refit the selected pipeline on all 307,511 labelled rows.
- If the P5 blend is confirmed, refit E015 and E018 and combine official Test predictions 50:50; otherwise refit E015 alone.
- Preserve `sample_submission.csv` row order and validate IDs, probability range, row count, and output checksum.
- Do not evaluate official Test labels; they are not supplied.

**Gate:** structural, numerical, and reproducibility checks pass; submission checksum and model metadata are recorded.

## P7 — Final report

Write the research report and postmortem. Include negative findings and unresolved questions, including the train/test covariate shift and the distinction between competition-valid historical aggregates and certified production point-in-time features.

**Gate:** independent rerun and review pass.

## Change control

If a gate fails, return to the relevant phase. Do not mark later phases complete by assumption. Changes to validation, target definition, feature availability, P5 candidate, source code, or model configuration require a new version and a decision-log entry. After the Holdout lock is consumed, do not reuse the same Holdout for a second confirmatory run.
