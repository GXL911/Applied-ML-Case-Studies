# P4.1 — Paired OOF adjudication runbook

Status: **Implemented; local execution and review pending**  
Scope: compare E018, E019 and E020 against the frozen E015 reference without fitting another model.

## 1. Preconditions

Run from `home-credit-default-risk` in the existing P4 GPU environment (`hcdr-research-lgbm-gpu`), or another environment matching the package versions recorded in the P4 reports. P4.1 itself is CPU-only and does not invoke the GPU.

Required inputs:

- `data/raw/original/application_train.csv`
- `data/manifest.local.yaml` (used to re-verify the frozen data fingerprint)
- `reports/audits/p2_baseline_summary.json` and its referenced baseline OOF artifact
- `artifacts/validation/fold_assignments.parquet`
- `reports/audits/p3c_temporal_summary.json`
- `reports/audits/p4_gpu_summary.json` (E018 + E019)
- `reports/audits/p4_gpu_lightgbm_summary.json` (E020)
- The three OOF Parquet files referenced by those reports.

The P4 OOF paths currently frozen by the reviewed reports are:

- E015 reference: `artifacts/experiments/P3C-20261125T131148990162Z/oof.parquet`
- E018/E019: `artifacts/experiments/P4-20261125T143940295466Z/oof.parquet`
- E020: `artifacts/experiments/P4-20261125T161030683544Z/oof.parquet`

The runner re-verifies the P2 data manifest and frozen validation metadata, then checks the P3C report hash, P3C OOF hash, both P4 OOF hashes, P4 source commit, frozen fold hash, report lineage, pooled and fold-level metrics, applicant IDs, fold assignments, and exact E015 control prediction equality. A failed check is a blocker; do not bypass it or regenerate a replacement artifact silently.

### Numeric precision policy

P4 contains two distinct metric calculation paths that must not be conflated:

- **Pooled P4 summaries** were calculated from the persisted OOF arrays. P4 allocated each candidate OOF column with NumPy's default float64 dtype, so pooled summary metrics are reconciled against the stored OOF values in float64.
- **P4 fold-level rows** were calculated directly from each model's prediction array before assignment into the float64 OOF storage. The original prediction dtype must therefore be used to reproduce the saved fold metrics.

A read-only replay of all five folds and all four metrics established this historical fold dtype contract:

| Candidate | Historical fold prediction dtype | Exact replay |
|---|---|---|
| E018 CatBoost GPU | float64 | Yes |
| E019 XGBoost GPU | float32 | Yes |
| E020 LightGBM GPU | float64 | Yes |

P4.1 keeps these paths separate:

1. Historical reconciliation casts each saved OOF fold back to the candidate's empirically established P4 prediction dtype and checks all four metrics against the saved P4 fold rows with absolute tolerance 1e-12.
2. Canonical comparative analysis uses float64 for every candidate and the E015 reference for pooled and fold-level comparison metrics, DeLong, Bootstrap, paired loss and similarity diagnostics.

The historical dtype mapping is evidence-backed by exact reproduction of all 5 × 4 saved fold metrics; it is not inferred from the Parquet column dtype. Do not relax the tolerance to make a mismatch pass. The aggregate JSON records both the historical replay status and canonical precision policy.

## 2. Execute

First update the project branch and run tests/lint:

    git pull --ff-only
    python -m pytest -q
    python -m ruff check src tests

Run the P4.1 analysis:

    python -m hcdr.run_p4_1 --bootstrap-replicates 1000 --seed 2026

This is a CPU-only analysis. It does not need the RTX 4070 and does not train any model. The default 1,000 bootstrap replicates are stratified within each frozen fold × TARGET class; every candidate uses the same sampled rows.

Optional shorter diagnostic run (not the final evidence run):

    python -m hcdr.run_p4_1 --bootstrap-replicates 200 --seed 2026

## 3. Statistical design

Reference: E015 LightGBM CPU. Candidates: E018 CatBoost CUDA, E019 XGBoost CUDA, E020 LightGBM OpenCL.

Primary metric:

- Pooled OOF ROC-AUC difference, candidate minus E015.

Uncertainty and multiplicity:

- Paired DeLong standard error, 95% interval and two-sided p-value.
- Holm adjustment across the three pre-specified candidate-versus-E015 comparisons.
- Fold × class stratified paired bootstrap percentile interval for AUC difference.
- Five fold-level metric deltas and fold consistency.

Secondary diagnostics:

- Average Precision, Log Loss and Brier.
- Paired row-level Log Loss and Brier differences.
- Pearson/Spearman prediction correlation and absolute probability differences.

Interpretation boundary: DeLong and bootstrap estimates are conditional on the saved fold-trained OOF predictions. They do not include retraining variability across repeated CV runs. The primary validation estimates performance within the labelled training distribution, not performance on the official test domain.

## 4. Outputs

The runner writes immutable run-specific aggregate artifacts:

- `reports/audits/p4_1_paired_adjudication_<run_id>.json`
- `reports/audits/P4_1_MODEL_ADJUDICATION_<run_id>.md`
- `artifacts/experiments/P4.1-<run_id>/run.json`

No row-level OOF predictions, holdout results, test predictions or model binaries are exported.

Share the aggregate JSON and Markdown report for review. Keep all Parquet OOF files local and ignored by Git.

## 5. Decision gate

P4.1 does not automatically promote a candidate. Review:

1. AUC effect size and paired uncertainty.
2. Holm-adjusted p-values across the three comparisons.
3. Whether fold-level gains are consistent.
4. AP, Log Loss and Brier trade-offs.
5. Prediction similarity and potential error complementarity.

Until the aggregate report is reviewed, E015 remains the reference Champion and E020 the primary LightGBM GPU Challenger. E018 and E019 remain model-family comparisons. Do not open the locked holdout, generate test predictions, tune blend weights or start P5 model fitting during this stage.
