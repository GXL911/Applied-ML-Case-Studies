# P4.2 — Error Complementarity & Model Diagnostics

Status: **Implemented; local tests and real-data execution pending**  
Reference: E015_recent. Candidates: E018 CatBoost GPU, E019 XGBoost GPU, E020 LightGBM GPU.

## 1. Research question

P4.1 compared overall predictive performance and paired AUC uncertainty. P4.2 asks whether a candidate contains useful incremental information beyond E015, especially on samples where E015 has high probability loss.

Prediction diversity is not equivalent to error complementarity. A candidate is useful only if it improves meaningful cases without introducing offsetting deterioration.

## 2. Inputs and integrity

The runner automatically selects the latest P4.1 aggregate JSON under reports/audits, or accepts an explicit path with --p4-1-json.

It loads only the three frozen OOF Parquet files referenced by that P4.1 report and verifies their SHA-256 hashes:

- P3C E015 reference OOF
- P4 E018/E019 OOF
- P4 E020 OOF

It also verifies:

- P4.1 report status, candidate inventory and population (246,008 rows / 19,860 positives)
- frozen fold_assignments.parquet SHA-256
- exact applicant ID sets and fold alignment
- exact E015 control predictions across all three OOF artifacts
- TARGET joined from application_train.csv using frozen development IDs only
- TARGET count and all four pooled metrics against P4.1

The locked holdout assignment file is not loaded. Only the development fold assignments are used. The application CSV is lazily joined to those development IDs; no holdout labels enter any metric or output. The application_train.csv SHA-256 is checked against the local manifest, and the manifest data_version must match P4.1.

## 3. Diagnostics

### Prediction agreement

- Pearson and Spearman correlations overall and separately for TARGET=0/1
- mean, median, P95 and P99 absolute probability difference
- mean absolute rank-percentile displacement
- top 1%, 5% and 10% risk-set overlap, Jaccard and coverage

### Error overlap and complementarity

For each model, calculate per-row Log Loss and Brier loss, then compare candidate minus E015. Negative deltas favour the candidate.

Report:
- mean, median, P01/P05/P90/P95/P99 and maximum paired loss difference
- fractions of rows where the candidate improves, worsens or ties
- class-conditional loss deltas
- overlap of the worst 1%, 5% and 10% Log Loss/Brier samples
- within E015's worst-loss tail, the fraction improved by the candidate
- candidate-only high-loss tail rows

Worst-loss tails are ranking diagnostics, not hard classification errors. No 0.5 threshold is used.

### Probability quality

- equal-frequency 10-bin reliability tables
- expected calibration error (ECE)
- calibration-in-the-large (mean predicted probability minus observed event rate)

No calibration transform is fitted.

### Subgroups

Application feature groups:
- EXT_SOURCE_1/2/3 missingness and observed-score deciles
- income and age quartiles
- contract type and income type
- E015 predicted-risk deciles (decile 01 is lowest predicted risk; decile 10 is highest)

Historical source coverage groups:
- bureau, previous application, POS, credit card and installments presence/absence

Important: these history flags describe whether a source appears in the supplied extract for an applicant. They are not certified point-in-time availability flags and must not be interpreted as proof that the information was available at the original application decision time.

Groups below 1,000 rows or 100 positives/negatives are reported as insufficient-support exclusions. Subgroup metrics are exploratory descriptions, not causal conclusions, fairness certification or confirmatory hypothesis tests.

## 4. Execute

Run from home-credit-default-risk in the existing hcdr-research-lgbm-gpu environment. P4.2 is CPU-only and does not train a model; the GPU environment is retained for reproducibility.

    git pull --ff-only
    python -m pytest -q
    python -m ruff check src tests
    python -m hcdr.run_p4_2

The default manifest is data/manifest.local.yaml. P4.2 checks the application_train.csv hash against this manifest without rehashing every raw source file.

Optional: skip history-source availability joins for a quicker application-only diagnostic:

    python -m hcdr.run_p4_2 --skip-history-flags

To select a specific P4.1 source report:

    python -m hcdr.run_p4_2 --p4-1-json reports/audits/p4_1_paired_adjudication_<run_id>.json

Default subgroup support thresholds are 1,000 rows and 100 positive plus 100 negative cases. Override only as a documented sensitivity analysis.

## 5. Outputs

- reports/audits/p4_2_error_complementarity_<run_id>.json
- reports/audits/P4_2_ERROR_COMPLEMENTARITY_<run_id>.md
- artifacts/experiments/P4.2-<run_id>/run.json

No row-level predictions, customer IDs, labels, locked-holdout outcomes, test predictions or model binaries are exported.

## 6. Interpretation and decision gate

P4.2 is descriptive and conditional on the saved fold-trained OOF models. The simple normal intervals for mean paired loss differences are labelled as iid references only; they are not cluster-robust inferential intervals. Subgroup comparisons are exploratory and not multiplicity-adjusted.

Do not promote a candidate or fit an ensemble solely because its predictions differ from E015. A subsequent P4.3 stage is justified only if the aggregate report shows material, interpretable complementarity. Any blend/stacking weights must be selected out-of-sample (e.g. nested or cross-fitted), not optimized and evaluated on the same OOF labels.
