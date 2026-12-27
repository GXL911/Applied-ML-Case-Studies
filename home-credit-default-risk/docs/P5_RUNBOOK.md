# P5 — Locked Holdout Adjudication / P6 — Final Submission

Status: **Repository procedure archived. The recorded local evaluation already consumed this Holdout.**

The actual assessment and its bootstrap decision rule are documented in
[P5 local execution](P5_LOCAL_EXECUTION.md). This runbook preserves the
remote branch's DeLong-based procedure. A recorded local access marker or
the shared consumed marker blocks a new evaluation in the same checkout.

Protocol: `HCDR-P5-v1.0`

## 1. Decision frozen before Holdout access

P4 retains `E015_recent` as Champion and does not select ensemble weights. P4.3's exploratory fixed-weight grid identifies one predeclared candidate for P5:

\[
p_{P5}=0.5p_{E015}+0.5p_{E018}
\]

- Reference: `E015_recent` — LightGBM CPU, exact P3C model configuration.
- Candidate: `E018_catboost_gpu` — CatBoost GPU, exact P4 model configuration.
- Primary metric: ROC-AUC.
- Primary test: paired DeLong 95% CI for `AUC(50:50 blend) - AUC(E015)`.
- Secondary metrics: Average Precision, Log Loss, Brier Score.
- Secondary uncertainty: paired, class-stratified bootstrap; 1,000 replicates; seed 2026.
- Decision: confirm the blend only if the AUC delta is positive and the paired DeLong 95% CI lower bound is strictly above zero. Otherwise retain E015.
- No alternative blend weights, features, calibration, thresholds or model settings are evaluated on Holdout.

The 50:50 candidate is not a P4 model promotion: it is the highest pooled-ROC-AUC row across all nine predeclared blends in the inspected Development OOF grid. It also improves AP, Log Loss and Brier, with all four metrics improving in 5/5 folds. This is a data-driven Development selection and is therefore subject to grid-selection optimism. The locked Holdout is the independent confirmation of this single frozen candidate; it must not be reused to compare the other eight blends.

## 2. Why E015 intentionally remains CPU

E015's reviewed P3C reference is CPU LightGBM with `deterministic=True` and `force_col_wise=True`. P4's `E020_lightgbm_gpu` is a separate backend experiment, not the same model implementation. Replacing E015 with GPU E020 in P5 would silently change the Champion after the 50:50 OOF evidence had been generated.

Therefore:
- E015 is refit on CPU with its exact P3C configuration.
- E018 is fit on the RTX GPU with its exact P4 CatBoost configuration.
- No silent backend fallback is permitted for CatBoost.

This is a deliberate reproducibility decision, not a claim that CPU LightGBM is faster.

## 3. Data isolation

### Prepare stage

- Reads application predictors for the 307,511 labelled rows with `TARGET` excluded.
- Rebuilds the 289 E015 features on the combined Development + Holdout application spine.
- Reconciles the Development portion of each history block against the frozen P3C feature profile.
- Reads TARGET only after joining to the 246,008 frozen Development IDs.
- Fits both models on Development only.
- Writes Holdout IDs and probabilities, but never reads Holdout TARGET.
- Does not read or generate official Test predictions.

History features are row-local aggregations from each applicant's own historical records. No cross-applicant target-derived feature is created.

### Adjudicate stage

- Verifies the frozen protocol, model run, prediction file, P4 lineage and frozen Holdout IDs.
- Verifies the single frozen prediction-set marker `artifacts/validation/p5_predictions_frozen.json`.
- Atomically creates `artifacts/validation/p5_holdout_consumed.json`.
- Only then reads TARGET for the 61,503 Holdout IDs.
- Performs exactly one paired comparison.
- Writes aggregate metrics only; it does not export IDs, labels or row-level predictions.

The lock applies across all P5 run IDs in this local repository checkout. It is a workspace-level guard, not a cross-clone or server-side lock. If the process fails after creating it, treat Holdout as consumed. Do not delete the lock and rerun. A new validation design is required for another confirmatory evaluation.

### P6 — Final-refit stage

This is the P6 finalization step, not another P5 evaluation. Run it only after reviewing and accepting the aggregate P5 adjudication:
- If the 50:50 blend meets the predeclared primary rule, refit E015 and E018 on all 307,511 labelled rows and blend their Test predictions 50:50.
- Otherwise refit E015 alone on all 307,511 labelled rows.
- Generate a submission in the exact row order of `sample_submission.csv`.
- Do not evaluate the official Test labels (none are supplied).

The locked Holdout is part of the labelled training population only after the final model decision has been recorded. The Holdout is not evaluated again during P6.

## 4. Preconditions

Run from the repository root in the existing `hcdr-research-lgbm-gpu` Conda environment.

Required local files:
- `data/raw/original/*.csv`
- `data/manifest.local.yaml`
- `artifacts/validation/freeze.json`
- `artifacts/validation/fold_assignments.parquet`
- `artifacts/validation/split_manifest.parquet`
- `artifacts/validation/locked_holdout_ids.parquet`
- P2, P3A, P3B, P3C and P4 audit reports
- P4 final report and its referenced P4.1/P4.2/P4.3 reports
- The P3C OOF Parquet, P4 CatBoost/XGBoost OOF Parquet, P4 LightGBM OOF Parquet, and P4 model-summary JSON files referenced by the selected P4.1 report
- Neither local one-shot marker exists yet: `p5_predictions_frozen.json` and `p5_holdout_consumed.json`

The uploaded source archive intentionally omitted the raw `data/` directory. Keep the original local data in place; do not download or reconstruct it for P5.

The runner verifies:
- the P2 data manifest and validation freeze;
- the P3C/P4 row-level OOF files and model summaries referenced by P4.1 (these stay local and are never uploaded for review);
- SHA-256 fingerprints for every P5 implementation dependency and configuration (including the P5 runner, metric/feature builders, DeLong implementation, and data scanners) at both adjudication and final refit;
- P2/P3A/P3B/P3C report hashes and lineage;
- the P4 Final JSON hash and referenced P4.1/P4.2/P4.3 report hashes;
- all nine P4.3 screening rows, confirming the 50:50 E015/E018 blend is the highest pooled-AUC row across the complete grid;
- application schema, IDs, row counts, target counts and Development feature-profile reconciliation.

## 5. Sync the repository

The P5 implementation is committed to the existing GitHub branch. Do not download or manually merge a ZIP patch. From the local repository, fast-forward to the committed version:

```powershell
Set-Location "E:\Kaggle-Competition-Research"
git status --short
git branch --show-current
# Expected branch: bootstrap/p0-foundation
git pull --ff-only origin bootstrap/p0-foundation
Set-Location "home-credit-default-risk"
conda activate hcdr-research-lgbm-gpu
```

No new package dependency is introduced by P5. CatBoost, pandas, LightGBM, Polars, scikit-learn, PyArrow, pytest and Ruff must already be installed in the existing project environment.

## 6. Commands

### A. Validate code before any fit

```powershell
python -m ruff check src tests
python -m pytest -q
python -m hcdr.run_p5 --help
```

### B. P5.1 — Fit Development models and freeze Holdout predictions

```powershell
python -m hcdr.run_p5 --stage prepare
```

The command prints a `Run ID`, for example `20261127T...Z`.

Outputs are stored in:

```text
artifacts/experiments/P5-<RUN_ID>/
  protocol.json
  run.json
  E015_recent_lightgbm_cpu.txt
  E018_catboost_gpu.cbm
  holdout_predictions.parquet
```

`holdout_predictions.parquet` is row-level local evidence. Do not commit or upload it.

Expected terminal status:

```text
HOLDOUT_PREDICTIONS_FROZEN_PENDING_ADJUDICATION
```

### C. P5.2 — One-shot Holdout adjudication

Only after P5.1 completes successfully:

```powershell
python -m hcdr.run_p5 --stage adjudicate --run-id "<RUN_ID>" --bootstrap-replicates 1000
```

Expected output:

```text
artifacts/experiments/P5-<RUN_ID>/adjudication.json
```

Upload only this aggregate JSON (and optionally `run.json` and `protocol.json`) for review. Do not upload `holdout_predictions.parquet`, the model files, customer IDs or row-level labels.

The local-checkout one-shot markers are:

```text
artifacts/validation/p5_predictions_frozen.json
artifacts/validation/p5_holdout_consumed.json
```

The first binds the one permitted prediction set to a run ID; the second records that Holdout TARGET has been consumed. Do not delete, replace, or reset either marker.

### D. P6 — Final full-data refit and submission

Only after the adjudication report has been reviewed:

```powershell
python -m hcdr.run_p5 --stage final-refit --run-id "<RUN_ID>" --approve-final-refit
```

Expected outputs:

```text
artifacts/experiments/P5-<RUN_ID>/final_refit.json
artifacts/experiments/P5-<RUN_ID>/final_models/
artifacts/experiments/P5-<RUN_ID>/submission.csv
```

Check the recorded submission SHA-256 and compare the file against `sample_submission.csv` before upload to Kaggle.

## 7. Expected populations

| Partition | Rows | Positive TARGET |
|---|---:|---:|
| Development | 246,008 | 19,860 |
| Locked Holdout | 61,503 | 4,965 |
| All labelled training | 307,511 | 24,825 |
| Official Test | 48,744 | Not available |

The validation design estimates performance within the labelled Home Credit distribution. P1's domain validation found train/test covariate shift; therefore a successful Holdout result is not a guarantee of the same leaderboard performance.

## 8. Failure handling

- A `FAILED` prepare run has not read Holdout TARGET. If neither one-shot marker exists, inspect the error and correct the cause before retrying.
- Do not run adjudication unless `run.json` says `HOLDOUT_PREDICTIONS_FROZEN_PENDING_ADJUDICATION` and the prediction-freeze marker matches that run.
- If `p5_predictions_frozen.json` exists in this checkout, do not create another P5 prediction run, even if its `run.json` needs inspection or recovery.
- If `p5_holdout_consumed.json` exists in this checkout, Holdout is consumed; do not evaluate another P5 run.
- If adjudication exists, do not rerun it.
- If P6 final-refit artifacts are partially created, stop and inspect them before attempting recovery. Do not overwrite a frozen submission.
- No CPU fallback is allowed for E018 CatBoost GPU.
- E015 intentionally runs CPU to preserve its P3C reference definition.
