# Sprint 02 — validation freeze and application-only baselines

P2 completed locally and supplied the frozen development folds used through P5. E003 application-only LightGBM reached 0.756122 pooled OOF AUC. [P2 review](../reports/audits/P2_BASELINE_REVIEW.md) · [P1 review](../reports/audits/P1_FINAL_REVIEW.md)

## Run

    git pull --ff-only
    python -m hcdr.run_p2

Optional `--threads 4` (default). P2 binds the reviewed `p1_final_gate.json` to SHA-256 `54378fa31edbd8635c133841e7da8186e6eea170a150964b4ee08a38938c98dd`. The program rehashes the raw CSVs, validates P1 attestation, runs pytest and Ruff, and checks the assignments before model fitting. The split uses labels for stratification. The baseline fit receives only development rows. [P1 rerun behavior](P1_FINAL_RUNBOOK.md)

## Frozen design

HCDR-VAL-v1.0: stable sort by SK_ID_CURR before seeded stratified 80/20 split (seed 2026), five seeded shuffled stratified dev folds (zero-based IDs). No verified calendar/group structure; split estimates train-like generalization only. Expected counts 246008 dev / 61503 holdout, verify actual. Three local parquet files + freeze.json under artifacts/validation. Existing assignments are verified against recomputation and hashes, not silently overwritten. Raw target used for stratification only at freeze, no holdout metrics. Official test not used in risk models.

## Preregistered baseline sequence

| ID | Hypothesis | Intervention |
|---|---|---|
| HCDR-E001 | Prior-only ranking has within-fold AUC .5 | DummyClassifier(strategy=prior) |
| HCDR-E002 | Linear additive signal improves over prior | Median imputation + missing indicator + scaling, one-hot categories, L2 logistic |
| HCDR-E003 | Nonlinear interactions may improve over E002 | LightGBM with native categorical treatment, fixed config |

Falsification: no improvement over stated comparator on dev OOF, or inconsistent fold evidence; inspect convergence and secondary metrics, no hard score threshold. Same dev rows/folds and 120 original application input fields for E002/E003; feature version application_raw_sentinel_aware_v1. No historical features or ratios. The one predefined semantic transformation maps employment 365243 to missing (state retained via missingness); nonfinite numerical values map to missing. Logistic and tree preprocessing differ by model requirements; contrast is pipeline-level, not isolated architecture effect. Logistic median/scale/one-hot vocabulary fit per training fold; validation-only categories ignored, missing explicit category. LightGBM category vocabulary fit per training fold; unknown and missing both NaN. No early stopping: 1200 trees fixed in existing config, 4 CPU threads by default, no search. Prior predictions can differ very slightly by fold, pooled dummy AUC need not equal .5; report mean fold AUC as well.

Metrics: pooled and fold ROC-AUC, AP, log loss, Brier. Report paired OOF differences on identical dev samples; no independent-fold significance inference. Prespecified subgroup diagnostics: EXT_SOURCE_1 missing, NAME_CONTRACT_TYPE, 8 source-availability/parent-gap flags (not model inputs). Per-group AUC/AP/log loss/Brier when each class >=20, otherwise only counts. Diagnostic, not fairness or target-domain validation. Domain-score stress test deferred to a separate sensitivity run: do not use official test labels or density reweighting. No holdout calibration or selection.

Each attempt writes `artifacts/experiments/P2-<run_id>/run.json`. Successful attempts also save their local OOF predictions. The reviewed aggregate baseline is `reports/audits/p2_baseline_summary.json`. It records the configuration and fold hashes, versions, timing, convergence, and subgroup metrics. The memory measurement is process peak.

## Gate for P3

Require tests/lint, exact split invariants, complete finite OOF for each model, valid probabilities, convergence review, metrics reconciliation, and preserve restrictions from P1. If blocked fix only the defect and record new run. Do not choose production model based on these baselines. Later P3 compare feature families using same frozen folds.
