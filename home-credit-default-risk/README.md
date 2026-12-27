# Home Credit Default Risk — HCDR-01

**Research closed. E030 leads Public AUC at 0.79906. E039 leads Private AUC at 0.79164.**

Project Charter: **v1.0**  
Validation Protocol: **HCDR-VAL-v1.0 (frozen)**

## Objective

Reconstruct and evaluate a credit-risk prediction pipeline for the Home Credit Default Risk competition. The project covers data provenance, multi-table data audit, validation design, feature engineering, model comparison, error analysis, calibration, robustness, reproducibility, and a final research report.

The target is the competition's TARGET field. TARGET=1 denotes the competition-defined payment-difficulty outcome. It should not be casually relabelled as every possible form of financial default.

The official competition metric is ROC-AUC. This project also evaluates probability quality and error characteristics because ROC-AUC alone does not establish calibration or decision utility.

## Start here

1. Follow the reasoning from the competition statement to E039. [Walkthrough in Chinese](docs/FROM_PROBLEM_TO_E039.md) · [Charter](docs/PROJECT_CHARTER.md) · [Frozen validation protocol](docs/VALIDATION_PROTOCOL.md)
2. Read the high-scoring solutions alongside their code, then work through the examples and design a controlled experiment. [High-scoring solutions walkthrough in Chinese](docs/HIGH_SCORING_SOLUTIONS_WALKTHROUGH.md)
3. Follow the evidence below from the application baseline through the locked holdout decision. The development runs use the same five folds on 246,008 applications. The P5 holdout contains 61,503 applications from the labelled population. [Decision log](docs/DECISION_LOG.md) · [Repository P5 procedure](docs/P5_RUNBOOK.md)
4. Use the stage runbooks for commands and the phase plan for acceptance criteria. [Setup](docs/P0_RUNBOOK.md) · [Data audit](docs/DATA_AUDIT_PROTOCOL.md) · [Experiment protocol](docs/EXPERIMENT_PROTOCOL.md) · [Phase plan](docs/PHASE_PLAN.md)

## Verified results

| Stage | Recorded result | Evidence |
|---|---|---|
| P1 data audit | Conditional pass for research use. The reviewed gate supplies the fingerprint used by P2. | [P1 review](reports/audits/P1_FINAL_REVIEW.md) · [P1 runbook](docs/P1_FINAL_RUNBOOK.md) |
| P2 baseline | E003 LightGBM with application fields reached 0.756122 development OOF AUC. | [P2 review](reports/audits/P2_BASELINE_REVIEW.md) · [P2 runbook](docs/P2_RUNBOOK.md) |
| P3A application ratios | E004A reached 0.764688 development OOF AUC. | [P3A review](reports/audits/P3A_APPLICATION_REVIEW.md) |
| P3B relational features | E011 combined six historical sources and reached 0.783069 development OOF AUC. | [P3B review](reports/audits/P3B_RELATIONAL_REVIEW.md) |
| P3C recent history | E015 reached 0.785220 development OOF AUC. It uses 289 inputs and CPU LightGBM. | [P3C review](reports/audits/P3C_TEMPORAL_REVIEW.md) · [E015 feature builder](src/hcdr/run_p4.py) |
| P4 model and ensemble comparison | E015 stayed the reference. The equal-weight E015/E018 blend went forward to P5. | [P4 final runbook](docs/P4_FINAL_RUNBOOK.md) · [Local P4 result](reports/audits/P4_FINAL_ADJUDICATION_20261127T103407977427Z.md) |
| P5 locked holdout | 0.787852 AUC for E015 and 0.788757 for the blend. The paired 95% interval for the gain includes zero, so the frozen decision rule retained E015. | [Recorded P5 execution](docs/P5_LOCAL_EXECUTION.md) · [Local P5 result](reports/audits/p5_holdout_summary_20261128T063559827247Z.json) |
| P6 full fit and late submissions | E015 scored 0.79286 public and 0.78621 private. The latest-five variant with order features had the highest private score of the four at 0.78884. | [Kaggle scores and submission IDs](reports/audits/p6_kaggle_scores_20261128T093200839202Z.json) · [Full-fit entry point](src/hcdr/run_p6.py) |
| P6 follow-up | E021 added two active-bureau ratios. E030 added three latest-approved-application fields and reached 0.787480 development OOF, 0.79906 Public and 0.78941 Private. | [E021 score](reports/audits/p6_e021_kaggle_score_20261128T120854912502Z.json) · [E030 score](reports/audits/p6_e030_kaggle_score_20261128T184828635851Z.json) |
| Coverage and ranking audit | Fixed composition stresses retain E030 as the leading scored single model. An equal blend with the latest-five-order model reaches 0.788466 development OOF. | [Pipeline audit and decision](reports/audits/PIPELINE_BOTTLENECK_REVIEW_20261128T185439446210Z.md) · [Stress protocol](docs/DOMAIN_SENSITIVITY.md) |
| P6 fixed blend submission | The equal E030/payment-order blend scored 0.79771 Public and 0.79095 Private. Private AUC improved by 0.00154 over E030. | [Kaggle score and submission ID](reports/audits/p6_e030_k5_blend_kaggle_score_20261128T185439446210Z.json) |
| P6 POS and three-model follow-up | E039 scored 0.79670 Public and 0.79164 Private, +0.00223 Private over E030. The three-model blend scored 0.79724 Public and 0.79085 Private. | [Kaggle scores and submission IDs](reports/audits/p6_e039_three_model_kaggle_scores_20261128T193914186921Z.json) · [POS comparison](reports/audits/POS_OBLIGATIONS_REVIEW_20261128T193511692950Z.md) |
| P7 final checks | Replayed the payment selection and nested bureau partitions. The remaining-only and monthly-peak comparisons left E039 as the final Private benchmark. | [Final checks and three worked exercises](reports/P7_FINAL_CHECKS.md) · [Closeout protocol](docs/P7_CLOSEOUT_CHECKS.md) |
| P7 online follow-up | Kaggle scored E041–E044. E041 led the new candidates on Private at 0.79116 and E042 led them on Public at 0.79884. | [Four scoring receipts](reports/audits/p6_closeout_kaggle_scores_20261129T032201361533Z.json) · [Exact replay entry point](src/hcdr/run_p6_closeout.py) |

## Closeout

The E039 closeout records the final scores and the lessons taken from the winners. The final checks report contains the development comparisons, worked exercises and four late scoring results. The earlier P7 report contains the model card. With the matching local artifacts, use `python scripts/verify_release_replay.py` in the CatBoost research environment for the first nine submissions. In the CPU environment, use `python -m hcdr.run_p6_closeout --verify RUN_DIR` for E041–E044. Exact historical training replay remains open. [E039 closeout](reports/P7_E039_CLOSEOUT.md) · [Final checks](reports/P7_FINAL_CHECKS.md) · [P7 model card](reports/P7_FINAL_REPORT.md) · [Phase plan](docs/PHASE_PLAN.md)

## Installment comparison

Home Aloan's Ryan reported summaries of the last two, three and five payments, along with windows anchored on scheduled due dates. The local comparison held the original LightGBM settings and the five development folds fixed. The refitted E015 predictions matched the historical OOF predictions exactly. [Winner write-up](https://www.kaggle.com/competitions/home-credit-default-risk/discussion/64821)

| Input | Development OOF AUC | Public AUC | Private AUC |
|---|---:|---:|---:|
| E015 | 0.785220 | 0.79286 | 0.78621 |
| E015 plus actual-payment 30-day summaries | 0.784566 | 0.79264 | 0.78810 |
| E015 plus latest-five-record summaries | 0.785365 | 0.79322 | 0.78779 |
| E015 plus latest-five-record summaries and order features | 0.785514 | 0.79225 | 0.78884 |

The last arm uses the same payment records as the third arm. It compares the mean signed payment lag and late-record proportion of the last two records with those of the other selected records. The paired 95% interval for that arm's development gain over E015 was [−0.000483, +0.001071]. Its Kaggle private score was 0.00263 higher than E015. P6 fit each arm on all 307,511 labelled applications and verified exact CSV replay from each saved booster for the 48,744 test IDs. [Development report](reports/audits/installment_recency_20261128T092011144559Z.json) · [Kaggle scores](reports/audits/p6_kaggle_scores_20261128T093200839202Z.json)

From the project directory, start a run with `python -m hcdr.run_installment_recency --workers 3`. Use `--resume RUN_DIR` with the printed directory to reuse its feature snapshot and completed fold checkpoints. The snapshot and row-level predictions live under the ignored `artifacts/` directory. [Experiment code](src/hcdr/run_installment_recency.py) · [Tests](tests/test_installment_recency.py)

To train all four full-fit models and generate their CSVs, run `python -m hcdr.run_p6 --workers 3`. Replay an existing batch with `python -m hcdr.run_p6 --verify RUN_DIR`. The scored batch is under `artifacts/experiments/P6-20261128T093200839202Z/`. [P6 code](src/hcdr/run_p6.py)

## Code and evidence locations

Reviewed aggregate reports live under `reports/audits/`. Frozen assignments, local run metadata and row-level predictions live under the ignored `artifacts/` directory. A clean checkout needs the matching local data and artifacts for historical replay. The byte-checked audits and sources use explicit Git attributes to preserve the recorded hashes across checkouts.

## Dataset inventory

Expected official files:

- application_train.csv
- application_test.csv
- bureau.csv
- bureau_balance.csv
- previous_application.csv
- POS_CASH_balance.csv
- credit_card_balance.csv
- installments_payments.csv
- HomeCredit_columns_description.csv
- sample_submission.csv

Expected row/column counts in historical descriptions are reference checks only. The local download is authoritative for the actual run and must be audited before any count is treated as verified.

## Local data layout

Place downloaded files under data/raw/original/. This path is ignored by Git.

- data/raw/original/ — untouched downloaded files
- data/interim/ — temporary cleaned or aggregated tables
- data/processed/ — model-ready tables
- data/manifest.local.yaml — local machine metadata (ignored)

Track only data/manifest.template.yaml and non-sensitive aggregate audit reports.

## Environment setup

Use Python 3.11 or 3.12. From this directory:

1. Create and activate a virtual environment.
2. Install the project and development dependencies with: python -m pip install -e ".[dev]"
3. Put the ten official CSV files under data/raw/original/.
4. Generate a metadata-only manifest with: python -m hcdr.data_audit --data-dir data/raw/original --output data/manifest.local.yaml
5. Run tests with: pytest
6. Run lint with: ruff check src tests

See docs/DATA_DOWNLOAD.md for browser and Kaggle CLI download instructions.

The audit command records file hashes, sizes, row/column counts, and inferred schema. It does not replace the full P1 data-quality and temporal audit. It returns a non-zero status if any expected file is missing.

## Compute strategy

Start CPU-first. Use Polars or DuckDB for large-table profiling and aggregation, Parquet for intermediates, scikit-learn for validation and metrics, LightGBM as the first strong tree baseline, and CatBoost as a model-family comparison. A GPU is not required for the initial research plan.
