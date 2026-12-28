# Applied ML Case Studies

**Three end-to-end applied machine learning studies across credit risk, payment fraud detection, and hierarchical retail demand forecasting — emphasizing leakage-safe validation, statistical adjudication, and honest separation of competition vs. production boundaries.**

```text
Problem Reconstruction → Multi-Table Data Audit → Leakage-Safe Validation Design
→ Strong Baselines → Controlled Feature & Model Ablations → Statistical Adjudication → Replay
```

> **Chinese Full Walkthroughs (中文完整复盘)**：
> [Home Credit (`FROM_PROBLEM_TO_E039.md`)](home-credit-default-risk/docs/FROM_PROBLEM_TO_E039.md) ·
> [IEEE-CIS Fraud (`FROM_PROBLEM_TO_E040.md`)](ieee-cis-fraud-detection/docs/FROM_PROBLEM_TO_E040.md) ·
> [M5 Retail Forecasting (`FROM_START.md`)](m5-forecasting-accuracy/evidence/FROM_START.md)

---

## Portfolio Summary (Model-Explicit Scores & Reproducibility Tiers)

To avoid conflating separate submissions, **frozen offline primary models**, **best public**, and **best private** Kaggle scores are reported explicitly by experiment ID (all scores come from archived late-submission records in this repository):

| Case Study | Domain & Scale | Validation Protocol | Key Technical Findings | Archived Kaggle Scores (Model-Explicit) | Reproducibility Tier | CI Tests |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| **[Home Credit Default Risk](home-credit-default-risk/README.md)** | **Consumer Credit Risk**<br>307,511 applications, 6 relational history tables | Frozen 5-fold CV (`246,008` dev) + single-use locked Holdout (`61,503` P5) with paired 95% CI | Relational & temporal recency features lifted OOF AUC `0.7561 → 0.7885`; locked holdout gate rejected non-significant blends | **Best Private / Final (`E039`)**: Public `0.79670` / **Private `0.79164`**<br>**Best Public (`E030`)**: **Public `0.79906`** / Private `0.78941` | **R1 / R3** *(exact historical replay open items noted in subdir)* | 133 tests + `ruff` |
| **[IEEE-CIS Fraud Detection](ieee-cis-fraud-detection/README.md)** | **Payment Fraud Detection**<br>49 controlled ablations (`E001–E049`) with temporal drift | Strict **30-day gap rolling temporal CV** (3 × 28-day windows) + product-group (`W`) error forensics | Exposed `card1` drift (train-side freq encoding **`+0.019960 AUC`**); explicitly separated **Competition Batch** proxy features from **Strict Online** causal features | **Best Private (`E040`, Competition Batch)**: Public `0.938807` / **Private `0.912659`**<br>**Best Public (`E039`, Competition Batch)**: **Public `0.941146`** *(see subdir ledger for full E001–E049 table)* | **R1 / R2** *(E040 depends on archived E031 artifacts/manifest)* | 31 tests |
| **[M5 Forecasting — Accuracy](m5-forecasting-accuracy/README.md)** | **Hierarchical Retail Demand**<br>30,490 Walmart series, full 12-level **WRMSSE** | Rolling multi-window backtests aligned to 12-level official WRMSSE + SHA-256 replay | Combining 364/728-day bottom-up models with independent store-day volume (25%) & department share (50%) reconciliation cut Private WRMSSE from `0.63721` | **364d Baseline**: **Private WRMSSE `0.59519`**<br>**728d Full Reconciliation**: **Private WRMSSE `0.58589`** | **R1 / R2** *(byte-exact ZIP-to-CSV SHA-256 replay)* | Syntax + replay CI |

### Reproducibility Tier Legend (`R0–R4`)

| Tier | Meaning |
| :---: | :--- |
| **R0** | Archived experiment logs and decision records are readable in-repo |
| **R1** | Metrics, data contracts, and unit tests verify cleanly with zero Kaggle downloads |
| **R2** | Submissions/predictions can be deterministically reconstructed from saved models/manifests |
| **R3** | End-to-end training code runs from raw Kaggle competition archives |
| **R4** | Clean-room end-to-end re-training verified within tight numerical tolerance across machines |

---

## Core Modeling & Evaluation Boundaries

Shared governance is defined in [`COMPETITION_STANDARDS.md`](COMPETITION_STANDARDS.md) and [`RESEARCH_PROTOCOL.md`](RESEARCH_PROTOCOL.md):

1. **Competition Batch vs. Production Online Discipline (IEEE-CIS)**: `E039`/`E040` include full unlabeled test-batch entity statistics (`entity_statistics` over concatenated stream), which are standard under Kaggle competition rules but **invalid at strict real-time transaction cutoffs**. Online-safe vs. batch-coupled features are explicitly tagged in code (`feature_labels("batch")`) and tracked separately in `ieee-cis-fraud-detection/`.
2. **Leakage-Safe Validation Before Feature Engineering**: Stratified + locked holdout for Home Credit; 30-day embargo rolling temporal splits for IEEE-CIS; strict cutoff `d_1913` / `d_1941` for M5.
3. **Statistical Adjudication & Negative Results Retained**: Candidate models must pass paired evaluation gates (`95%` paired intervals / holdout rules), and negative ablations remain documented alongside winning runs.
4. **Zero Raw-Data Bloat**: No raw Kaggle CSVs, ZIPs, or API credentials are committed.

---

## Quick Verification (No Kaggle Data Required)

Unit tests run on synthetic fixtures in seconds:

```bash
# 1. Home Credit Default Risk (Python 3.11–3.12)
cd home-credit-default-risk
python -m pip install -e ".[dev]"
ruff check src tests
pytest

# 2. IEEE-CIS Fraud Detection
cd ../ieee-cis-fraud-detection
python -m pip install pytest -r requirements.txt
python -m pytest

# 3. M5 Forecasting — Syntax & Replay Entry Check
cd ../m5-forecasting-accuracy
python -m compileall -q work/m5
```

To reproduce full training runs from official competition archives, follow each project's `README.md` (requires a Kaggle account that has accepted the competition rules).

---

## Repository Layout

```text
Applied-ML-Case-Studies/
├── home-credit-default-risk/    # Credit risk: relational Polars/DuckDB features, LightGBM, P0–P6 audit & 30 test modules
├── ieee-cis-fraud-detection/    # Payment fraud: temporal embargo CV, drift forensics, E001–E049 ablations & 16 test modules
├── m5-forecasting-accuracy/     # Retail demand: 12-level WRMSSE, hierarchical reconciliation & SHA-256 replay pipeline
├── COMPETITION_STANDARDS.md     # Shared repository standards for data hygiene and reproducibility
├── RESEARCH_PROTOCOL.md         # Controlled experiment, ablation, and decision-log protocol
└── .github/workflows/ci.yml     # Automated CI for Home Credit, IEEE-CIS, and M5
```
