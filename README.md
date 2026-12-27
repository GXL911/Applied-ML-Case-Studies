# Applied ML Case Studies

**Three end-to-end, reproducible applied machine learning studies across credit risk, payment fraud detection, and hierarchical retail demand forecasting.**

Rather than leaderboard chasing, each project is executed as an auditable applied ML investigation:

```text
Problem Reconstruction → Multi-Table Data Audit → Leakage-Safe Validation Design
→ Strong Baselines → Controlled Feature & Model Ablations → Statistical Adjudication → Exact Replay
```

> **Chinese Full Walkthroughs (中文完整复盘)**：
> [Home Credit (`FROM_PROBLEM_TO_E039.md`)](home-credit-default-risk/docs/FROM_PROBLEM_TO_E039.md) ·
> [IEEE-CIS Fraud (`FROM_PROBLEM_TO_E040.md`)](ieee-cis-fraud-detection/docs/FROM_PROBLEM_TO_E040.md) ·
> [M5 Retail Forecasting (`FROM_START.md`)](m5-forecasting-accuracy/evidence/FROM_START.md)

---

## Portfolio Summary (Verified Results)

| Case Study | Business Domain & Scale | Validation & Statistical Rigor | Key Technical Findings | Verified Kaggle Score | Automated Tests |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **[Home Credit Default Risk](home-credit-default-risk/README.md)** | **Consumer Credit Risk**<br>307,511 applications across 6 relational history tables | Frozen 5-fold CV (`246,008` dev) + single-use locked Holdout (`61,503` P5) with paired 95% CI adjudication | Relational & temporal recency features lifted OOF AUC from `0.7561 → 0.7885`; frozen holdout decision rule rejected non-significant blend gains instead of overfitting | **Public AUC: `0.79906`** (`E030`)<br>**Private AUC: `0.79164`** (`E039`) | 133 tests (`pytest` + `ruff` CI) |
| **[IEEE-CIS Fraud Detection](ieee-cis-fraud-detection/README.md)** | **Payment Fraud Detection**<br>49 controlled experiments (`E001–E049`) with temporal drift | Strict **30-day gap rolling temporal validation** (3 × 28-day windows) + product-group (`W`) error forensics | Exposed `card1` temporal drift (train-side frequency encoding gained **`+0.019960 AUC`**); isolated offline batch proxy-key behavior vs. online decision cutoffs | **Public AUC: `0.941146`** (`E039`)<br>**Private AUC: `0.912659`** (`E040`) | 31 tests (`pytest` CI) |
| **[M5 Forecasting — Accuracy](m5-forecasting-accuracy/README.md)** | **Hierarchical Retail Demand**<br>30,490 Walmart item × store series, full 12-level **WRMSSE** | Rolling multi-window backtests aligned to 12-level official WRMSSE + byte-exact SHA-256 submission replay | Combining 364/728-day bottom-up models with independent store-day volume (25%) & department share (50%) reconciliation cut Private WRMSSE from `0.63721` | **Private WRMSSE:**<br>**`0.59519`** (364d baseline)<br>**`0.58589`** (728d full) | Deterministic ZIP-to-CSV SHA-256 replay |

---

## Core Engineering & Modeling Principles

Shared governance is defined in [`COMPETITION_STANDARDS.md`](COMPETITION_STANDARDS.md) and [`RESEARCH_PROTOCOL.md`](RESEARCH_PROTOCOL.md):

1. **Leakage-Safe Validation Before Feature Engineering**: Every split contract (stratified + locked holdout for Home Credit; 30-day embargo rolling temporal splits for IEEE-CIS; strict cutoff `d_1913` / `d_1941` for M5) is frozen before feature iteration.
2. **Evidence & Statistical Adjudication Over Point Estimates**: Candidate models must beat the incumbent under paired evaluation (`95%` paired intervals / holdout gates), and negative or inconclusive ablations are preserved alongside winning runs.
3. **Separation of Competition Conventions vs. Production Validity**: Offline batch features (e.g., full test-batch proxy keys in IEEE-CIS) are explicitly flagged when they are valid under competition rules but invalid at real-time transaction cutoffs.
4. **Reproducible Code & Zero Raw-Data Bloat**: No raw Kaggle CSVs, ZIPs, or API credentials are committed. Every score is backed by deterministic scripts, unit tests, and audit JSON receipts.

---

## Quick Verification (Tests & Linting)

Unit tests run on synthetic fixtures with **no Kaggle data downloads required**:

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

To reproduce full Kaggle submissions from official competition archives, follow each project's `README.md` (requires a Kaggle account that has accepted the competition rules).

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
