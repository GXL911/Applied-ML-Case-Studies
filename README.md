# Applied ML Case Studies

**Three empirical machine learning case studies across consumer credit risk, payment fraud detection, and hierarchical retail forecasting — built around statistical model selection, temporal distribution shift, and finite-budget decision conflicts.**

Instead of leaderboard chasing, each case study investigates a concrete decision-making failure mode backed by archived JSON receipts and CI-verified invariants:

| Case Study | Core Research Question | Key Archived Finding (Verified by CI against JSON Receipts) |
| :--- | :--- | :--- |
| **[Home Credit Default Risk](home-credit-default-risk/README.md)** | *How do controlled statistical gates separate real signal from noise?* | Locked P5 Holdout (`61,503` rows, DeLong `p = 0.083871`) rejected a `+0.000905` blend and selected **`E015`** (`Private 0.78621`); subsequent feature work (`E039`) reached **`OOF 0.788632` / `Private 0.79164`** without reopening P5 |
| **[IEEE-CIS Fraud Detection](ieee-cis-fraud-detection/README.md)** | *How do temporal drift and finite review budgets flip model rankings?* | **(1) High-Cardinality Drift**: Dropping raw `card1` alone explained **`93.76%`** (`+0.018715 / +0.019960`) of the gain; adding frequency added `+0.001245` with zero-crossing 95% CIs across all 4 windows.<br>**(2) AUC vs. Top-1% Review Conflict**: On W3 (`ProductCD=W`, 610 reviews), `E040` beat `E039` by `+0.001310` AUC yet caught **29 fewer frauds (`235` vs. `264`, `-10.98%`)**; `E042` (`rank_blend`) led overall AUC in `4/4` windows yet won W Top-1% in `0/4` |
| **[M5 Forecasting — Accuracy](m5-forecasting-accuracy/README.md)** | *Why can frozen historical backtests select the wrong future model?* | Frozen dev promotion gate (`min primary gain = 0.005`) rejected `728d` (`primary_mean_gain = 0.002651`, `advance: false`) and kept **`364d`** (`Private WRMSSE 0.59519`), yet `728d` achieved **`0.58589`** post-hoc on Private |

> **Chinese Full Walkthroughs (中文完整复盘)**：
> [Home Credit (`FROM_PROBLEM_TO_E039.md`)](home-credit-default-risk/docs/FROM_PROBLEM_TO_E039.md) ·
> [IEEE-CIS Fraud (`FROM_PROBLEM_TO_E040.md`)](ieee-cis-fraud-detection/docs/FROM_PROBLEM_TO_E040.md) ·
> [M5 Retail Forecasting (`FROM_START.md`)](m5-forecasting-accuracy/evidence/FROM_START.md)

---

## Featured Archived Findings (Re-Checked Automatically in CI)

### 1. High-Cardinality Feature Drift Attribution (IEEE-CIS 2×2 Ablation)

In [`E031_BOTTLENECK_RESULTS.md`](ieee-cis-fraud-detection/reports/E031_BOTTLENECK_RESULTS.md), decoupling **removing raw `card1`** (`E014 → E033`) from **adding train-side frequency encoding** (`E033 → E031`) shows that almost all overall AUC gain came from removing the drifting high-cardinality category itself:

| Validation Window | Drop Raw `card1` (`E033 − E014`) | Add Frequency (`E031 − E033`) | Total (`E031 − E014`) | Share from Dropping Raw `card1` |
| :--- | :---: | :---: | :---: | :---: |
| `W0` (28 days) | `+0.013113` | `+0.002165` | `+0.015278` | `85.8%` |
| `W0` cutoff (112 days) | `+0.015894` | `−0.000809` | `+0.015085` | `105.4%` |
| `W−1` cutoff (140 days) | `+0.007876` | `−0.000596` | `+0.007280` | `108.2%` |
| `W1` cutoff (84 days) | **`+0.018715`** | `+0.001245` *(95% CI crosses 0)* | **`+0.019960`** | **`93.76%`** |

### 2. Overall AUC vs. Finite Review-Budget Conflict (IEEE-CIS `W3`, Top-1% = 610 Reviews)

From [`e040_residual_results.json`](ieee-cis-fraud-detection/reports/e040_residual_results.json), optimizing overall ROC-AUC diverged sharply from fraud capture inside a fixed 1% manual-review budget on `ProductCD=W`:

| Model | Overall ROC-AUC (`W3`) | `W` Group AP | Fraud Hits @ Top 610 (`W` Top 1%) | Precision@610 |
| :--- | :---: | :---: | :---: | :---: |
| `E031` | `0.905214` | `0.247412` | `244` | `40.00%` |
| **`E039`** | `0.909297` | **`0.274364`** | **`264`** | **`43.28%`** |
| `E040` | `0.910607` (`+0.001310` vs `E039`) | `0.227537` | **`235`** (`−29` / `−10.98%`) | `38.52%` |
| `E042` (`rank_blend`) | **`0.913259`** *(highest in 4/4 windows)* | `0.256293` | `248` *(won Top-1% in 0/4 windows)* | `40.66%` |

---

## Model-Selection Lineage, Scores & Reproducibility Tiers

To keep frozen offline decisions distinct from post-hoc leaderboard observations, all archived late-submission scores are reported by exact experiment ID:

| Case Study | Frozen Offline Selected Model | Post-Hoc Best Public / Private (Archived) | Reproducibility Tier | CI Verification |
| :--- | :--- | :--- | :---: | :--- |
| **[Home Credit](home-credit-default-risk/README.md)** | **`E015`** (Locked P5 Holdout winner, DeLong `p=0.083871`, `OOF 0.785220` / `Private 0.78621`) | **Best Private (`E039`)**: `OOF 0.788632` / Public `0.79670` / **Private `0.79164`**<br>**Best Public (`E030`)**: `OOF 0.787480` / **Public `0.79906`** / Private `0.78941` | **R1 / R3** *(exact historical replay open items noted in subdir)* | 133 `pytest` + `ruff` |
| **[IEEE-CIS](ieee-cis-fraud-detection/README.md)** | **`E012`** (Strict past-only 3-window avg `0.881505`) vs. **`E014`** (Batch `0.887379`, `+0.005874` gap) | **Best Private (`E040`, Competition Batch)**: Public `0.938807` / **Private `0.912659`**<br>**Best Public (`E039`, Competition Batch)**: **Public `0.941146`** | **R1 / R2** *(E040 submission script references local E031 cache)* | 35 `pytest` *(incl. 7 future-invariance & delayed-feedback tests)* |
| **[M5](m5-forecasting-accuracy/README.md)** | **`364d` Incumbent** (Official dev winner; Public `0.67794` / **Private `0.59519`**) | **Post-hoc Best Private (`728d`, `advance: false`)**: Public `0.70492` / **Private `0.58589`** | **R1 / R2** *(ZIP-to-CSV SHA-256 replay pipeline)* | 7 real `pytest` WRMSSE reference tests + `compileall` |

> **Reproducibility Tiers (`R0–R4`)**: **R0** archived logs readable · **R1** unit tests, contracts & evidence checks run with zero Kaggle downloads · **R2** deterministic submission replay from saved artifacts · **R3** training scripts run from raw Kaggle archives · **R4** clean-room cross-machine numerical reproduction (not yet claimed).

---

## Causal Information Boundaries (Online vs. Batch)

- **IEEE-CIS Competition Batch (`F3`) vs. Strict Online (`F1`) & Delayed Feedback (`F2`)**: Competition submissions `E039`/`E040` include full unlabeled test-batch entity statistics (`feature_labels("batch")`), valid under Kaggle rules but invalid at real-time scoring cutoffs. [`online_causal_features.py`](ieee-cis-fraud-detection/online_causal_features.py) implements a single-pass, strictly causal streaming tracker (`StrictOnlineEntityTracker`) with JSON checkpoint/restore and configurable label confirmation delay (`F2`), verified in [`test_online_invariance.py`](ieee-cis-fraud-detection/tests/test_online_invariance.py) against **Future Append, Future Mutation, Future Entity, Delayed Future Labels, Same-Second Shuffle, Chunk Boundary, and Snapshot Restore** invariance.
- **M5 Independent WRMSSE Reference Verification**: [`m5_metrics.py`](m5-forecasting-accuracy/work/m5/m5_metrics.py) enforces explicit `ValueError` checks (never relying on bare `assert`s) and is verified in [`test_m5_metrics.py`](m5-forecasting-accuracy/tests/test_m5_metrics.py) against an independent naive 12-level reference WRMSSE scorer to `< 1e-12` parity.

---

## Quick Verification (Zero Kaggle Downloads Required)

```bash
# 0. Root README <-> Archived JSON Evidence Consistency Check
python -m pytest tests/test_evidence_consistency.py -q

# 1. Home Credit Default Risk (133 tests + ruff)
cd home-credit-default-risk
python -m pip install -e ".[dev]"
ruff check src tests && python -m pytest -q

# 2. IEEE-CIS Fraud Detection (35 tests incl. Strict Online Future-Invariance Suite)
cd ../ieee-cis-fraud-detection
python -m pip install pytest -r requirements.txt
python -m pytest -q

# 3. M5 Forecasting (Independent 12-level WRMSSE Reference Tests + Syntax Check)
cd ../m5-forecasting-accuracy
python -m pip install pytest numpy pandas scipy
python -m pytest -q && python -m compileall -q work/m5
```

---

## Repository Layout

```text
Applied-ML-Case-Studies/
├── home-credit-default-risk/    # Credit risk: relational Polars/DuckDB features, LightGBM, P0–P6 audit & 133 tests
├── ieee-cis-fraud-detection/    # Payment fraud: temporal embargo CV, drift forensics, strict online tracker & 35 tests
├── m5-forecasting-accuracy/     # Retail demand: 12-level WRMSSE scorer, reference tests, reconciliation & replay
├── tests/                       # Root evidence-consistency CI (README <-> archived JSON receipts)
├── COMPETITION_STANDARDS.md     # Shared repository standards for data hygiene and reproducibility
├── RESEARCH_PROTOCOL.md         # Controlled experiment, ablation, and decision-log protocol
└── .github/workflows/ci.yml     # Automated CI across all three case studies + evidence consistency
```
