# Applied ML Case Studies

**Three empirical machine learning case studies across consumer credit risk, payment fraud detection, and hierarchical retail forecasting — built around statistical model selection, temporal distribution shift, causal online protocols, and finite-budget decision conflicts.**

Instead of leaderboard chasing, each case study investigates a concrete decision-making failure mode backed by archived JSON receipts and CI-verified invariants:

| Case Study | Core Research Question | Key Archived Finding (Verified by CI against JSON Receipts) |
| :--- | :--- | :--- |
| **[Home Credit Default Risk](home-credit-default-risk/README.md)** | *How do controlled statistical gates separate real signal from noise?* | Locked P5 Holdout (`61,503` rows, DeLong `p = 0.083871`) rejected a `+0.000905` blend and selected **`E015`** (`Private 0.78621`); subsequent feature work (`E039`) reached **`OOF 0.788632` / `Private 0.79164`** without reopening P5 |
| **[IEEE-CIS Fraud Detection](ieee-cis-fraud-detection/README.md)** | *How do temporal drift, online causality, and finite review budgets flip model rankings?* | **(1) High-Cardinality Drift**: Dropping raw `card1` alone explained **`93.76%`** (`+0.018715 / +0.019960`) of the gain; adding frequency added `+0.001245` (zero-crossing 95% CI in 4/4 windows).<br>**(2) Online Lookahead Ranking Flip (`F3 → F1`)**: Clean-room retraining shows removing future-batch lookahead drops `E040` by `−0.008866` AUC on `w3` and **flips the winner to `E031` (`0.902922` > `E040` `0.901741`)**; meanwhile strictly causal **7-day delayed fraud feedback (`F2`)** lifts `E040` to **`0.943711` AUC** (`4.2×` `W-AP`).<br>**(3) AUC vs. Top-1% Review Conflict**: On `w3` (`ProductCD=W`, 610 reviews), `E040` beat `E039` by `+0.001310` AUC yet caught **29 fewer frauds (`235` vs. `264`, `-10.98%`)** |
| **[M5 Forecasting — Accuracy](m5-forecasting-accuracy/README.md)** | *Why can frozen historical backtests select the wrong future model?* | Frozen dev promotion gate (`min primary gain = 0.005`) rejected `728d` (`primary_mean_gain = 0.002651`, `advance: false`) and kept **`364d`** (`Private WRMSSE 0.59519`), yet `728d` achieved **`0.58589`** post-hoc on Private |

> **Chinese Full Walkthroughs (中文完整复盘)**：
> [Home Credit (`FROM_PROBLEM_TO_E039.md`)](home-credit-default-risk/docs/FROM_PROBLEM_TO_E039.md) ·
> [IEEE-CIS Fraud (`FROM_PROBLEM_TO_E040.md`)](ieee-cis-fraud-detection/docs/FROM_PROBLEM_TO_E040.md) ·
> [M5 Retail Forecasting (`FROM_START.md`)](m5-forecasting-accuracy/evidence/FROM_START.md)

---

## Featured Empirical Findings (Re-Checked Automatically in CI)

### 1. Clean-Room `F0–F3` Online vs. Batch & Delayed-Feedback Benchmark (IEEE-CIS)

Executed cleanly from official raw Kaggle CSVs with zero legacy cache dependencies ([full report](ieee-cis-fraud-detection/reports/ONLINE_DECISION_BENCHMARK.md) · [JSON receipt](ieee-cis-fraud-detection/reports/online_decision_benchmark.json)), reproducing all 6 archived `F3` controls to **6 decimal places**:

| Protocol (Information Available at Decision Time `t`) | `long84` `E040` AUC / `W-AP` / Amount Recall@1% | `w3` `E031` vs `E040` AUC (`W` Top-1% Hits) | Key Insight |
| :--- | :---: | :---: | :--- |
| **`F0` Frozen History** (static train-cutoff snapshot) | `0.888123` / `0.1369` / `14.3%` | **`0.903260`** (`232`) vs `0.902533` (`210`) | Outperforms naive unbounded online counts (`F1`) over 84 days (`F1−F0 = −0.005341`) |
| **`F1` Strict Online** (causal streaming `X_{1:t}`, `t' < t`) | `0.882782` / `0.1317` / `14.2%` | **`0.902922`** (`229`) vs `0.901741` (`200`) | **Reverses `w3` model ranking**: `E031` beats `E039` and `E040` once lookahead is removed |
| **`F3` Competition Batch** (unlabeled full batch, non-causal) | `0.889960` / `0.1610` / `14.5%` | `0.905214` (`244`) vs **`0.910607`** (`235`) | Inflates `E040` by **`+0.0072` (`long84`) / `+0.0089` (`w3`)** over `F1` (`95% CI > 0`) |
| **`F2` Delayed Feedback (`30d` lag)** (`t_i + 30d <= t`) | `0.922674` / `0.3985` / `17.1%` | `0.921025` (`362`) vs **`0.926284`** (`378`) | Causal 30-day chargeback feedback triples `W-AP` and beats non-causal `F3` |
| **`F2` Delayed Feedback (`7d` lag)** (`t_i + 7d <= t`) | **`0.943711`** / **`0.5529`** / **`23.5%`** | `0.936776` (`442`) vs **`0.942257`** (`451`) | Compressing label delay `30d → 7d` beats offline tuning by **~5×–8×** (`93.9%` real-time precision) |

### 2. High-Cardinality Feature Drift Attribution (IEEE-CIS 2×2 Ablation)

In [`E031_BOTTLENECK_RESULTS.md`](ieee-cis-fraud-detection/reports/E031_BOTTLENECK_RESULTS.md), decoupling **removing raw `card1`** (`E014 → E033`) from **adding train-side frequency encoding** (`E033 → E031`) shows that almost all overall AUC gain came from removing the drifting high-cardinality category itself:

| Validation Window | Drop Raw `card1` (`E033 − E014`) | Add Frequency (`E031 − E033`) | Total (`E031 − E014`) | Share from Dropping Raw `card1` |
| :--- | :---: | :---: | :---: | :---: |
| `W0` (28 days) | `+0.013113` | `+0.002165` | `+0.015278` | `85.8%` |
| `W0` cutoff (112 days) | `+0.015894` | `−0.000809` | `+0.015085` | `105.4%` |
| `W−1` cutoff (140 days) | `+0.007876` | `−0.000596` | `+0.007280` | `108.2%` |
| `W1` cutoff (84 days) | **`+0.018715`** | `+0.001245` *(95% CI crosses 0)* | **`+0.019960`** | **`93.76%`** |

### 3. Overall AUC vs. Finite Review-Budget Conflict (IEEE-CIS `W3`, Top-1% = 610 Reviews)

From [`e040_residual_results.json`](ieee-cis-fraud-detection/reports/e040_residual_results.json), optimizing overall ROC-AUC diverged sharply from fraud capture inside a fixed 1% manual-review budget on `ProductCD=W` (and switching from retrospective window Top-1% to daily 1% batch drops `E040` caught frauds by a further `4.8%–6.7%`):

| Model | Overall ROC-AUC (`W3`, `F3`) | `W` Group AP | Fraud Hits @ Top 610 (`W` Top 1%) | Precision@610 |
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
| **[IEEE-CIS](ieee-cis-fraud-detection/README.md)** | **`E031`** (`F1` Strict Online `w3`: `0.902922`) · **`E012`** (3-window past-only `0.881505`) | **Best Private (`E040`, Competition Batch)**: Public `0.938807` / **Private `0.912659`**<br>**Best Public (`E039`, Competition Batch)**: **Public `0.941146`** | **R1 / R2 / R3** *(clean-room `online_decision_benchmark.py` verified to 6 decimals on raw CSVs)* | 36 `pytest` *(incl. 7 future-invariance & operational review tests)* |
| **[M5](m5-forecasting-accuracy/README.md)** | **`364d` Incumbent** (Official dev winner; Public `0.67794` / **Private `0.59519`**) | **Post-hoc Best Private (`728d`, `advance: false`)**: Public `0.70492` / **Private `0.58589`** | **R1 / R2** *(ZIP-to-CSV SHA-256 replay pipeline)* | 10 real `pytest` WRMSSE, reconciliation & replay tests + `compileall` |

> **Reproducibility Tiers (`R0–R4`)**: **R0** archived logs readable · **R1** unit tests, contracts & evidence checks run with zero Kaggle downloads · **R2** deterministic submission replay from saved artifacts · **R3** clean-room training runs from official raw Kaggle CSVs · **R4** cross-machine full numerical reproduction.

---

## Unified CLI & Quick Verification

```bash
# 1. Zero-download offline verification across all suites (185 tests)
python -m case_studies verify --case all

# 2. Clean-room IEEE-CIS F0-F3 online-vs-batch & review-budget benchmark (requires official raw CSVs)
python -m case_studies run --case ieee-cis \
  --data-root /path/to/ieee-fraud-detection/raw \
  --output ieee-cis-fraud-detection/reports/online_decision_benchmark.json
```

---

## Repository Layout

```text
Applied-ML-Case-Studies/
├── case_studies.py              # Unified CLI (`verify` offline suites + `run` clean-room benchmarks)
├── home-credit-default-risk/    # Credit risk: relational Polars/DuckDB features, LightGBM, P0–P6 audit & 133 tests
├── ieee-cis-fraud-detection/    # Payment fraud: F0-F3 clean-room benchmark, strict online tracker, drift forensics & 36 tests
├── m5-forecasting-accuracy/     # Retail demand: 12-level WRMSSE scorer, reference tests, reconciliation & replay
├── tests/                       # Root evidence-consistency CI (README <-> archived JSON receipts)
├── COMPETITION_STANDARDS.md     # Shared repository standards for data hygiene and reproducibility
├── RESEARCH_PROTOCOL.md         # Controlled experiment, ablation, and decision-log protocol
└── .github/workflows/ci.yml     # Automated CI across all three case studies + evidence consistency
```
