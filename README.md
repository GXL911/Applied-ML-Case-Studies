# Applied ML Case Studies

**Three empirical machine learning case studies across consumer credit risk, payment fraud detection, and hierarchical retail forecasting — built around statistical model selection, temporal information availability, delayed feedback, and finite-budget decision conflicts.**

Instead of leaderboard chasing, each case study investigates a concrete decision-making failure mode backed by archived JSON receipts and CI-verified invariants:

| Case Study | Core Research Question | Key Archived Finding (Verified by CI against JSON Receipts) |
| :--- | :--- | :--- |
| **[Home Credit Default Risk](home-credit-default-risk/README.md)** | *How do controlled statistical gates separate real signal from noise?* | Locked P5 Holdout (`61,503` rows, DeLong `p = 0.083871`) rejected a `+0.000905` blend and selected **`E015`** (`Private 0.78621`); subsequent feature work (`E039`) reached **`OOF 0.788632` / `Private 0.79164`** without reopening P5 |
| **[IEEE-CIS Fraud Detection](ieee-cis-fraud-detection/README.md)** | *When does more information help — and when does it hurt — under temporal drift and fixed review budgets?* | **(1) High-Cardinality Drift**: Dropping raw `card1` alone explained **`93.76%`** (`+0.018715 / +0.019960`) of the gain; adding frequency added `+0.001245` (zero-crossing 95% CI in 4/4 windows).<br>**(2) Information Availability & Batch Dependence (`F0–F3`)**: On `w3`, removing batch lookahead (`F3 → F1`) flips the single-model point estimate from `E040` to `E031` (`0.902922 > 0.901741`) with a statistically significant 4-way batch-dependence interaction **`I = +0.006573`** (`3d block CI [+0.002492, +0.012585]`). On `long84`, rank E040 scores at day end and review the top 1% each day (`2,432` total across 84 days). With simulated complete 7-day feedback, false positives fall from 392 to 96 and amount recall rises from 13.22% to 23.39%. The separate **AUC** decomposition attributes `+0.031753` to historical supervision and `+0.029176` to live feedback.<br>**(3) AUC vs. Top-1% Review Conflict**: On `w3` (F3, ProductCD=W), E040 had higher W AUC than E039 but caught **29 fewer frauds (235 vs. 264)** at 610 reviews, covering **19,021.97 more** in labeled fraud amount |
| **[M5 Forecasting — Accuracy](m5-forecasting-accuracy/README.md)** | *Why can frozen historical backtests select the wrong future model?* | Frozen dev promotion gate (`min primary gain = 0.005`) rejected `728d` (`primary_mean_gain = 0.002651`, `advance: false`) and kept **`364d`** (`Private WRMSSE 0.59519`), yet `728d` achieved **`0.58589`** post-hoc on Private |

> **Chinese Full Walkthroughs (中文完整复盘)**：
> [Home Credit (`FROM_PROBLEM_TO_E039.md`)](home-credit-default-risk/docs/FROM_PROBLEM_TO_E039.md) ·
> [IEEE-CIS Fraud (`FROM_PROBLEM_TO_E040.md`)](ieee-cis-fraud-detection/docs/FROM_PROBLEM_TO_E040.md) ·
> [M5 Retail Forecasting (`FROM_START.md`)](m5-forecasting-accuracy/evidence/FROM_START.md)

---

## Featured Empirical Findings (Re-Checked Automatically in CI)

### 1. Clean-Room `F0–F3` Information Availability, `B1` History-vs-Live & `B4` Drift Ablation (IEEE-CIS)

Executed cleanly from official raw Kaggle CSVs with zero legacy cache dependencies ([full report](ieee-cis-fraud-detection/reports/ONLINE_DECISION_BENCHMARK.md) · [JSON receipt](ieee-cis-fraud-detection/reports/online_decision_benchmark.json)), reproducing all **8 archived `F3` controls** (`E031`, `E039`, `E040`, `E042_original_batch`) to **6 decimal places**:

| Protocol (Information Available at Decision Time `t`) | `long84` `E040` AUC / `W-AP` / Daily-1% FP (`2,432` total across 84 days) | `w3` `E031` vs `E040` AUC (`W` Top-1% Hits) | Key Verified Finding |
| :--- | :---: | :---: | :--- |
| **`F0` Frozen History** (static train-cutoff snapshot) | `0.888123` / `0.1369` / `391` FP | **`0.903260`** (`232`) vs `0.902533` (`210`) | Beats naive unlabeled streaming (`F1`) over 84d (`F1−F0 = −0.005341`); `B4` shows **all 5** unlabeled statistics individually degraded AUC |
| **`F1` Strict Online** (causal streaming `X_{1:t}`, `t' < t`) | `0.882782` / `0.1317` / `392` FP | **`0.902922`** (`229`) vs `0.901741` (`200`) | Point-estimate flip to `E031`; 4-way interaction **`I = +0.006573`** (`3d CI [+0.002492, +0.012585]`) supports greater dependence on batch lookahead for `E040` in this window |
| **`F3` Competition Batch** (unlabeled full batch, non-causal) | `0.889960` / `0.1610` / `384` FP | `0.905214` (`244`) vs **`0.910607`** (`235`) | Inflates `E040` by **`+0.0072` (`long84`) / `+0.0089` (`w3`)** over `F1` (`95% CI > 0`) |
| **`F2` Delayed 30d *(sim.)*** (`t_i + 30d <= t`) | `0.922674` / `0.3985` / `233` FP | `0.921025` (`362`) vs **`0.926284`** (`378`) | On 28d `w3`, `F2-H30 == F2-L30` (`max diff = 0.0`) proves **`+0.024543` came 100% from historical training labels** |
| **`F2` Delayed 7d *(sim.)*** (`t_i + 7d <= t`) | **`0.943711`** / **`0.5529`** / **`96` FP** (`−75.5%`) | `0.936776` (`442`) vs **`0.942257`** (`451`) | AUC gain splits into `Δ_history = +0.031753` + `Δ_live = +0.029176` (`long84`); at 1% per day (`2,432` total across 84 days), lifts Fraud Amount Recall **`+77.0%`** (`13.22% → 23.39%`) |

*(Note: `w3` is the final 28 days of `long84` with a later training cutoff; `F2` uses simulated complete label observation at fixed lag `d` rather than selective-label production feedback.)*

### 2. High-Cardinality Feature Drift Attribution (IEEE-CIS 2×2 Ablation)

In [`E031_BOTTLENECK_RESULTS.md`](ieee-cis-fraud-detection/reports/E031_BOTTLENECK_RESULTS.md), decoupling **removing raw `card1`** (`E014 → E033`) from **adding train-side frequency encoding** (`E033 → E031`) shows that almost all overall AUC gain came from removing the drifting high-cardinality category itself:

| Validation Window | Drop Raw `card1` (`E033 − E014`) | Add Frequency (`E031 − E033`) | Total (`E031 − E014`) | Share from Dropping Raw `card1` |
| :--- | :---: | :---: | :---: | :---: |
| `W0` (28 days) | `+0.013113` | `+0.002165` | `+0.015278` | `85.8%` |
| `W0` cutoff (112 days) | `+0.015894` | `−0.000809` | `+0.015085` | `105.4%` |
| `W−1` cutoff (140 days) | `+0.007876` | `−0.000596` | `+0.007280` | `108.2%` |
| `W1` cutoff (84 days) | **`+0.018715`** | `+0.001245` *(95% CI crosses 0)* | **`+0.019960`** | **`93.76%`** |

### 3. Which review queue would you choose? (IEEE-CIS w3)

On the same ProductCD=W subset, using F3 competition-batch scores and ranking the entire window, E040 has higher AUC but catches fewer cases at 610 reviews. It captures more fraud amount. The preferred model depends on the objective and budget.

| Model | W AUC | Reviews | Fraud hits | Fraud amount captured |
| --- | ---: | ---: | ---: | ---: |
| E039 | 0.868318 | 610 | 264 | 67,236.60 |
| E040 | 0.872741 | 610 | 235 | 86,258.57 |

[Archived review curves](ieee-cis-fraud-detection/reports/online_decision_benchmark.json) · `windows.w3.results.F3_competition_batch → e039/e040 → product_w.review_budget_curve`.

At 61 reviews E040 trails on both measures. These are descriptive, post-hoc rankings. The amounts are sums of TransactionAmt on labeled frauds, without recovery or cost assumptions. This window-level exercise is separate from the 84-day daily review simulation above.

**Overall AUC and W-group metrics**


From [`e040_residual_results.json`](ieee-cis-fraud-detection/reports/e040_residual_results.json), optimizing overall ROC-AUC diverged sharply from fraud capture inside a fixed 1% manual-review budget on `ProductCD=W`:

| Model | Overall ROC-AUC (`W3`, `F3`) | `W` Group AP | Fraud Hits @ Top 610 (`W` Top 1%) | Precision@610 |
| :--- | :---: | :---: | :---: | :---: |
| `E031` | `0.905214` | `0.247412` | `244` | `40.00%` |
| **`E039`** | `0.909297` | **`0.274364`** | **`264`** | **`43.28%`** |
| `E040` | `0.910607` (`+0.001310` vs `E039`) | `0.227537` | **`235`** (`−29` / `−10.98%`) | `38.52%` |
| `E042_original_batch` | **`0.913259`** *(highest in 4/4 windows)* | `0.256316` | `248` *(won Top-1% in 0/4 windows)* | `40.66%` |

---

## Model-Selection Lineage, Scores & Reproducibility Tiers

To keep frozen offline decisions distinct from post-hoc leaderboard observations, all archived late-submission scores are reported by exact experiment ID:

| Case Study | Frozen Offline Selected Model | Post-Hoc Best Public / Private (Archived) | Reproducibility Tier | CI Verification |
| :--- | :--- | :--- | :---: | :--- |
| **[Home Credit](home-credit-default-risk/README.md)** | **`E015`** (Locked P5 Holdout winner, DeLong `p=0.083871`, `OOF 0.785220` / `Private 0.78621`) | **Best Private (`E039`)**: `OOF 0.788632` / Public `0.79670` / **Private `0.79164`**<br>**Best Public (`E030`)**: `OOF 0.787480` / **Public `0.79906`** / Private `0.78941` | **R1 / R3** *(exact historical replay open items noted in subdir)* | 133 `pytest` + `ruff` |
| **[IEEE-CIS](ieee-cis-fraud-detection/README.md)** | **`E031`** (`F1` Strict Online `w3`: `0.902922`) · **`E012`** (3-window past-only `0.881505`) | **Best Private (`E040`, Competition Batch)**: Public `0.938807` / **Private `0.912659`**<br>**Best Public (`E039`, Competition Batch)**: **Public `0.941146`** | **R1 / R2 / R3** *(clean-room `online_decision_benchmark.py` verified to 6 decimals across all 8 archived controls)* | 40 `pytest` *(incl. cross-chunk buffering, sklearn tie-parity & B1 tests)* |
| **[M5](m5-forecasting-accuracy/README.md)** | **`364d` Incumbent** (Official dev winner; Public `0.67794` / **Private `0.59519`**) | **Post-hoc Best Private (`728d`, `advance: false`)**: Public `0.70492` / **Private `0.58589`** | **R1 / R2** *(ZIP-to-CSV SHA-256 replay pipeline)* | 10 real `pytest` WRMSSE, reconciliation & replay tests + `compileall` |

> **Reproducibility Tiers (`R0–R4`)**: **R0** archived logs readable · **R1** unit tests, contracts & evidence checks run with zero Kaggle downloads · **R2** deterministic submission replay from saved artifacts · **R3** clean-room training runs from official raw Kaggle CSVs · **R4** cross-machine full numerical reproduction.

---

## Unified CLI & Quick Verification

```bash
# 1. Zero-download offline verification across all suites (189 tests)
python -m case_studies verify --case all

# 2. Clean-room IEEE-CIS F0-F3 + B1 + B4 benchmark (requires official raw CSVs)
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
├── ieee-cis-fraud-detection/    # Payment fraud: F0-F3/B1/B4 benchmark, strict online tracker, drift forensics & 40 tests
├── m5-forecasting-accuracy/     # Retail demand: 12-level WRMSSE scorer, reference tests, reconciliation & replay (10 tests)
├── tests/                       # Root evidence-consistency CI (README <-> archived JSON receipts)
├── COMPETITION_STANDARDS.md     # Shared repository standards for data hygiene and reproducibility
├── RESEARCH_PROTOCOL.md         # Controlled experiment, ablation, and decision-log protocol
└── .github/workflows/ci.yml     # Automated CI across all three case studies + evidence consistency
```
