# IEEE-CIS Clean-Room Online-vs-Batch (`F0–F3`), History-vs-Live (`B1`), State Ablation (`B4`) & Review-Budget Benchmark

**Clean-room execution from official raw Kaggle CSVs (`train_transaction.csv`, `train_identity.csv`) with zero dependency on legacy local caches.**
Full machine-readable receipt (incl. source CSV SHA-256s, library versions, prediction SHA-256 digests, and 1,000-replicate 1-day & 3-day moving-block CIs): [`online_decision_benchmark.json`](online_decision_benchmark.json) · Runner: [`online_decision_benchmark.py`](../online_decision_benchmark.py)

---

## 1. Exact Clean-Room Parity Across All 8 Archived Controls (`E031`, `E039`, `E040`, `E042`)

Rebuilding `F3_competition_batch` from raw CSVs reproduced **all 8 archived controls** in [`e040_residual_results.json`](e040_residual_results.json) (including `e042_original_batch` = `0.75 * avg_rank(E040) + 0.25 * avg_rank(E039)`) to **6 decimal places and exact integer `W` Top-1% fraud hits**:

| Window *(Note: `w3` is the final 28d of `long84`)* | `E031` AUC / W Top-1% | `E039` AUC / W Top-1% | `E040` AUC / W Top-1% | `E042_original_batch` AUC / W Top-1% |
| :--- | :---: | :---: | :---: | :---: |
| `long84` (84d, `243,181` val rows, `8,897` frauds) | `0.879725` / `569` | `0.885111` / `585` | `0.889960` / `550` | **`0.892696`** / **`562`** |
| `w3` (28d, `78,544` val rows, `2,774` frauds) | `0.905214` / `244` | `0.909297` / `264` | `0.910607` / `235` | **`0.913259`** / **`248`** |

---

## 2. Information-Availability Protocols (`F0–F3`) & Causal Blends

| Protocol | Information Available at Decision Time `t` | Scope & Caveats |
| :--- | :--- | :--- |
| **`F0_frozen_history`** | Static entity snapshot frozen at training cutoff (`fit` only) | Strictly causal static deployment |
| **`F1_strict_online`** | Strictly causal streaming `X_{1:t}` (`t' < t`, pending same-second buffer) | Strictly causal unlabeled streaming |
| **`F2_delayed_30d` / `F2_delayed_7d`** | `F1` + simulated complete delayed labels maturing strictly at `t_i + d <= t` | Controlled simulation (`P(label)=1`, fixed delay `d`; ignores selective labels) |
| **`F3_competition_batch`** | Full unlabeled train + eval batch (`feature_labels("batch")`) | Non-causal Kaggle competition convention |

* **Causal vs. Batch Blends (`A1/A2`)**: `e042_original_batch` is restricted strictly to `F3_competition_batch`. Online protocols evaluate strictly causal `blend75_online_prob` (`0.75*p40 + 0.25*p39`) and `blend75_online_cdf` (prior-day `< d` empirical CDF); fixed probability blending outperformed expanding CDF blending across every online setting (`long84 F1: 0.886144 vs 0.879374`; `w3 F1: 0.905241 vs 0.889611`).

---

## 3. Core Findings (1,000-Replicate Tie-Aware Bootstrap, 1-Day Cluster & 3-Day Moving Block)

### Finding A (`A6`) — Batch-Dependence Interaction `I` Is Strictly Significant on `w3`

On `w3`, switching from `F3` (Batch) to `F1` (Strict Online) flips the single-model point-estimate winner from `E040` (`0.910607`) to `E031` (`0.902922 > 0.901741`). While the standalone online gap `E040 − E031 = −0.001181` crosses zero (`1d CI [−0.007445, +0.004507]`), the **4-way batch-dependence interaction** `I = (M(E040, F3) − M(E031, F3)) − (M(E040, F1) − M(E031, F1))` is **strictly positive under both 1-day cluster and 3-day moving-block CIs**:

| `w3` Interaction Test | `I_AUC` | 1-Day Cluster 95% CI | 3-Day Moving-Block 95% CI | `I_AP` (3-Day CI) |
| :--- | :---: | :---: | :---: | :---: |
| **`E040` vs `E031` (`F3` vs `F1`)** | **`+0.006573`** | `[+0.001936, +0.012810]` | **`[+0.002492, +0.012585]`** | `+0.009828` `[+0.000354, +0.021354]` |
| **`E039` vs `E031` (`F3` vs `F1`)** | **`+0.005795`** | `[+0.000418, +0.012661]` | **`[+0.000661, +0.013234]`** | `+0.014711` `[+0.007284, +0.022278]` |

This confirms that `E040` and `E039` rely statistically significantly more on non-causal complete-batch lookahead than `E031` on `w3`.

### Finding B (`B1`) — Decomposing `F2` Into Historical Supervision (`Δ_history`) vs. Live Feedback (`Δ_live`)

Evaluating the **exact same trained `F2` LightGBM booster** with validation-period labels frozen (`F2-H`, `freeze_labels_after_time = start - GAP`) vs. live (`F2-L`) separates historical supervised entity features from true validation-period feedback:

| Window & Protocol (`E040`) | `F2-H` AUC (`W-AP`) | `F2-L` AUC (`W-AP`) | `Δ_history = H − F1` `[95% CI]` | `Δ_live = L − H` `[95% CI]` | Max `\|L − H\|` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`long84` · `F2_delayed_7d`** | `0.914535` (`0.3570`) | `0.943711` (`0.5529`) | **`+0.031753`** `[+0.028486, +0.035388]` | **`+0.029176`** `[+0.025061, +0.033790]` | `0.98` |
| **`long84` · `F2_delayed_30d`** | `0.911725` (`0.3393`) | `0.922674` (`0.3985`) | **`+0.028943`** `[+0.025787, +0.032369]` | **`+0.010949`** `[+0.008270, +0.014040]` | `0.91` |
| **`w3` · `F2_delayed_7d`** | `0.928560` (`0.4408`) | `0.942257` (`0.5232`) | **`+0.026819`** `[+0.021048, +0.033517]` | **`+0.013696`** `[+0.009231, +0.018413]` | `0.98` |
| **`w3` · `F2_delayed_30d` *(Negative Control)*** | `0.926284` (`0.4367`) | `0.926284` (`0.4367`) | **`+0.024543`** `[+0.020030, +0.029358]` | **`+0.000000`** `[0.0, 0.0]` | **`0.0`** |

* **Mathematical negative control passed**: On 28-day `w3` under 30-day label delay, `F2-H30` and `F2-L30` are **bit-for-bit identical (`max_abs_diff = 0.0`)**.
* **Temporal turn-on (`long84` `F2-7d`)**: `Δ_live` is exactly **`+0.0000`** on Days 1–7, then rises monotonically across Days 8–30 (`+0.0165`), Days 31–60 (`+0.0366`), and Days 61–84 (`+0.0442`).

### Finding C (`B4`) — Why `F1` Underperforms `F0` on `long84`: Systemic 5-Feature Drift, Not One Counter

Swapping individual entity statistics from frozen (`F0`) to online-updated (`F1`) on the same trained `E040` booster over `long84` shows that **all 5 unlabeled statistics individually degraded AUC**:

| Ablation (`long84`, `E040` trained on `F1`) | All AUC | `Δ` vs `U0` (All Frozen) | `W-AP` |
| :--- | :---: | :---: | :---: |
| `U0_all_frozen` | `0.888123` | `+0.000000` | `0.1369` |
| `U1_only_event_count` | `0.886936` | `−0.001187` | `0.1352` |
| `U2_only_previous_days` | `0.887629` | `−0.000495` | `0.1366` |
| `U3_only_amount_mean` | `0.886948` | `−0.001175` | `0.1359` |
| `U4_only_amount_std` | `0.887381` | `−0.000742` | `0.1355` |
| `U5_only_c13_distinct` | `0.887351` | `−0.000773` | `0.1359` |
| `U7_online_except_event_count` | `0.884350` | `−0.003774` | `0.1330` |
| `U6_all_online` | `0.882782` | **`−0.005341`** | `0.1317` |

Notice also that overall Top-1% hits stayed unchanged (`2,187` vs `2,187`, `ΔTP@1% = 0`), meaning the unlabeled-state drift penalized mid-range ranking rather than the top 1% head.

### Finding D (`A8`) — Fixed-Budget Daily Review & Calibrated Real-Time Thresholds (`long84`, `E040`)

Holding the **daily 1% review budget strictly identical (`2,432` reviewed transactions across 84 days)**:

| Mode (`long84`, `E040`) | Reviewed / Flagged | Fraud Hits (TP) | False Positives (FP) | Precision | Recall | Amount Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Daily 1% Batch · `F1` Strict Online** | `2,432` (84d) | `2,040` | `392` | `83.88%` | `22.93%` | `13.22%` |
| **Daily 1% Batch · `F2` Delayed 7d *(sim.)*** | `2,432` (84d) | **`2,336`** (`+296` / **`+14.5%`**) | **`96`** (**`−75.5%`**) | **`96.05%`** | **`26.26%`** | **`23.39%`** (**`+77.0%`** rel.) |
| **Real-Time 7d-Quantile · `F1` Strict Online** | `2,591` (`1.08%`, 83d) | `2,246` | `345` | `86.68%` | `25.55%` | `14.52%` |
| **Real-Time 7d-Quantile · `F2` Delayed 7d *(sim.)*** | `2,559` (`1.07%`, 83d) | **`2,464`** | **`95`** | **`96.29%`** | **`28.03%`** | **`24.48%`** |

*(Caveat: `F2` assumes complete simulated label arrival after a fixed lag `d`, and captured fraud dollar volume is not identical to net prevented financial loss after review costs and chargeback recovery.)*
