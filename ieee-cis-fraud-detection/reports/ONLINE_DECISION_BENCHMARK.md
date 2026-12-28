# IEEE-CIS Clean-Room Online-vs-Batch (`F0–F3`) & Review-Budget Benchmark

**Clean-room execution from official raw Kaggle CSVs (`train_transaction.csv`, `train_identity.csv`) with zero dependency on legacy local caches.**
Full machine-readable receipt: [`online_decision_benchmark.json`](online_decision_benchmark.json) · Runner: [`online_decision_benchmark.py`](../online_decision_benchmark.py)

---

## 1. Clean-Room Verification Against Archived Controls

Rebuilding `F3_competition_batch` from raw CSVs reproduced all six archived controls in [`e040_residual_results.json`](e040_residual_results.json) to **6 decimal places** (and exact integer `W` Top-1% fraud hits):

| Window | `E031` AUC / W-AP / W Top-1% | `E039` AUC / W-AP / W Top-1% | `E040` AUC / W-AP / W Top-1% |
| :--- | :---: | :---: | :---: |
| `long84` (84d, `243,181` rows) | `0.879725` / `0.1588` / `569` | `0.885111` / `0.1660` / `585` | `0.889960` / `0.1610` / `550` |
| `w3` (28d, `78,544` rows) | `0.905214` / `0.2474` / `244` | `0.909297` / `0.2744` / `264` | `0.910607` / `0.2275` / `235` |

---

## 2. Information-Availability Protocols (`F0–F3`)

| Protocol | Information Available at Decision Time `t` | Deployment Meaning |
| :--- | :--- | :--- |
| **`F0_frozen_history`** | Static entity snapshot frozen at training cutoff | Zero-state static batch deployment |
| **`F1_strict_online`** | Strictly causal streaming `X_{1:t}` (`t' < t`, no same-second or future lookahead) | Real-time unlabeled transaction scoring |
| **`F2_delayed_30d`** | `F1` + causal delayed fraud labels maturing strictly at `t_i + 30d <= t` | Production chargeback feedback (30-day lag) |
| **`F2_delayed_7d`** | `F1` + causal delayed fraud labels maturing strictly at `t_i + 7d <= t` | Fast investigator/dispute feedback (7-day lag) |
| **`F3_competition_batch`** | Full unlabeled train + eval batch (`feature_labels("batch")`) | Kaggle offline benchmark (non-causal) |

---

## 3. Main Empirical Findings

### Finding A — Removing Competition Lookahead (`F3 → F1`) Reverses the `w3` Winner

On `w3` (`78,544` transactions), `E039` and `E040` beat `E031` under `F3` (Batch), but **lose to `E031` under `F1` (Strict Online)** on overall AUC, overall AP, `W`-group AP, Amount Recall, and `W` Top-1% hits:

| Window & Protocol | `E031` (AUC / W-AP / W Top-1%) | `E039` (AUC / W-AP / W Top-1%) | `E040` (AUC / W-AP / W Top-1%) | `E042` Rank Blend (AUC / W-AP / W Top-1%) |
| :--- | :---: | :---: | :---: | :---: |
| **`long84` · `F0` Frozen** | `0.873845` / `0.1382` / `512` | `0.878578` / `0.1310` / `460` | `0.888123` / `0.1369` / `489` | `0.888893` / `0.1381` / `490` |
| **`long84` · `F1` Strict Online** | `0.870761` / `0.1308` / `495` | `0.874498` / `0.1249` / `444` | `0.882782` / `0.1317` / `493` | `0.884048` / `0.1325` / `475` |
| **`long84` · `F3` Batch** | `0.879725` / `0.1588` / `569` | `0.885111` / `0.1660` / `585` | `0.889960` / `0.1610` / `550` | `0.892636` / `0.1694` / `564` |
| **`long84` · `F2` Delayed 30d** | `0.911583` / `0.3685` / `1126` | `0.916678` / `0.3742` / `1114` | `0.922674` / `0.3985` / `1173` | `0.922890` / `0.3966` / `1160` |
| **`long84` · `F2` Delayed 7d** | `0.938193` / `0.5362` / `1580` | `0.941583` / `0.5408` / `1572` | `0.943711` / `0.5529` / `1584` | `0.944794` / `0.5525` / `1586` |
| **`w3` · `F0` Frozen** | **`0.903260`** / **`0.2229`** / **`232`** | `0.902001` / `0.2110` / `224` | `0.902533` / `0.2040` / `210` | `0.906422` / `0.2164` / `219` |
| **`w3` · `F1` Strict Online** | **`0.902922`** / **`0.2118`** / **`229`** | `0.901209` / `0.2061` / `222` | `0.901741` / `0.1981` / `200` | `0.905703` / `0.2104` / `204` |
| **`w3` · `F3` Batch** | `0.905214` / `0.2474` / `244` | `0.909297` / `0.2744` / `264` | `0.910607` / `0.2275` / `235` | `0.913795` / `0.2677` / `252` |
| **`w3` · `F2` Delayed 30d** | `0.921025` / `0.4215` / `362` | `0.922923` / `0.4259` / `364` | `0.926284` / `0.4367` / `378` | `0.926914` / `0.4365` / `377` |
| **`w3` · `F2` Delayed 7d** | `0.936776` / `0.5089` / `442` | `0.938974` / `0.5153` / `448` | `0.942257` / `0.5232` / `451` | `0.942370` / `0.5245` / `454` |

### Finding B — Paired Day-Block Bootstrap 95% CIs (500 Replicates, `E040`)

| Paired Comparison (`E040`, All Transactions) | `long84` ΔAUC `[95% CI]` | `long84` ΔAP `[95% CI]` | `w3` ΔAUC `[95% CI]` | `w3` ΔAP `[95% CI]` |
| :--- | :---: | :---: | :---: | :---: |
| **Batch Lookahead (`F3 − F1`)** | **`+0.007177`** `[+0.004967, +0.009553]` | **`+0.015085`** `[+0.011268, +0.018409]` | **`+0.008866`** `[+0.005254, +0.013653]` | **`+0.019433`** `[+0.012613, +0.027499]` |
| **Unlabeled Online Drift (`F1 − F0`)** | **`−0.005341`** `[−0.006537, −0.004191]` | **`−0.002794`** `[−0.003882, −0.001680]` | `−0.000792` `[−0.001726, +0.000054]` | `−0.001483` `[−0.003117, +0.000167]` |
| **30-Day Delayed Feedback (`F2_30d − F1`)** | **`+0.039892`** `[+0.036154, +0.044562]` | **`+0.098285`** `[+0.087901, +0.109836]` | **`+0.024543`** `[+0.020042, +0.029584]` | **`+0.087739`** `[+0.073450, +0.102101]` |
| **7-Day Delayed Feedback (`F2_7d − F1`)** | **`+0.060929`** `[+0.055651, +0.067302]` | **`+0.170774`** `[+0.153911, +0.188382]` | **`+0.040516`** `[+0.033603, +0.047166]` | **`+0.138751`** `[+0.122146, +0.155636]` |

### Finding C — Naive Unlabeled Streaming (`F1`) Underperforms Frozen History (`F0`) Over 84 Days

On `long84`, updating unbounded cumulative unlabeled entity counts online (`F1`) degraded AUC across all three models (`E031 −0.003084`, `E039 −0.004080`, `E040 −0.005341`, all 95% CIs strictly below zero). Unbounded cumulative counters drift outside training-cutoff support over multi-month horizons unless bounded/windowed or paired with delayed fraud labels (`F2`).

### Finding D — Operational Review Constraints (Window Top-1% vs. Daily Batch vs. Real-Time Causal Threshold)

Evaluating `E040` at a 1% target review budget on **All Transactions**:

| Window & Protocol | Window Top-1% TP / Amount Recall | Daily 1% Batch TP / Precision | Real-Time 7d-Quantile Precision / Flag Rate |
| :--- | :---: | :---: | :---: |
| `long84` · `F1_strict_online` | `2,187` / `14.2%` | `2,040` (`−6.7%`) / `83.9%` | `86.7%` @ `1.08%` |
| `long84` · `F2_delayed_7d` | **`2,360`** / **`23.5%`** | **`2,336`** / **`96.1%`** | **`96.3%`** @ `1.07%` |
| `w3` · `F1_strict_online` | `683` / `15.9%` | `650` (`−4.8%`) / `82.8%` | `83.5%` @ `1.03%` |
| `w3` · `F2_delayed_7d` | **`746`** / **`23.3%`** | **`727`** / **`92.6%`** | **`93.9%`** @ `1.06%` |

*(Full 7-point `0.1%–10.0%` curves for every window, protocol, and recipe on both All and `ProductCD=W` are archived in [`online_decision_benchmark.json`](online_decision_benchmark.json).)*
