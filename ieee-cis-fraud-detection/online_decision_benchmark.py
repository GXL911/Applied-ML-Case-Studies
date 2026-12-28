"""Clean-room IEEE-CIS F0-F3 online-vs-batch, B1/B4 mechanism & review-budget benchmark.

Trains the mature E031, E039, E040 recipes directly from official raw Kaggle CSVs
with ZERO dependence on legacy local caches, and evaluates:
  - F0_frozen_history   : entity statistics frozen at training cutoff
  - F1_strict_online    : strictly causal streaming statistics (t' < t)
  - F2_delayed_7d       : F1 + strictly causal delayed fraud labels (d = 7 days)
  - F2_delayed_30d      : F1 + strictly causal delayed fraud labels (d = 30 days)
  - F3_competition_batch: full unlabeled train+eval batch statistics (Kaggle mode)

Includes:
  - A1/A2: Exact archived E042_original_batch (0.75/0.25 average-tie rank blend,
           F3 only) plus strictly causal online blends (blend75_online_prob and
           causal past-day ECDF blend75_online_cdf) with zero future score leakage.
  - A4   : Tie-aware pre-sorted weighted bootstrap matching sklearn sample_weight
           AUC/AP to <1e-12, reporting both 1-day cluster and 3-day moving-block CIs.
  - A6   : Paired CIs for E031 vs E039/E040 plus 4-way batch-dependence interaction I.
  - A7/A8: Source file SHA-256s, prediction digests, versions, and day-aligned
           daily-batch vs. real-time causal threshold metrics.
  - B1   : Frozen-Val-Label (F2-H) vs. Live-Feedback (F2-L) decomposition under
           identical trained weights + mathematical negative control (w3: F2-H30 == F2-L30).
  - B4   : Single-feature streaming update ablation (U0..U8) explaining F1 < F0.
"""
from __future__ import annotations

import argparse
from datetime import UTC, datetime
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

from baseline import CATEGORIES, ID, MODEL, TARGET, TIME, aligned_transactions, digest, encode, read_core
from card1_frequency_experiment import FREQUENCY, HISTORICAL, RAW, frequency_features
from online_causal_features import (
    DELAYED_LABEL_FEATURES,
    ONLINE_FEATURES,
    StrictOnlineEntityTracker,
)
from parallel_experiments import UID_KEYS
from proxy_behavior_experiment import FEATURES, entity_statistics, feature_labels
from rolling_validation import DAY, GAP

WINDOWS = {
    "long84": {
        "name": "long84",
        "start": 8_553_532,
        "end": 15_811_132,
        "train_rows": 250_367,
        "train_positives": 8_151,
        "horizon_days": 84,
    },
    "w3": {
        "name": "w3",
        "start": 13_391_932,
        "end": 15_811_132,
        "train_rows": 427_647,
        "train_positives": 15_002,
        "horizon_days": 28,
    },
}

RECIPES = {
    "e031": {"drop": (), "cat_smooth": None},
    "e039": {"drop": (), "cat_smooth": 40},
    "e040": {"drop": ("card2",), "cat_smooth": 40},
}

PROTOCOLS = (
    "F0_frozen_history",
    "F1_strict_online",
    "F2_delayed_7d",
    "F2_delayed_30d",
    "F3_competition_batch",
)

REVIEW_QUANTILES = (0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.10)


def _array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float64).tobytes()).hexdigest()


def _frozen_history_features(stream: pl.DataFrame, active: np.ndarray) -> np.ndarray:
    """F0: Training rows use strictly past-only stats; eval rows query static train-cutoff snapshot."""
    fit_stream = stream.filter(pl.Series(~active))
    val_stream = stream.filter(pl.Series(active))

    fit_tracker = StrictOnlineEntityTracker(UID_KEYS)
    fit_out = fit_tracker.process_batch(fit_stream)
    fit_tracker.flush()

    val_rows = val_stream.select(ID, TIME, *UID_KEYS).to_dicts()
    val_mat = np.full((len(val_rows), len(ONLINE_FEATURES)), np.nan, dtype=np.float32)
    for i, row in enumerate(val_rows):
        t_val = row[TIME]
        key_tuple = tuple(row[k] for k in UID_KEYS)
        if t_val is None or any(v is None for v in key_tuple):
            continue
        val_mat[i] = np.asarray(fit_tracker._query_entity(key_tuple, float(t_val)), dtype=np.float32)

    out = np.full((stream.height, len(ONLINE_FEATURES)), np.nan, dtype=np.float32)
    out[~active] = fit_out.select(ONLINE_FEATURES).to_numpy()
    out[active] = val_mat
    return out


def avg_rank_normalize(scores: np.ndarray) -> np.ndarray:
    """Batch-level average-tie rank normalization matching archived E042 (0.75/0.25)."""
    return rankdata(scores, method="average") / float(len(scores))


def causal_online_cdf_blend(
    scores_primary: np.ndarray,
    scores_secondary: np.ndarray,
    days: np.ndarray,
    *,
    w_primary: float = 0.75,
) -> np.ndarray:
    """Strictly causal online rank blend using ONLY prior-day (< d) score distributions.

    On the initial day (d == min_day), falls back to the fixed probability blend
    ``w_primary * p_primary + (1 - w_primary) * p_secondary`` so zero future
    validation scores are ever accessed.
    """
    out = np.empty(len(scores_primary), dtype=np.float64)
    unique_days = np.sort(np.unique(days))
    for idx_d, d in enumerate(unique_days):
        cur = days == d
        if idx_d == 0:
            out[cur] = w_primary * scores_primary[cur] + (1.0 - w_primary) * scores_secondary[cur]
            continue
        hist = days < d
        ref_a = np.sort(scores_primary[hist])
        ref_b = np.sort(scores_secondary[hist])
        # Mid-rank empirical CDF strictly against past scores.
        cdf_a = 0.5 * (
            np.searchsorted(ref_a, scores_primary[cur], side="left")
            + np.searchsorted(ref_a, scores_primary[cur], side="right")
        ) / float(len(ref_a))
        cdf_b = 0.5 * (
            np.searchsorted(ref_b, scores_secondary[cur], side="left")
            + np.searchsorted(ref_b, scores_secondary[cur], side="right")
        ) / float(len(ref_b))
        out[cur] = w_primary * cdf_a + (1.0 - w_primary) * cdf_b
    return out


def compute_review_budget_curve(
    y: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    quantiles: tuple[float, ...] = REVIEW_QUANTILES,
) -> list[dict[str, Any]]:
    """Window-level Top-q review budget curve (Precision, Recall, Lift, AmountRecall, FP)."""
    n = len(y)
    total_pos = int(y.sum())
    base_rate = total_pos / n if n else 0.0
    total_fraud_amt = float(amounts[y == 1].sum())
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y[order]
    amt_sorted = amounts[order]
    cum_tp = np.cumsum(y_sorted == 1)
    cum_amt = np.cumsum(np.where(y_sorted == 1, amt_sorted, 0.0))

    curve: list[dict[str, Any]] = []
    for q in quantiles:
        k = max(1, int(round(n * q)))
        tp = int(cum_tp[k - 1])
        fp = k - tp
        prec = tp / k
        rec = tp / total_pos if total_pos else 0.0
        lift = prec / base_rate if base_rate > 0 else 0.0
        fraud_amt = float(cum_amt[k - 1])
        amt_rec = fraud_amt / total_fraud_amt if total_fraud_amt > 0 else 0.0
        curve.append({
            "q": q,
            "k": k,
            "true_positives": tp,
            "false_positives": fp,
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "lift": round(lift, 4),
            "fraud_amount_caught": round(fraud_amt, 2),
            "amount_recall": round(amt_rec, 6),
        })
    return curve


def compute_operational_review(
    y: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    days: np.ndarray,
    *,
    q: float = 0.01,
    lookback_days: int = 7,
) -> dict[str, Any]:
    """Compare Daily Fixed-Budget Review (all days + matched post-warmup days) vs. Real-Time Causal Threshold."""
    unique_days = np.sort(np.unique(days))
    total_pos = int(y.sum())
    total_fraud_amt = float(amounts[y == 1].sum())

    def _run_daily_batch(day_list: np.ndarray) -> dict[str, Any]:
        daily_tp = 0
        daily_k = 0
        daily_amt = 0.0
        daily_precs: list[float] = []
        sub_mask = np.isin(days, day_list)
        sub_pos = int(y[sub_mask].sum())
        sub_amt = float(amounts[sub_mask & (y == 1)].sum())
        for d in day_list:
            idx = np.flatnonzero(days == d)
            k_d = max(1, int(round(len(idx) * q)))
            top_local = idx[np.argsort(-scores[idx], kind="mergesort")[:k_d]]
            tp_d = int(y[top_local].sum())
            daily_tp += tp_d
            daily_k += k_d
            daily_amt += float(amounts[top_local][y[top_local] == 1].sum())
            daily_precs.append(tp_d / k_d)
        return {
            "days": int(len(day_list)),
            "evaluated_rows": int(sub_mask.sum()),
            "total_reviewed": daily_k,
            "true_positives": daily_tp,
            "false_positives": daily_k - daily_tp,
            "precision": round(daily_tp / daily_k, 6) if daily_k else 0.0,
            "daily_precision_mean": round(float(np.mean(daily_precs)), 6) if daily_precs else 0.0,
            "daily_precision_std": round(float(np.std(daily_precs)), 6) if daily_precs else 0.0,
            "recall": round(daily_tp / sub_pos, 6) if sub_pos else 0.0,
            "amount_recall": round(daily_amt / sub_amt, 6) if sub_amt else 0.0,
        }

    # Strict real-time causal threshold: day d uses ONLY scores from [d-lookback_days, d-1].
    post_warmup_days = unique_days[1:]
    rt_tp = 0
    rt_flagged = 0
    rt_total = 0
    rt_pos_total = 0
    rt_amt_caught = 0.0
    rt_amt_total = 0.0
    for d in post_warmup_days:
        hist_mask = (days >= d - lookback_days) & (days < d)
        thresh = float(np.quantile(scores[hist_mask], 1.0 - q))
        cur_mask = days == d
        flagged = cur_mask & (scores >= thresh)
        rt_total += int(cur_mask.sum())
        rt_pos_total += int(y[cur_mask].sum())
        rt_amt_total += float(amounts[cur_mask & (y == 1)].sum())
        rt_flagged += int(flagged.sum())
        rt_tp += int(y[flagged].sum())
        rt_amt_caught += float(amounts[flagged & (y == 1)].sum())

    return {
        "target_q": q,
        "daily_batch": _run_daily_batch(unique_days),
        "daily_batch_matched_days": _run_daily_batch(post_warmup_days),
        "realtime_causal_threshold": {
            "lookback_days": lookback_days,
            "evaluated_days": int(len(post_warmup_days)),
            "evaluated_rows": rt_total,
            "realized_flag_rate": round(rt_flagged / rt_total, 6) if rt_total else 0.0,
            "total_flagged": rt_flagged,
            "true_positives": rt_tp,
            "false_positives": rt_flagged - rt_tp,
            "precision": round(rt_tp / rt_flagged, 6) if rt_flagged else 0.0,
            "recall": round(rt_tp / rt_pos_total, 6) if rt_pos_total else 0.0,
            "amount_recall": round(rt_amt_caught / rt_amt_total, 6) if rt_amt_total else 0.0,
        },
    }


def _prepare_sorted_ties(scores: np.ndarray, y: np.ndarray, day_inv: np.ndarray) -> tuple[np.ndarray, ...]:
    """Pre-sort scores descending and locate unique-score group starts for exact tie-aware AUC/AP."""
    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = y.astype(np.float64)[order]
    d_sorted = day_inv[order]
    change = np.flatnonzero(np.diff(s_sorted) != 0) + 1
    group_starts = np.concatenate(([0], change))
    return order, y_sorted, d_sorted, group_starts


def weighted_metrics_from_sorted_ties(
    y_sorted: np.ndarray,
    w_sorted: np.ndarray,
    group_starts: np.ndarray,
    total_w: float,
    total_pos_w: float,
    total_neg_w: float,
) -> tuple[float, float, float]:
    """Exact tie-aware weighted ROC-AUC, Average Precision, and Top-1% TP.

    Matches ``sklearn.metrics.roc_auc_score(y, scores, sample_weight=w)`` and
    ``average_precision_score(y, scores, sample_weight=w)`` to <1e-12 even with
    arbitrary tied predictions.
    """
    pos_w = w_sorted * y_sorted
    neg_w = w_sorted - pos_w
    g_pos = np.add.reduceat(pos_w, group_starts)
    g_neg = np.add.reduceat(neg_w, group_starts)
    cum_pos = np.cumsum(g_pos)
    cum_neg = np.cumsum(g_neg)
    cum_all = cum_pos + cum_neg

    auc = float(np.sum(g_neg * (cum_pos - 0.5 * g_pos)) / (total_pos_w * total_neg_w))
    valid = (cum_all > 0) & (g_pos > 0)
    ap = float(np.sum(g_pos[valid] * (cum_pos[valid] / cum_all[valid])) / total_pos_w)

    # Tie-aware Top-1% TP mass (fractional interpolation across the cutoff tie group).
    k_budget = max(1.0, round(total_w * 0.01))
    cut = int(np.searchsorted(cum_all, k_budget, side="left"))
    if cut >= len(g_pos):
        tp_top1 = float(total_pos_w)
    else:
        prev_all = float(cum_all[cut - 1]) if cut > 0 else 0.0
        prev_pos = float(cum_pos[cut - 1]) if cut > 0 else 0.0
        group_total = float(g_pos[cut] + g_neg[cut])
        rem = max(0.0, k_budget - prev_all)
        frac = rem / group_total if group_total > 0 else 0.0
        tp_top1 = prev_pos + float(g_pos[cut]) * min(1.0, frac)
    return auc, ap, tp_top1


def _draw_block_day_weights(rng: np.random.Generator, n_days: int, block_days: int) -> np.ndarray:
    """Draw 1-day cluster (block_days=1) or moving-block (block_days>1) integer day weights."""
    if block_days <= 1:
        return rng.multinomial(n_days, np.full(n_days, 1.0 / n_days)).astype(np.float64)
    n_starts = max(1, n_days - block_days + 1)
    n_blocks = math.ceil(n_days / block_days)
    starts = rng.integers(0, n_starts, size=n_blocks)
    dw = np.zeros(n_days, dtype=np.float64)
    taken = 0
    for s in starts:
        step = min(block_days, n_days - taken)
        dw[s:s + step] += 1.0
        taken += step
        if taken >= n_days:
            break
    return dw


def paired_day_bootstrap_diff(
    y: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    days: np.ndarray,
    *,
    replicates: int = 1000,
    seed: int = 2026,
    block_days: int = 1,
) -> dict[str, Any]:
    """Tie-aware pre-sorted paired day-block bootstrap 95% CI for (scores_a - scores_b)."""
    unique_days, day_inv = np.unique(days, return_inverse=True)
    n_days = len(unique_days)
    rng = np.random.default_rng(seed)

    point_auc = float(roc_auc_score(y, scores_a) - roc_auc_score(y, scores_b))
    point_ap = float(average_precision_score(y, scores_a) - average_precision_score(y, scores_b))
    k = max(1, int(round(len(y) * 0.01)))
    order_a, ya_s, da_s, ga_s = _prepare_sorted_ties(scores_a, y, day_inv)
    order_b, yb_s, db_s, gb_s = _prepare_sorted_ties(scores_b, y, day_inv)
    point_tp = int(y[order_a[:k]].sum() - y[order_b[:k]].sum())

    boot_auc, boot_ap, boot_tp = [], [], []
    for _ in range(replicates):
        dw = _draw_block_day_weights(rng, n_days, block_days)
        wa = dw[da_s]
        total_w = float(wa.sum())
        total_pos_w = float((wa * ya_s).sum())
        total_neg_w = total_w - total_pos_w
        if total_pos_w <= 0.0 or total_neg_w <= 0.0:
            continue
        wb = dw[db_s]
        auc_a, ap_a, tp_a = weighted_metrics_from_sorted_ties(ya_s, wa, ga_s, total_w, total_pos_w, total_neg_w)
        auc_b, ap_b, tp_b = weighted_metrics_from_sorted_ties(yb_s, wb, gb_s, total_w, total_pos_w, total_neg_w)
        boot_auc.append(auc_a - auc_b)
        boot_ap.append(ap_a - ap_b)
        boot_tp.append(tp_a - tp_b)

    return {
        "block_days": block_days,
        "replicates": replicates,
        "delta_auc": round(point_auc, 6),
        "delta_auc_ci95": [round(float(np.quantile(boot_auc, 0.025)), 6), round(float(np.quantile(boot_auc, 0.975)), 6)],
        "delta_ap": round(point_ap, 6),
        "delta_ap_ci95": [round(float(np.quantile(boot_ap, 0.025)), 6), round(float(np.quantile(boot_ap, 0.975)), 6)],
        "delta_top1pct_tp": int(point_tp),
        "delta_top1pct_tp_ci95": [round(float(np.quantile(boot_tp, 0.025)), 2), round(float(np.quantile(boot_tp, 0.975)), 2)],
    }


def paired_four_way_interaction(
    y: np.ndarray,
    a_f3: np.ndarray,
    b_f3: np.ndarray,
    a_f1: np.ndarray,
    b_f1: np.ndarray,
    days: np.ndarray,
    *,
    replicates: int = 1000,
    seed: int = 2026,
    block_days: int = 1,
) -> dict[str, Any]:
    """Joint paired bootstrap for interaction I = (M(a,F3)-M(b,F3)) - (M(a,F1)-M(b,F1))."""
    unique_days, day_inv = np.unique(days, return_inverse=True)
    n_days = len(unique_days)
    rng = np.random.default_rng(seed)

    point_i_auc = float(
        (roc_auc_score(y, a_f3) - roc_auc_score(y, b_f3))
        - (roc_auc_score(y, a_f1) - roc_auc_score(y, b_f1))
    )
    point_i_ap = float(
        (average_precision_score(y, a_f3) - average_precision_score(y, b_f3))
        - (average_precision_score(y, a_f1) - average_precision_score(y, b_f1))
    )

    prepped = [_prepare_sorted_ties(s, y, day_inv) for s in (a_f3, b_f3, a_f1, b_f1)]
    boot_auc, boot_ap = [], []
    for _ in range(replicates):
        dw = _draw_block_day_weights(rng, n_days, block_days)
        _, y0, d0, _ = prepped[0]
        w0 = dw[d0]
        total_w = float(w0.sum())
        total_pos_w = float((w0 * y0).sum())
        total_neg_w = total_w - total_pos_w
        if total_pos_w <= 0.0 or total_neg_w <= 0.0:
            continue
        vals = [
            weighted_metrics_from_sorted_ties(ys, dw[ds], gs, total_w, total_pos_w, total_neg_w)
            for _, ys, ds, gs in prepped
        ]
        boot_auc.append((vals[0][0] - vals[1][0]) - (vals[2][0] - vals[3][0]))
        boot_ap.append((vals[0][1] - vals[1][1]) - (vals[2][1] - vals[3][1]))

    return {
        "block_days": block_days,
        "replicates": replicates,
        "interaction_auc": round(point_i_auc, 6),
        "interaction_auc_ci95": [round(float(np.quantile(boot_auc, 0.025)), 6), round(float(np.quantile(boot_auc, 0.975)), 6)],
        "interaction_ap": round(point_i_ap, 6),
        "interaction_ap_ci95": [round(float(np.quantile(boot_ap, 0.025)), 6), round(float(np.quantile(boot_ap, 0.975)), 6)],
    }


def _fit_lgb_booster(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    columns: list[str],
    cat_smooth: int | None,
    n_jobs: int = 8,
) -> lgb.Booster:
    cats = [i for i, col in enumerate(columns) if col in CATEGORIES]
    params = {**MODEL, "n_jobs": n_jobs}
    if cat_smooth is not None:
        params["cat_smooth"] = cat_smooth
    model = lgb.LGBMClassifier(**params)
    model.fit(X_fit, y_fit, feature_name=columns, categorical_feature=cats)
    return model.booster_


def _predict_booster(booster: lgb.Booster, X_val: np.ndarray, n_jobs: int = 8) -> np.ndarray:
    return np.asarray(booster.predict(X_val, num_threads=n_jobs), dtype=np.float64)


def _eval_model_bundle(
    y_val: np.ndarray,
    preds: np.ndarray,
    amounts_val: np.ndarray,
    days_val: np.ndarray,
    w_mask: np.ndarray,
    *,
    scope: str,
) -> dict[str, Any]:
    return {
        "scope": scope,
        "predictions_sha256": _array_sha256(preds),
        "all": {
            "roc_auc": round(float(roc_auc_score(y_val, preds)), 6),
            "average_precision": round(float(average_precision_score(y_val, preds)), 6),
            "review_budget_curve": compute_review_budget_curve(y_val, preds, amounts_val),
            "operational_review_1pct": compute_operational_review(y_val, preds, amounts_val, days_val, q=0.01),
        },
        "product_w": {
            "roc_auc": round(float(roc_auc_score(y_val[w_mask], preds[w_mask])), 6),
            "average_precision": round(float(average_precision_score(y_val[w_mask], preds[w_mask])), 6),
            "review_budget_curve": compute_review_budget_curve(
                y_val[w_mask], preds[w_mask], amounts_val[w_mask]
            ),
            "operational_review_1pct": compute_operational_review(
                y_val[w_mask], preds[w_mask], amounts_val[w_mask], days_val[w_mask], q=0.01
            ),
        },
    }


def run_benchmark(
    data_root: Path,
    *,
    windows: tuple[str, ...] = ("long84", "w3"),
    protocols: tuple[str, ...] = PROTOCOLS,
    n_jobs: int = 8,
    bootstrap_replicates: int = 1000,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    core = read_core(data_root, labelled=True)
    times = core[TIME].to_numpy()
    y_all = core[TARGET].to_numpy()
    full_base = aligned_transactions(data_root, core)

    report: dict[str, Any] = {
        "status": "ONLINE_DECISION_BENCHMARK_V2_COMPLETE",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "data_root_files": {
            name: {
                "bytes": (data_root / name).stat().st_size,
                "sha256": digest(data_root / name),
            }
            for name in ("train_transaction.csv", "train_identity.csv")
        },
        "versions": {
            "python": platform.python_version(),
            "lightgbm": version("lightgbm"),
            "numpy": version("numpy"),
            "polars": version("polars"),
            "scikit-learn": version("scikit-learn"),
            "scipy": version("scipy"),
        },
        "bootstrap_config": {
            "replicates": bootstrap_replicates,
            "seed": 2026,
            "primary_block_days": 1,
            "sensitivity_block_days": 3,
            "tie_handling": "exact_unique_score_group_reduceat",
        },
        "model_base_params": {**MODEL, "n_jobs": n_jobs},
        "protocols": list(protocols),
        "windows": {},
    }

    for win_name in windows:
        spec = WINDOWS[win_name]
        start, end = spec["start"], spec["end"]
        fit_cutoff = start - GAP
        fit_mask = times <= fit_cutoff
        val_mask = (times >= start) & (times < end)
        if (int(fit_mask.sum()), int(y_all[fit_mask].sum())) != (spec["train_rows"], spec["train_positives"]):
            raise ValueError(f"Split verification failed for {win_name}")

        used = fit_mask | val_mask
        active = val_mask[used]
        y_fit = y_all[fit_mask]
        y_val = y_all[val_mask]
        days_val = ((times[val_mask] - start) // DAY).astype(np.int64)

        base_sub = full_base.filter(pl.Series(used))
        w_mask = base_sub["ProductCD"].filter(pl.Series(active)).fill_null("").to_numpy() == "W"
        amounts_val = base_sub["TransactionAmt"].filter(pl.Series(active)).fill_null(0.0).to_numpy().astype(np.float64)

        stream = (
            core.select(ID, TIME, TARGET, RAW, "addr1")
            .filter(pl.Series(used))
            .hstack(base_sub.select("D1", "TransactionAmt", "C13"))
            .with_columns(
                (pl.col(TIME) / DAY - pl.col("D1").cast(pl.Float64)).floor().cast(pl.Int32).alias(UID_KEYS[-1])
            )
        )
        freq = frequency_features(stream, active)[HISTORICAL].to_numpy()
        X_base, Q_base, _, _ = encode(base_sub, active)
        base_cols = list(base_sub.columns)
        del base_sub

        print(f"[{win_name}] Building F0-F3 + B1 history-only feature blocks ({stream.height:,} rows)...", flush=True)
        coarse_both = entity_statistics(stream, UID_KEYS)
        proto_blocks: dict[str, tuple[np.ndarray, list[str]]] = {}
        f2_history_only_blocks: dict[str, np.ndarray] = {}

        if "F0_frozen_history" in protocols:
            proto_blocks["F0_frozen_history"] = (_frozen_history_features(stream, active), list(FEATURES))
        if "F1_strict_online" in protocols:
            proto_blocks["F1_strict_online"] = (coarse_both.select(feature_labels("past")).to_numpy(), list(FEATURES))
        if "F2_delayed_7d" in protocols:
            cols_f2 = list(ONLINE_FEATURES) + list(DELAYED_LABEL_FEATURES)
            f2_l7 = StrictOnlineEntityTracker(UID_KEYS, label_delay_days=7.0).process_batch(stream)
            f2_h7 = StrictOnlineEntityTracker(
                UID_KEYS, label_delay_days=7.0, freeze_labels_after_time=float(fit_cutoff)
            ).process_batch(stream)
            proto_blocks["F2_delayed_7d"] = (f2_l7.select(cols_f2).to_numpy(), list(FEATURES) + list(DELAYED_LABEL_FEATURES))
            f2_history_only_blocks["F2_delayed_7d"] = f2_h7.select(cols_f2).to_numpy()
        if "F2_delayed_30d" in protocols:
            cols_f2 = list(ONLINE_FEATURES) + list(DELAYED_LABEL_FEATURES)
            f2_l30 = StrictOnlineEntityTracker(UID_KEYS, label_delay_days=30.0).process_batch(stream)
            f2_h30 = StrictOnlineEntityTracker(
                UID_KEYS, label_delay_days=30.0, freeze_labels_after_time=float(fit_cutoff)
            ).process_batch(stream)
            proto_blocks["F2_delayed_30d"] = (f2_l30.select(cols_f2).to_numpy(), list(FEATURES) + list(DELAYED_LABEL_FEATURES))
            f2_history_only_blocks["F2_delayed_30d"] = f2_h30.select(cols_f2).to_numpy()
        if "F3_competition_batch" in protocols:
            proto_blocks["F3_competition_batch"] = (coarse_both.select(feature_labels("batch")).to_numpy(), list(FEATURES))

        win_out: dict[str, Any] = {
            "case": {
                **spec,
                "val_rows": int(val_mask.sum()),
                "val_positives": int(y_val.sum()),
                "val_w_rows": int(w_mask.sum()),
                "val_w_positives": int(y_val[w_mask].sum()),
            },
            "results": {},
            "b1_history_vs_live_feedback": {},
            "b4_streaming_state_ablation": {},
            "paired_comparisons": {},
            "paired_comparisons_3day_block": {},
            "four_way_interactions": {},
        }
        all_preds: dict[tuple[str, str], np.ndarray] = {}
        trained_boosters: dict[tuple[str, str], tuple[lgb.Booster, list[str], list[int], list[str]]] = {}

        for proto in protocols:
            block, block_names = proto_blocks[proto]
            inherited = [*base_cols, *block_names]
            keep_no_card1 = [i for i, col in enumerate(inherited) if col != RAW]
            full_names = [inherited[i] for i in keep_no_card1] + [FREQUENCY]
            X_proto = np.column_stack((np.column_stack((X_base, block[~active]))[:, keep_no_card1], freq[~active]))
            Q_proto = np.column_stack((np.column_stack((Q_base, block[active]))[:, keep_no_card1], freq[active]))

            win_out["results"][proto] = {}
            for recipe_name, cfg in RECIPES.items():
                cols = [c for c in full_names if c not in cfg["drop"]]
                col_idx = [full_names.index(c) for c in cols]
                t_fit = time.perf_counter()
                booster = _fit_lgb_booster(X_proto[:, col_idx], y_fit, cols, cfg["cat_smooth"], n_jobs=n_jobs)
                preds = _predict_booster(booster, Q_proto[:, col_idx], n_jobs=n_jobs)
                elapsed = time.perf_counter() - t_fit
                all_preds[(proto, recipe_name)] = preds
                trained_boosters[(proto, recipe_name)] = (booster, full_names, col_idx, cols)
                print(
                    f"  [{win_name} | {proto} | {recipe_name}] "
                    f"AUC={roc_auc_score(y_val, preds):.6f} "
                    f"W-AP={average_precision_score(y_val[w_mask], preds[w_mask]):.6f} ({elapsed:.1f}s)",
                    flush=True,
                )

            # Single-model bundles (strictly causal for F0/F1/F2, batch for F3).
            model_scope = "competition_batch" if proto == "F3_competition_batch" else "strictly_causal"
            for recipe_name in ("e031", "e039", "e040"):
                win_out["results"][proto][recipe_name] = _eval_model_bundle(
                    y_val, all_preds[(proto, recipe_name)], amounts_val, days_val, w_mask, scope=model_scope
                )

            # Strictly causal online blends (zero future score access!).
            p39, p40 = all_preds[(proto, "e039")], all_preds[(proto, "e040")]
            blend_prob = 0.75 * p40 + 0.25 * p39
            blend_cdf = causal_online_cdf_blend(p40, p39, days_val, w_primary=0.75)
            all_preds[(proto, "blend75_online_prob")] = blend_prob
            all_preds[(proto, "blend75_online_cdf")] = blend_cdf
            win_out["results"][proto]["blend75_online_prob"] = _eval_model_bundle(
                y_val, blend_prob, amounts_val, days_val, w_mask, scope=model_scope
            )
            win_out["results"][proto]["blend75_online_cdf"] = _eval_model_bundle(
                y_val, blend_cdf, amounts_val, days_val, w_mask, scope=model_scope
            )

            # Exact original archived E042 (75/25 average-tie rank blend) ONLY on F3_competition_batch!
            if proto == "F3_competition_batch":
                e042_orig = 0.75 * avg_rank_normalize(p40) + 0.25 * avg_rank_normalize(p39)
                all_preds[(proto, "e042_original_batch")] = e042_orig
                win_out["results"][proto]["e042_original_batch"] = _eval_model_bundle(
                    y_val, e042_orig, amounts_val, days_val, w_mask, scope="competition_batch"
                )

        # --- B1: History-Only Supervised Labels (F2-H) vs. Live Validation Feedback (F2-L) ---
        for f2_proto in ("F2_delayed_7d", "F2_delayed_30d"):
            if f2_proto not in f2_history_only_blocks:
                continue
            h_block = f2_history_only_blocks[f2_proto]
            _, block_names = proto_blocks[f2_proto]
            inherited = [*base_cols, *block_names]
            keep_no_card1 = [i for i, col in enumerate(inherited) if col != RAW]
            Q_h_proto = np.column_stack((np.column_stack((Q_base, h_block[active]))[:, keep_no_card1], freq[active]))

            b1_entry: dict[str, Any] = {}
            for recipe_name in ("e031", "e039", "e040"):
                booster, _, col_idx, _ = trained_boosters[(f2_proto, recipe_name)]
                preds_h = _predict_booster(booster, Q_h_proto[:, col_idx], n_jobs=n_jobs)
                preds_l = all_preds[(f2_proto, recipe_name)]
                preds_f1 = all_preds[("F1_strict_online", recipe_name)]
                max_abs_diff = float(np.max(np.abs(preds_l - preds_h)))

                # Mathematical negative control: on w3 (28d < 30d delay), F2-H30 MUST equal F2-L30 bit-for-bit!
                if win_name == "w3" and f2_proto == "F2_delayed_30d" and max_abs_diff != 0.0:
                    raise AssertionError(
                        f"Negative control violated on w3/F2_delayed_30d/{recipe_name}: max_abs_diff={max_abs_diff}"
                    )

                # Temporal slices showing when live validation feedback turns on.
                slice_specs = (
                    (("day_01_07", 0, 7), ("day_08_30", 7, 30), ("day_31_60", 30, 60), ("day_61_84", 60, 84))
                    if win_name == "long84"
                    else (("day_01_07", 0, 7), ("day_08_28", 7, 28))
                )
                slices_out: dict[str, Any] = {}
                for s_label, d_lo, d_hi in slice_specs:
                    sm = (days_val >= d_lo) & (days_val < d_hi)
                    if int(y_val[sm].sum()) > 0 and int(y_val[sm].sum()) < int(sm.sum()):
                        auc_f1_s = float(roc_auc_score(y_val[sm], preds_f1[sm]))
                        auc_h_s = float(roc_auc_score(y_val[sm], preds_h[sm]))
                        auc_l_s = float(roc_auc_score(y_val[sm], preds_l[sm]))
                        slices_out[s_label] = {
                            "rows": int(sm.sum()),
                            "positives": int(y_val[sm].sum()),
                            "f1_auc": round(auc_f1_s, 6),
                            "f2_history_only_auc": round(auc_h_s, 6),
                            "f2_live_auc": round(auc_l_s, 6),
                            "delta_history_auc": round(auc_h_s - auc_f1_s, 6),
                            "delta_live_auc": round(auc_l_s - auc_h_s, 6),
                        }

                b1_entry[recipe_name] = {
                    "history_only_all_auc": round(float(roc_auc_score(y_val, preds_h)), 6),
                    "history_only_all_ap": round(float(average_precision_score(y_val, preds_h)), 6),
                    "history_only_w_ap": round(float(average_precision_score(y_val[w_mask], preds_h[w_mask])), 6),
                    "live_all_auc": round(float(roc_auc_score(y_val, preds_l)), 6),
                    "live_all_ap": round(float(average_precision_score(y_val, preds_l)), 6),
                    "live_w_ap": round(float(average_precision_score(y_val[w_mask], preds_l[w_mask])), 6),
                    "max_abs_pred_diff_live_vs_history": max_abs_diff,
                    "delta_history_vs_f1": paired_day_bootstrap_diff(
                        y_val, preds_h, preds_f1, days_val, replicates=bootstrap_replicates, block_days=1
                    ),
                    "delta_live_vs_history": paired_day_bootstrap_diff(
                        y_val, preds_l, preds_h, days_val, replicates=bootstrap_replicates, block_days=1
                    ),
                    "temporal_slices": slices_out,
                }
            win_out["b1_history_vs_live_feedback"][f2_proto] = b1_entry

        # --- B4: Streaming State Feature Update Ablation (U0..U8) Explaining F1 < F0 ---
        if "F0_frozen_history" in proto_blocks and "F1_strict_online" in proto_blocks:
            f0_block = proto_blocks["F0_frozen_history"][0][active]
            f1_block = proto_blocks["F1_strict_online"][0][active]
            inherited_f0 = [*base_cols, *FEATURES]
            keep_no_card1 = [i for i, col in enumerate(inherited_f0) if col != RAW]
            full_names_f0 = [inherited_f0[i] for i in keep_no_card1] + [FREQUENCY]
            u_configs = {
                "U0_all_frozen": (),
                "U1_only_event_count": (0,),
                "U2_only_previous_days": (1,),
                "U3_only_amount_mean": (2,),
                "U4_only_amount_std": (3,),
                "U5_only_c13_distinct": (4,),
                "U6_all_online": (0, 1, 2, 3, 4),
                "U7_online_except_event_count": (1, 2, 3, 4),
                "U8_online_except_previous_days": (0, 2, 3, 4),
            }
            for model_source in ("F0_frozen_history", "F1_strict_online"):
                booster_e040, _, col_idx_e040, _ = trained_boosters[(model_source, "e040")]
                b4_rows: dict[str, Any] = {}
                base_u0_auc = None
                for u_name, online_cols in u_configs.items():
                    mixed_block = f0_block.copy()
                    for c_i in online_cols:
                        mixed_block[:, c_i] = f1_block[:, c_i]
                    Q_mix = np.column_stack((np.column_stack((Q_base, mixed_block))[:, keep_no_card1], freq[active]))
                    p_mix = _predict_booster(booster_e040, Q_mix[:, col_idx_e040], n_jobs=n_jobs)
                    auc_u = float(roc_auc_score(y_val, p_mix))
                    ap_u = float(average_precision_score(y_val, p_mix))
                    w_ap_u = float(average_precision_score(y_val[w_mask], p_mix[w_mask]))
                    if base_u0_auc is None:
                        base_u0_auc = auc_u
                    b4_rows[u_name] = {
                        "all_auc": round(auc_u, 6),
                        "delta_vs_U0_auc": round(auc_u - base_u0_auc, 6),
                        "all_ap": round(ap_u, 6),
                        "w_ap": round(w_ap_u, 6),
                    }
                win_out["b4_streaming_state_ablation"][f"e040_trained_on_{model_source}"] = b4_rows

        # --- Paired Bootstrap Comparisons (1-day Cluster + 3-day Moving Block) + 4-Way Interaction ---
        pair_specs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for recipe_name in ("e031", "e039", "e040"):
            pair_specs.extend([
                (f"F3_minus_F1_{recipe_name}_all", all_preds[("F3_competition_batch", recipe_name)], all_preds[("F1_strict_online", recipe_name)], y_val, days_val),
                (f"F1_minus_F0_{recipe_name}_all", all_preds[("F1_strict_online", recipe_name)], all_preds[("F0_frozen_history", recipe_name)], y_val, days_val),
                (f"F2d7_minus_F1_{recipe_name}_all", all_preds[("F2_delayed_7d", recipe_name)], all_preds[("F1_strict_online", recipe_name)], y_val, days_val),
                (f"F2d30_minus_F1_{recipe_name}_all", all_preds[("F2_delayed_30d", recipe_name)], all_preds[("F1_strict_online", recipe_name)], y_val, days_val),
            ])
        for proto in ("F1_strict_online", "F3_competition_batch"):
            pair_specs.extend([
                (f"e040_minus_e039_{proto}_all", all_preds[(proto, "e040")], all_preds[(proto, "e039")], y_val, days_val),
                (f"e040_minus_e039_{proto}_w", all_preds[(proto, "e040")][w_mask], all_preds[(proto, "e039")][w_mask], y_val[w_mask], days_val[w_mask]),
                (f"e040_minus_e031_{proto}_all", all_preds[(proto, "e040")], all_preds[(proto, "e031")], y_val, days_val),
                (f"e039_minus_e031_{proto}_all", all_preds[(proto, "e039")], all_preds[(proto, "e031")], y_val, days_val),
            ])

        for label, sa, sb, yy, dd in pair_specs:
            win_out["paired_comparisons"][label] = paired_day_bootstrap_diff(
                yy, sa, sb, dd, replicates=bootstrap_replicates, block_days=1
            )
            win_out["paired_comparisons_3day_block"][label] = paired_day_bootstrap_diff(
                yy, sa, sb, dd, replicates=bootstrap_replicates, block_days=3
            )

        # Four-way batch-dependence interactions: I = (M(a,F3)-M(b,F3)) - (M(a,F1)-M(b,F1)).
        for cand in ("e040", "e039"):
            win_out["four_way_interactions"][f"I_{cand}_vs_e031_F3_vs_F1_1day"] = paired_four_way_interaction(
                y_val,
                all_preds[("F3_competition_batch", cand)],
                all_preds[("F3_competition_batch", "e031")],
                all_preds[("F1_strict_online", cand)],
                all_preds[("F1_strict_online", "e031")],
                days_val,
                replicates=bootstrap_replicates,
                block_days=1,
            )
            win_out["four_way_interactions"][f"I_{cand}_vs_e031_F3_vs_F1_3day"] = paired_four_way_interaction(
                y_val,
                all_preds[("F3_competition_batch", cand)],
                all_preds[("F3_competition_batch", "e031")],
                all_preds[("F1_strict_online", cand)],
                all_preds[("F1_strict_online", "e031")],
                days_val,
                replicates=bootstrap_replicates,
                block_days=3,
            )

        report["windows"][win_name] = win_out

    report["total_seconds"] = round(time.perf_counter() - t0, 2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean-room IEEE-CIS F0-F3 online vs batch, B1/B4 & review-budget benchmark")
    parser.add_argument("--data-root", type=Path, required=True, help="Directory with official IEEE-CIS CSV files")
    parser.add_argument("--output-json", type=Path, required=True, help="Destination path for JSON report")
    parser.add_argument("--windows", nargs="+", default=["long84", "w3"], choices=list(WINDOWS))
    parser.add_argument("--protocols", nargs="+", default=list(PROTOCOLS), choices=list(PROTOCOLS))
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    args = parser.parse_args()

    result = run_benchmark(
        args.data_root,
        windows=tuple(args.windows),
        protocols=tuple(args.protocols),
        n_jobs=args.n_jobs,
        bootstrap_replicates=args.bootstrap_replicates,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote {args.output_json} in {result['total_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
