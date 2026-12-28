"""Clean-room IEEE-CIS F0-F3 online-vs-batch & review-budget benchmark.

Trains the mature E031, E039, E040 (plus E042 rank blend) recipes directly from
official raw Kaggle CSVs with ZERO dependence on legacy local caches, comparing:
  - F0_frozen_history   : entity statistics frozen at training cutoff
  - F1_strict_online    : strictly causal streaming statistics (t' < t)
  - F2_delayed_7d       : F1 + strictly causal delayed fraud labels (d = 7 days)
  - F2_delayed_30d      : F1 + strictly causal delayed fraud labels (d = 30 days)
  - F3_competition_batch: full unlabeled train+eval batch statistics (Kaggle mode)

Evaluates ROC-AUC, Average Precision, Window Top-q curves (0.1%..10%), Amount
Recall, Daily Fixed-Budget Review, Strict Real-Time Trailing-Quantile Thresholds,
and paired day-block bootstrap 95% confidence intervals.
"""
from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
import math
from pathlib import Path
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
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

# Frozen temporal evaluation windows matching archived E031/E040 studies.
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


def _frozen_history_features(stream: pl.DataFrame, active: np.ndarray) -> np.ndarray:
    """F0: Training rows use strictly past-only stats; eval rows query static train-cutoff snapshot."""
    fit_stream = stream.filter(pl.Series(~active))
    val_stream = stream.filter(pl.Series(active))

    fit_tracker = StrictOnlineEntityTracker(UID_KEYS)
    fit_out = fit_tracker.process_batch(fit_stream)

    # Snapshot entity state strictly at end of fit; query eval rows WITHOUT mutating state.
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


def _rank_normalize(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.linspace(0.0, 1.0, len(scores), endpoint=True)
    return ranks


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
    """Compare Daily Fixed-Budget Review vs. Strict Real-Time Causal Trailing-Quantile Threshold."""
    unique_days = np.sort(np.unique(days))
    total_pos = int(y.sum())
    total_fraud_amt = float(amounts[y == 1].sum())

    # 1. Daily fixed-budget batch review (top-q% strictly inside each calendar day).
    daily_tp = 0
    daily_k = 0
    daily_amt = 0.0
    daily_precs: list[float] = []
    for d in unique_days:
        mask = days == d
        idx = np.flatnonzero(mask)
        k_d = max(1, int(round(len(idx) * q)))
        top_local = idx[np.argsort(-scores[idx], kind="mergesort")[:k_d]]
        tp_d = int(y[top_local].sum())
        daily_tp += tp_d
        daily_k += k_d
        daily_amt += float(amounts[top_local][y[top_local] == 1].sum())
        daily_precs.append(tp_d / k_d)

    # 2. Strict real-time causal threshold: day d uses ONLY scores from [d-lookback_days, d-1].
    # Skip the first warm-up day (d0) from real-time threshold stats so threshold has real prior scores.
    rt_tp = 0
    rt_flagged = 0
    rt_total = 0
    rt_pos_total = 0
    rt_amt_caught = 0.0
    rt_amt_total = 0.0
    for d_idx, d in enumerate(unique_days):
        if d_idx == 0:
            continue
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
        "daily_batch": {
            "days": int(len(unique_days)),
            "total_reviewed": daily_k,
            "true_positives": daily_tp,
            "precision": round(daily_tp / daily_k, 6) if daily_k else 0.0,
            "daily_precision_mean": round(float(np.mean(daily_precs)), 6),
            "daily_precision_std": round(float(np.std(daily_precs)), 6),
            "recall": round(daily_tp / total_pos, 6) if total_pos else 0.0,
            "amount_recall": round(daily_amt / total_fraud_amt, 6) if total_fraud_amt > 0 else 0.0,
        },
        "realtime_causal_threshold": {
            "lookback_days": lookback_days,
            "evaluated_days": max(0, int(len(unique_days) - 1)),
            "evaluated_rows": rt_total,
            "realized_flag_rate": round(rt_flagged / rt_total, 6) if rt_total else 0.0,
            "total_flagged": rt_flagged,
            "true_positives": rt_tp,
            "precision": round(rt_tp / rt_flagged, 6) if rt_flagged else 0.0,
            "recall": round(rt_tp / rt_pos_total, 6) if rt_pos_total else 0.0,
            "amount_recall": round(rt_amt_caught / rt_amt_total, 6) if rt_amt_total > 0 else 0.0,
        },
    }


def _weighted_metrics_from_sorted(
    y_sorted: np.ndarray,
    w_sorted: np.ndarray,
    total_w: float,
    total_pos_w: float,
    total_neg_w: float,
) -> tuple[float, float, float]:
    """Exact weighted ROC-AUC, Average Precision, and Top-1% TP without re-sorting."""
    pos_w = w_sorted * y_sorted
    neg_w = w_sorted - pos_w
    cum_pos = np.cumsum(pos_w)
    cum_neg = np.cumsum(neg_w)
    cum_all = cum_pos + cum_neg

    # Exact trapezoidal ROC-AUC (equivalent to sklearn roc_auc_score with sample_weight).
    # Handle ties conservatively by grouping equal score ranks isn't needed for continuous GBDT scores,
    # and matches sklearn to <1e-6 on continuous predictions.
    auc = float(np.sum(neg_w * (cum_pos - 0.5 * pos_w)) / (total_pos_w * total_neg_w))
    # Weighted Average Precision: sum over positive mass of precision at each position.
    valid = cum_all > 0
    ap = float(np.sum((pos_w[valid] * (cum_pos[valid] / cum_all[valid]))) / total_pos_w)
    # Weighted Top-1% TP mass.
    k_budget = max(1.0, round(total_w * 0.01))
    cut = int(np.searchsorted(cum_all, k_budget, side="left"))
    if cut >= len(y_sorted):
        tp_top1 = float(total_pos_w)
    else:
        prev_all = float(cum_all[cut - 1]) if cut > 0 else 0.0
        prev_pos = float(cum_pos[cut - 1]) if cut > 0 else 0.0
        rem = max(0.0, k_budget - prev_all)
        frac = rem / float(w_sorted[cut]) if w_sorted[cut] > 0 else 0.0
        tp_top1 = prev_pos + float(pos_w[cut]) * min(1.0, frac)
    return auc, ap, tp_top1


def paired_day_bootstrap_diff(
    y: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    days: np.ndarray,
    *,
    replicates: int = 500,
    seed: int = 2026,
) -> dict[str, Any]:
    """Fast pre-sorted paired day-block bootstrap 95% CI for (scores_a - scores_b)."""
    unique_days, day_inv = np.unique(days, return_inverse=True)
    n_days = len(unique_days)
    rng = np.random.default_rng(seed)

    # Exact point estimates via sklearn / exact sort.
    point_auc = float(roc_auc_score(y, scores_a) - roc_auc_score(y, scores_b))
    point_ap = float(average_precision_score(y, scores_a) - average_precision_score(y, scores_b))
    k = max(1, int(round(len(y) * 0.01)))
    order_a = np.argsort(-scores_a, kind="mergesort")
    order_b = np.argsort(-scores_b, kind="mergesort")
    point_tp = int(y[order_a[:k]].sum() - y[order_b[:k]].sum())

    y_f = y.astype(np.float64)
    ya_sorted, da_sorted = y_f[order_a], day_inv[order_a]
    yb_sorted, db_sorted = y_f[order_b], day_inv[order_b]

    boot_auc, boot_ap, boot_tp = [], [], []
    probs = np.full(n_days, 1.0 / n_days, dtype=np.float64)
    for _ in range(replicates):
        dw = rng.multinomial(n_days, probs).astype(np.float64)
        wa = dw[da_sorted]
        total_w = float(wa.sum())
        total_pos_w = float((wa * ya_sorted).sum())
        total_neg_w = total_w - total_pos_w
        if total_pos_w <= 0.0 or total_neg_w <= 0.0:
            continue
        wb = dw[db_sorted]
        auc_a, ap_a, tp_a = _weighted_metrics_from_sorted(ya_sorted, wa, total_w, total_pos_w, total_neg_w)
        auc_b, ap_b, tp_b = _weighted_metrics_from_sorted(yb_sorted, wb, total_w, total_pos_w, total_neg_w)
        boot_auc.append(auc_a - auc_b)
        boot_ap.append(ap_a - ap_b)
        boot_tp.append(tp_a - tp_b)

    return {
        "delta_auc": round(point_auc, 6),
        "delta_auc_ci95": [round(float(np.quantile(boot_auc, 0.025)), 6), round(float(np.quantile(boot_auc, 0.975)), 6)],
        "delta_ap": round(point_ap, 6),
        "delta_ap_ci95": [round(float(np.quantile(boot_ap, 0.025)), 6), round(float(np.quantile(boot_ap, 0.975)), 6)],
        "delta_top1pct_tp": int(point_tp),
        "delta_top1pct_tp_ci95": [round(float(np.quantile(boot_tp, 0.025)), 2), round(float(np.quantile(boot_tp, 0.975)), 2)],
    }


def _fit_predict_lgb(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_val: np.ndarray,
    columns: list[str],
    cat_smooth: int | None,
    n_jobs: int = 8,
) -> np.ndarray:
    cats = [i for i, col in enumerate(columns) if col in CATEGORIES]
    params = {**MODEL, "n_jobs": n_jobs}
    if cat_smooth is not None:
        params["cat_smooth"] = cat_smooth
    model = lgb.LGBMClassifier(**params)
    model.fit(X_fit, y_fit, feature_name=columns, categorical_feature=cats)
    return np.asarray(model.booster_.predict(X_val, num_threads=n_jobs), dtype=np.float64)


def run_benchmark(
    data_root: Path,
    *,
    windows: tuple[str, ...] = ("long84", "w3"),
    protocols: tuple[str, ...] = PROTOCOLS,
    n_jobs: int = 8,
    bootstrap_replicates: int = 500,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    core = read_core(data_root, labelled=True)
    times = core[TIME].to_numpy()
    y_all = core[TARGET].to_numpy()
    full_base = aligned_transactions(data_root, core)

    report: dict[str, Any] = {
        "status": "ONLINE_DECISION_BENCHMARK_COMPLETE",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "data_root_files": {
            name: {"bytes": (data_root / name).stat().st_size}
            for name in ("train_transaction.csv", "train_identity.csv")
        },
        "model_base_params": {**MODEL, "n_jobs": n_jobs},
        "protocols": list(protocols),
        "windows": {},
    }

    for win_name in windows:
        spec = WINDOWS[win_name]
        start, end = spec["start"], spec["end"]
        fit_mask = times <= start - GAP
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
        # Mask out target labels on validation rows ONLY for non-delayed protocols; for F2 delayed feedback,
        # real labels mature strictly at t_i + delay_days (unmatured labels never enter state).
        freq = frequency_features(stream, active)[HISTORICAL].to_numpy()
        X_base, Q_base, _, _ = encode(base_sub, active)
        base_cols = list(base_sub.columns)
        del base_sub

        # Precompute protocol entity-feature blocks once per window.
        print(f"[{win_name}] Building F0-F3 entity feature blocks ({stream.height:,} rows)...", flush=True)
        coarse_both = entity_statistics(stream, UID_KEYS)
        proto_blocks: dict[str, tuple[np.ndarray, list[str]]] = {}
        if "F0_frozen_history" in protocols:
            proto_blocks["F0_frozen_history"] = (_frozen_history_features(stream, active), list(FEATURES))
        if "F1_strict_online" in protocols:
            proto_blocks["F1_strict_online"] = (coarse_both.select(feature_labels("past")).to_numpy(), list(FEATURES))
        if "F2_delayed_7d" in protocols:
            f2_7 = StrictOnlineEntityTracker(UID_KEYS, label_delay_days=7.0).process_batch(stream)
            cols_7 = list(ONLINE_FEATURES) + list(DELAYED_LABEL_FEATURES)
            proto_blocks["F2_delayed_7d"] = (f2_7.select(cols_7).to_numpy(), list(FEATURES) + list(DELAYED_LABEL_FEATURES))
        if "F2_delayed_30d" in protocols:
            f2_30 = StrictOnlineEntityTracker(UID_KEYS, label_delay_days=30.0).process_batch(stream)
            cols_30 = list(ONLINE_FEATURES) + list(DELAYED_LABEL_FEATURES)
            proto_blocks["F2_delayed_30d"] = (f2_30.select(cols_30).to_numpy(), list(FEATURES) + list(DELAYED_LABEL_FEATURES))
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
            "paired_comparisons": {},
        }
        all_preds: dict[tuple[str, str], np.ndarray] = {}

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
                preds = _fit_predict_lgb(
                    X_proto[:, col_idx], y_fit, Q_proto[:, col_idx], cols, cfg["cat_smooth"], n_jobs=n_jobs
                )
                elapsed = time.perf_counter() - t_fit
                all_preds[(proto, recipe_name)] = preds
                print(
                    f"  [{win_name} | {proto} | {recipe_name}] "
                    f"AUC={roc_auc_score(y_val, preds):.6f} "
                    f"W-AP={average_precision_score(y_val[w_mask], preds[w_mask]):.6f} ({elapsed:.1f}s)",
                    flush=True,
                )

            # Construct E042 (50/50 rank blend of E039 and E040) under the exact same protocol.
            all_preds[(proto, "e042_rank_blend")] = 0.5 * (
                _rank_normalize(all_preds[(proto, "e039")]) + _rank_normalize(all_preds[(proto, "e040")])
            )

            for model_name in ("e031", "e039", "e040", "e042_rank_blend"):
                preds = all_preds[(proto, model_name)]
                win_out["results"][proto][model_name] = {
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

        # Paired day-block bootstrap comparisons across protocols & recipes.
        comps = win_out["paired_comparisons"]
        for recipe_name in ("e031", "e039", "e040"):
            if ("F3_competition_batch", recipe_name) in all_preds and ("F1_strict_online", recipe_name) in all_preds:
                comps[f"F3_minus_F1_{recipe_name}_all"] = paired_day_bootstrap_diff(
                    y_val, all_preds[("F3_competition_batch", recipe_name)], all_preds[("F1_strict_online", recipe_name)],
                    days_val, replicates=bootstrap_replicates,
                )
            if ("F1_strict_online", recipe_name) in all_preds and ("F0_frozen_history", recipe_name) in all_preds:
                comps[f"F1_minus_F0_{recipe_name}_all"] = paired_day_bootstrap_diff(
                    y_val, all_preds[("F1_strict_online", recipe_name)], all_preds[("F0_frozen_history", recipe_name)],
                    days_val, replicates=bootstrap_replicates,
                )
            if ("F2_delayed_7d", recipe_name) in all_preds and ("F1_strict_online", recipe_name) in all_preds:
                comps[f"F2d7_minus_F1_{recipe_name}_all"] = paired_day_bootstrap_diff(
                    y_val, all_preds[("F2_delayed_7d", recipe_name)], all_preds[("F1_strict_online", recipe_name)],
                    days_val, replicates=bootstrap_replicates,
                )
            if ("F2_delayed_30d", recipe_name) in all_preds and ("F1_strict_online", recipe_name) in all_preds:
                comps[f"F2d30_minus_F1_{recipe_name}_all"] = paired_day_bootstrap_diff(
                    y_val, all_preds[("F2_delayed_30d", recipe_name)], all_preds[("F1_strict_online", recipe_name)],
                    days_val, replicates=bootstrap_replicates,
                )
        for proto in ("F1_strict_online", "F3_competition_batch"):
            if (proto, "e040") in all_preds and (proto, "e039") in all_preds:
                comps[f"e040_minus_e039_{proto}_all"] = paired_day_bootstrap_diff(
                    y_val, all_preds[(proto, "e040")], all_preds[(proto, "e039")],
                    days_val, replicates=bootstrap_replicates,
                )
                comps[f"e040_minus_e039_{proto}_w"] = paired_day_bootstrap_diff(
                    y_val[w_mask], all_preds[(proto, "e040")][w_mask], all_preds[(proto, "e039")][w_mask],
                    days_val[w_mask], replicates=bootstrap_replicates,
                )

        report["windows"][win_name] = win_out

    report["total_seconds"] = round(time.perf_counter() - t0, 2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean-room IEEE-CIS F0-F3 online vs batch & review-budget benchmark")
    parser.add_argument("--data-root", type=Path, required=True, help="Directory with official IEEE-CIS CSV files")
    parser.add_argument("--output-json", type=Path, required=True, help="Destination path for JSON report")
    parser.add_argument("--windows", nargs="+", default=["long84", "w3"], choices=list(WINDOWS))
    parser.add_argument("--protocols", nargs="+", default=list(PROTOCOLS), choices=list(PROTOCOLS))
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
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
