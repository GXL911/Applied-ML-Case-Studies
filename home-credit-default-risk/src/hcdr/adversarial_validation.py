"""P1.5B: fixed, out-of-fold train/test domain classification."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from hcdr.relational_audit import scan

SEED = 2026
N_SPLITS = 3
SOURCES = {
    "bureau": "bureau.csv",
    "previous": "previous_application.csv",
    "pos": "POS_CASH_balance.csv",
    "card": "credit_card_balance.csv",
    "installments": "installments_payments.csv",
}


def history_flags(root: Path, spine: pl.DataFrame) -> pl.DataFrame:
    """Only observed source availability, not risk outcomes or raw IDs as inputs."""
    parent = scan(root, SOURCES["previous"]).select("SK_ID_PREV")
    result = spine
    for name, filename in SOURCES.items():
        frame = scan(root, filename)
        flag = f"has_{name}"
        owners = frame.select("SK_ID_CURR").unique().collect(engine="streaming")
        result = result.join(
            owners.with_columns(pl.lit(1).alias(flag)),
            on="SK_ID_CURR", how="left", maintain_order="left",
        ).with_columns(pl.col(flag).fill_null(0))
        if name in ("pos", "card", "installments"):
            orphan = frame.select("SK_ID_PREV", "SK_ID_CURR").unique().join(
                parent, on="SK_ID_PREV", how="anti",
            ).select("SK_ID_CURR").unique().collect(engine="streaming")
            flag = f"has_{name}_orphan"
            result = result.join(
                orphan.with_columns(pl.lit(1).alias(flag)),
                on="SK_ID_CURR", how="left", maintain_order="left",
            ).with_columns(pl.col(flag).fill_null(0))
    if not result["SK_ID_CURR"].equals(spine["SK_ID_CURR"]):
        raise ValueError("History flags changed application alignment")
    return result.drop("SK_ID_CURR")


def fold_encode(values: list, train_idx: np.ndarray, valid_idx: np.ndarray) -> tuple:
    """Learn category vocabulary on fold training only; unknown/null -> -1."""
    vocab = sorted({values[i] for i in train_idx if values[i] is not None})
    mapping = {value: i for i, value in enumerate(vocab)}
    return (
        np.fromiter((mapping.get(values[i], -1) for i in train_idx), dtype=np.float32),
        np.fromiter((mapping.get(values[i], -1) for i in valid_idx), dtype=np.float32),
    )


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "auc": float(roc_auc_score(y, p)),
        "ap": float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
    }


def run(root: Path, output: Path, threads: int) -> dict:
    start = time.perf_counter()
    a, b = (scan(root, f"application_{s}.csv") for s in ("train", "test"))
    names = [c for c in a.collect_schema().names() if c not in ("TARGET", "SK_ID_CURR")]
    if set(names) != set(b.collect_schema().names()) - {"SK_ID_CURR"}:
        raise ValueError("Unexpected domain feature schema")
    frames = [
        frame.select(["SK_ID_CURR", *names]).collect(engine="streaming")
        for frame in (a, b)
    ]
    n_train, n_test = (frame.height for frame in frames)
    data = pl.concat(frames)
    del frames
    spine = data.select("SK_ID_CURR")
    if spine["SK_ID_CURR"].null_count() or spine["SK_ID_CURR"].n_unique() != data.height:
        raise ValueError("Application IDs must be complete and unique across domains")
    hist = history_flags(root, spine)
    hist_names = hist.columns
    h = hist.to_numpy().astype(np.float32)
    del hist, spine
    x = data.drop("SK_ID_CURR")
    del data
    numeric = [c for c in names if x.schema[c].is_numeric()]
    categorical = [c for c in names if c not in numeric]
    ordered = numeric + categorical
    base = x.select(numeric).to_numpy().astype(np.float32)
    base[~np.isfinite(base)] = np.nan
    categories = [x[c].to_list() for c in categorical]
    missing = np.column_stack(
        [np.isnan(base)] + [
            np.array([v is None for v in col], dtype=bool) for col in categories
        ]
    ).astype(np.float32)
    del x
    y = np.r_[np.zeros(n_train, dtype=np.int8), np.ones(n_test, dtype=np.int8)]
    cv = list(StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED).split(y, y))
    scenarios = {
        "history_flags_only": hist_names,
        "availability_only": [f"missing_{c}" for c in ordered] + hist_names,
        "application_raw": ordered,
        "application_plus_history": ordered + hist_names,
    }
    oof = {s: np.full(y.size, np.nan) for s in scenarios}
    gains = {s: np.zeros(len(cols)) for s, cols in scenarios.items()}
    fold_rows = []
    for fold, (tr, va) in enumerate(cv, 1):
        cat_tr, cat_va = [], []
        for col in categories:
            t, v = fold_encode(col, tr, va)
            cat_tr.append(t)
            cat_va.append(v)
        raw_tr = np.column_stack([base[tr], *cat_tr])
        raw_va = np.column_stack([base[va], *cat_va])
        cat_idx = list(range(len(numeric), len(ordered)))
        for scenario in scenarios:
            print(f"Domain fold {fold}/{N_SPLITS}: {scenario}", flush=True)
            if scenario == "history_flags_only":
                xt, xv, cats = h[tr], h[va], []
            elif scenario == "availability_only":
                xt = np.column_stack([missing[tr], h[tr]])
                xv = np.column_stack([missing[va], h[va]])
                cats = []
            elif scenario == "application_raw":
                xt, xv, cats = raw_tr, raw_va, cat_idx
            else:
                xt = np.column_stack([raw_tr, h[tr]])
                xv = np.column_stack([raw_va, h[va]])
                cats = cat_idx
            model = lgb.LGBMClassifier(
                n_estimators=100, learning_rate=0.05, num_leaves=31,
                min_child_samples=100, random_state=SEED,
                n_jobs=threads, deterministic=True, force_col_wise=True,
                verbosity=-1, importance_type="gain",
            )
            model.fit(xt, y[tr], categorical_feature=cats)
            p = model.predict_proba(xv)[:, 1]
            if np.isfinite(oof[scenario][va]).any():
                raise ValueError("Repeated OOF assignment")
            oof[scenario][va] = p
            gain = model.feature_importances_.astype(float)
            gains[scenario] += gain / gain.sum() if gain.sum() else gain
            fold_rows.append({
                "scenario": scenario, "fold": fold,
                "validation_rows": int(va.size),
                "validation_test_rows": int(y[va].sum()),
                **scores(y[va], p),
            })
            del model, xt, xv
        del raw_tr, raw_va
    summaries, importance = [], []
    for scenario, p in oof.items():
        if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError(f"Invalid or incomplete OOF predictions: {scenario}")
        rows = [r for r in fold_rows if r["scenario"] == scenario]
        aucs = [r["auc"] for r in rows]
        summaries.append({
            "scenario": scenario, "features": len(scenarios[scenario]),
            "oof_rows": int(p.size), "test_rows": n_test,
            "pooled_oof_auc": scores(y, p)["auc"],
            "mean_fold_auc": float(np.mean(aucs)),
            "sd_fold_auc": float(np.std(aucs, ddof=1)),
            "pooled_oof_ap": scores(y, p)["ap"],
            "pooled_oof_log_loss": scores(y, p)["log_loss"],
        })
        importance.extend({
            "scenario": scenario, "feature": name, "mean_normalized_gain": float(g),
        } for name, g in zip(scenarios[scenario], gains[scenario] / N_SPLITS, strict=True))
    output.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(fold_rows).write_csv(output / "p1_5b_domain_folds.csv")
    pl.DataFrame(summaries).write_csv(output / "p1_5b_domain_summary.csv")
    pl.DataFrame(importance).sort(
        ["scenario", "mean_normalized_gain"], descending=[False, True],
    ).write_csv(output / "p1_5b_domain_importance.csv")
    metadata = {
        "seed": SEED, "folds": N_SPLITS, "trees": 100, "threads": threads,
        "train_rows": n_train, "test_rows": n_test,
        "domain_ap_baseline": n_test / y.size,
        "elapsed_seconds": time.perf_counter() - start,
        "scope": "domain labels only; no risk TARGET, no ID features",
        "lightgbm_version": lgb.__version__,
    }
    (output / "p1_5b_domain_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8",
    )
    print(pl.DataFrame(summaries))
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/audits"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    run(args.data_dir, args.output_dir, args.threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
