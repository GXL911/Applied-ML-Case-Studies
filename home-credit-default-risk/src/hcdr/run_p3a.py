"""P3A: application feature-family experiments on the frozen development folds."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import sklearn
import yaml

from hcdr.adversarial_validation import fold_encode, history_flags
from hcdr.data_audit import sha256_file
from hcdr.finish_p1 import EXPECTED_VERSION, peak_rss_bytes, verify_manifest
from hcdr.relational_audit import scan
from hcdr.run_artifacts import write_experiment_report
from hcdr.run_p2 import categorical_arrays, metrics, numeric_arrays, paired_slices

BASELINE_HASH = "ca36caf60e1d6573c5e7409a1ecb0ddbd2c3f3cf518a35ce2279abb4509bd3f9"
BASELINE = "E003_lightgbm"
QUERY_FIELDS = tuple(
    f"AMT_REQ_CREDIT_BUREAU_{s}" for s in ("HOUR", "DAY", "WEEK", "MON", "QRT", "YEAR")
)
SCENARIOS = ("E004A_ratios", "E004B_scores", "E004C_combined", "E004D_query_ablation")


def safe_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Only nonnegative finite numerators and strictly positive finite denominators."""
    out = np.full(a.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(a) & np.isfinite(b) & (a >= 0) & (b > 0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        np.divide(a, b, out=out, where=valid)
    out[~np.isfinite(out)] = np.nan
    return out


def ratio_features(base: np.ndarray, names: list[str]) -> dict[str, np.ndarray]:
    def col(name: str) -> np.ndarray:
        return base[:, names.index(name)]

    result = {}
    for label, a, b in (
        ("CREDIT_INCOME", "AMT_CREDIT", "AMT_INCOME_TOTAL"),
        ("ANNUITY_INCOME", "AMT_ANNUITY", "AMT_INCOME_TOTAL"),
        ("ANNUITY_CREDIT", "AMT_ANNUITY", "AMT_CREDIT"),
        ("GOODS_CREDIT", "AMT_GOODS_PRICE", "AMT_CREDIT"),
        ("CREDIT_ANNUITY", "AMT_CREDIT", "AMT_ANNUITY"),
        ("INCOME_FAMILY", "AMT_INCOME_TOTAL", "CNT_FAM_MEMBERS"),
        ("CHILDREN_FAMILY", "CNT_CHILDREN", "CNT_FAM_MEMBERS"),
    ):
        result[f"APP_{label}"] = safe_ratio(col(a), col(b))
    employment, birth = col("DAYS_EMPLOYED"), col("DAYS_BIRTH")
    employment = np.where(employment <= 0, -employment, np.nan)
    age = np.where(birth < 0, -birth, np.nan)
    result["APP_EMPLOYED_AGE"] = safe_ratio(employment, age)
    return result


def score_features(base: np.ndarray, names: list[str]) -> dict[str, np.ndarray]:
    x = base[:, [names.index(f"EXT_SOURCE_{i}") for i in (1, 2, 3)]]
    valid = np.isfinite(x)
    count = valid.sum(axis=1)
    lo = np.where(valid, x, np.inf).min(axis=1)
    hi = np.where(valid, x, -np.inf).max(axis=1)
    lo[count == 0] = np.nan
    hi[count == 0] = np.nan
    mean = safe_ratio(np.where(valid, x, 0).sum(axis=1), count)
    return {
        "APP_EXT_COUNT": count.astype(np.float32),
        "APP_EXT_MEAN": mean,
        "APP_EXT_MIN": lo,
        "APP_EXT_MAX": hi,
        "APP_EXT_RANGE": hi - lo,
    }


def verify_reference(root: Path, manifest: Path, reference: Path, freeze: Path) -> dict:
    if sha256_file(reference) != BASELINE_HASH:
        raise ValueError("P2 report is not the reviewed reference; do not overwrite it")
    ref = json.loads(reference.read_text(encoding="utf-8"))
    if ref["status"] != "BASELINES_COMPLETE_PENDING_REVIEW":
        raise ValueError("Unexpected P2 status")
    verify_manifest(root, manifest)
    if ref["freeze"]["data_version"] != EXPECTED_VERSION:
        raise ValueError("Data version mismatch")
    meta = json.loads((freeze / "freeze.json").read_text(encoding="utf-8"))
    if meta != ref["freeze"]:
        raise ValueError("Frozen metadata mismatch")
    for name, digest in meta["hashes"].items():
        if sha256_file(freeze / name) != digest:
            raise ValueError(f"Frozen artifact changed: {name}")
    if sha256_file(Path(ref["oof_path"])) != ref["oof_sha256"]:
        raise ValueError("Baseline OOF artifact changed")
    return ref


def run(root: Path, freeze: Path, ref: dict, run_dir: Path, cfg: dict) -> dict:
    start = time.perf_counter()
    assignments = pl.read_parquet(freeze / "fold_assignments.parquet").sort("SK_ID_CURR")
    frame = scan(root, "application_train.csv").join(
        assignments.lazy(), on="SK_ID_CURR", how="inner",
    ).sort("SK_ID_CURR").collect(engine="streaming")
    if not frame.select("SK_ID_CURR", "fold").equals(assignments):
        raise ValueError("Development row/fold alignment failed")
    if frame.height != 246008 or int(frame["TARGET"].sum()) != 19860:
        raise ValueError("Development population changed")
    y, folds = (frame[c].to_numpy() for c in ("TARGET", "fold"))
    ids = frame["SK_ID_CURR"]
    ref_oof = pl.read_parquet(ref["oof_path"]).sort("SK_ID_CURR")
    if not ref_oof.select("SK_ID_CURR", "fold").equals(assignments):
        raise ValueError("Baseline OOF alignment failed")
    p0 = ref_oof[BASELINE].to_numpy()
    observed = metrics(y, p0)
    expected = next(r for r in ref["summary"] if r["model"] == BASELINE)
    if any(abs(observed[k] - expected[k]) > 1e-12 for k in observed):
        raise ValueError("Baseline metrics failed replay")
    names = ref["features"]
    if set(frame.columns) - {"SK_ID_CURR", "TARGET", "fold"} != set(names):
        raise ValueError("Application schema changed")
    numeric = [c for c in names if frame.schema[c].is_numeric()]
    categorical = [c for c in names if c not in numeric]
    base = numeric_arrays(frame, numeric)
    raw_cats = [frame[c].to_list() for c in categorical]
    source = history_flags(root, frame.select("SK_ID_CURR"))
    flags = {c: source[c].to_numpy() for c in source.columns}
    flags["EXT_SOURCE_1_missing"] = np.isnan(base[:, numeric.index("EXT_SOURCE_1")])
    flags["NAME_CONTRACT_TYPE"] = categorical_arrays(frame, ["NAME_CONTRACT_TYPE"])[:, 0]
    del frame, source, ref_oof

    ratios = ratio_features(base, numeric)
    scores = score_features(base, numeric)
    specs = {
        SCENARIOS[0]: (numeric, ratios),
        SCENARIOS[1]: (numeric, scores),
        SCENARIOS[2]: (numeric, {**ratios, **scores}),
        SCENARIOS[3]: ([c for c in numeric if c not in QUERY_FIELDS], {}),
    }
    oof = {BASELINE: p0, **{s: np.full(y.size, np.nan) for s in SCENARIOS}}
    fold_rows = []
    profiles = [
        {"feature": name, "finite_rows": int(np.isfinite(a).sum()),
         "missing_rows": int(np.isnan(a).sum())}
        for name, a in {**ratios, **scores}.items()
    ]
    for k in range(5):
        tr, va = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        cat_tr, cat_va = [], []
        for col in raw_cats:
            a, b = fold_encode(col, tr, va)
            a[a < 0], b[b < 0] = np.nan, np.nan
            cat_tr.append(a)
            cat_va.append(b)
        reference_fold = metrics(y[va], p0[va])
        for scenario, (cols, added) in specs.items():
            tick = time.perf_counter()
            print(f"P3A fold {k + 1}/5: {scenario}", flush=True)
            ix = [numeric.index(c) for c in cols]
            xt = np.column_stack([base[np.ix_(tr, ix)], *cat_tr,
                                  *[a[tr] for a in added.values()]])
            xv = np.column_stack([base[np.ix_(va, ix)], *cat_va,
                                  *[a[va] for a in added.values()]])
            if np.isinf(xt).any() or np.isinf(xv).any():
                raise ValueError("Infinite feature")
            model = lgb.LGBMClassifier(**cfg)
            model.fit(xt, y[tr], categorical_feature=list(
                range(len(cols), len(cols) + len(categorical))
            ))
            pred = model.predict_proba(xv)[:, 1]
            if np.isfinite(oof[scenario][va]).any():
                raise ValueError("Repeated OOF assignment")
            oof[scenario][va] = pred
            m = metrics(y[va], pred)
            fold_rows.append({
                "experiment": scenario, "fold": k, "rows": int(va.size),
                "positive": int(y[va].sum()), **m,
                "delta_auc": m["roc_auc"] - reference_fold["roc_auc"],
                "seconds": time.perf_counter() - tick,
            })
            del model, xt, xv
    summary = []
    for scenario, (cols, added) in specs.items():
        m = metrics(y, oof[scenario])
        part = [r for r in fold_rows if r["experiment"] == scenario]
        summary.append({
            "experiment": scenario, "features": len(cols) + len(categorical) + len(added),
            "added": list(added), "removed": [c for c in numeric if c not in cols],
            **m, "delta_vs_E003": {k: m[k] - observed[k] for k in m},
            "positive_auc_folds": sum(r["delta_auc"] > 0 for r in part),
            "mean_fold_auc": float(np.mean([r["roc_auc"] for r in part])),
            "sd_fold_auc": float(np.std([r["roc_auc"] for r in part], ddof=1)),
        })
    path = run_dir / "oof.parquet"
    pl.DataFrame({"SK_ID_CURR": ids, "fold": folds, **oof}).write_parquet(path)
    return {
        "baseline_metrics_recomputed": observed, "summary": summary,
        "fold_results": fold_rows, "subgroup_results": paired_slices(y, oof, flags),
        "new_feature_profiles": profiles, "oof_sha256": sha256_file(path),
        "oof_path": str(path), "elapsed_seconds": time.perf_counter() - start,
        "process_peak_rss_bytes": peak_rss_bytes(),
        "holdout_evaluated": False, "test_predictions_generated": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.local.yaml"))
    parser.add_argument("--reference", type=Path,
                        default=Path("reports/audits/p2_baseline_summary.json"))
    args = parser.parse_args()
    out = Path("reports/audits/p3a_application_summary.json")
    subprocess.run([sys.executable, "-m", "pytest", "-q"], check=True)
    subprocess.run([sys.executable, "-m", "ruff", "check", "src", "tests"], check=True)
    freeze = Path("artifacts/validation")
    ref = verify_reference(args.data_dir, args.manifest, args.reference, freeze)
    cfg_path = Path("configs/model_baseline.yaml")
    if sha256_file(cfg_path) != ref["config_sha256"]:
        raise ValueError("Baseline config changed")
    versions = {"numpy": np.__version__, "polars": pl.__version__,
                "sklearn": sklearn.__version__, "lightgbm": lgb.__version__}
    if versions != ref["versions"]:
        raise ValueError("Baseline package versions changed")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["models"]["lightgbm"]
    cfg = {k: v for k, v in cfg.items() if k != "note"}
    cfg.update(n_jobs=ref["threads"], deterministic=True, force_col_wise=True)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = Path("artifacts/experiments") / f"P3A-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    result = {
        "status": "BLOCKED", "run_id": run_id, "reference_sha256": BASELINE_HASH,
        "freeze": ref["freeze"], "baseline_oof_sha256": ref["oof_sha256"],
        "config_sha256": ref["config_sha256"], "model_config": cfg, "versions": versions,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    try:
        result.update(run(args.data_dir, freeze, ref, run_dir, cfg))
        result["status"] = "APPLICATION_EXPERIMENTS_COMPLETE_PENDING_REVIEW"
    except Exception as exc:
        result["error"] = str(exc)
        raise
    finally:
        report = write_experiment_report(
            run_dir, out, result, "APPLICATION_EXPERIMENTS_COMPLETE_PENDING_REVIEW",
        )
        print(f"P3A status: {result['status']}; report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
