"""P2: freeze risk validation and run three application-only OOF baselines."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import sklearn
import yaml
from scipy.sparse import csr_matrix, hstack
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from hcdr.adversarial_validation import fold_encode, history_flags
from hcdr.data_audit import sha256_file
from hcdr.finish_p1 import EXPECTED_VERSION, peak_rss_bytes, verify_manifest
from hcdr.relational_audit import scan
from hcdr.run_artifacts import write_experiment_report

SEED = 2026
VERSION = "HCDR-VAL-v1.0"
APPROVED_GATE_HASH = "54378fa31edbd8635c133841e7da8186e6eea170a150964b4ee08a38938c98dd"
FEATURE_VERSION = "application_raw_sentinel_aware_v1"
MODELS = ("E001_dummy", "E002_logistic", "E003_lightgbm")


def split_assignments(ids: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return positional development/holdout assignment and five dev fold IDs."""
    if len(ids) != len(y) or len(np.unique(ids)) != len(ids) or set(y) != {0, 1}:
        raise ValueError("Invalid labelled population")
    # Stable source ordering; fold assignments remain aligned to input.
    order = np.argsort(ids, kind="stable")
    dev, hold = train_test_split(order, test_size=0.2, stratify=y[order], random_state=SEED)
    dev = dev[np.argsort(ids[dev], kind="stable")]
    folds = np.full(len(ids), -1, dtype=np.int8)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for k, (_, va) in enumerate(cv.split(dev, y[dev])):
        folds[dev[va]] = k
    if (folds[hold] != -1).any() or (folds[dev] < 0).any():
        raise ValueError("Invalid split assignment")
    return dev, folds


def freeze(root: Path, directory: Path, gate: Path, manifest: Path) -> dict:
    if sha256_file(gate) != APPROVED_GATE_HASH:
        raise ValueError("P1 gate differs from reviewed artifact; review required")
    evidence = json.loads(gate.read_text(encoding="utf-8"))
    if evidence["status"] != "CONDITIONAL_PASS_PENDING_REVIEW":
        raise ValueError("Unexpected P1 gate status")
    if evidence["terms_reviewed_operator_attestation"] is not True:
        raise ValueError("Terms attestation missing")
    verify_manifest(root, manifest)
    frame = scan(root, "application_train.csv").select("SK_ID_CURR", "TARGET").collect()
    if frame["SK_ID_CURR"].null_count() or frame["TARGET"].null_count():
        raise ValueError("Null IDs or labels")
    ids = frame["SK_ID_CURR"].to_numpy()
    y = frame["TARGET"].to_numpy()
    if len(ids) != 307511 or int(y.sum()) != 24825:
        raise ValueError("Unexpected labelled population")
    dev, folds = split_assignments(ids, y)
    assignments = pl.DataFrame({"SK_ID_CURR": ids, "fold": folds}).sort("SK_ID_CURR")
    fold_path = directory / "fold_assignments.parquet"
    split_path = directory / "split_manifest.parquet"
    hold_path = directory / "locked_holdout_ids.parquet"
    meta_path = directory / "freeze.json"
    paths = [fold_path, split_path, hold_path, meta_path]
    split = assignments.select(
        "SK_ID_CURR",
        pl.when(pl.col("fold") < 0).then(pl.lit("holdout"))
        .otherwise(pl.lit("development")).alias("partition"),
    )
    dev_folds = assignments.filter(pl.col("fold") >= 0)
    hold = assignments.filter(pl.col("fold") < 0).select("SK_ID_CURR")
    if any(p.exists() for p in paths):
        if not all(p.exists() for p in paths):
            raise ValueError("Partial freeze; inspect, do not overwrite")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for path, expected in zip(
            (fold_path, split_path, hold_path), (dev_folds, split, hold), strict=True,
        ):
            if not pl.read_parquet(path).equals(expected):
                raise ValueError(f"Frozen assignment mismatch: {path.name}")
            if sha256_file(path) != meta["hashes"][path.name]:
                raise ValueError(f"Frozen file hash changed: {path.name}")
        if (meta["version"] != VERSION or meta["data_version"] != EXPECTED_VERSION
                or meta["gate_sha256"] != APPROVED_GATE_HASH):
            raise ValueError("Frozen protocol mismatch")
        return meta
    directory.mkdir(parents=True, exist_ok=True)
    for path, data in zip(
        (fold_path, split_path, hold_path), (dev_folds, split, hold), strict=True,
    ):
        data.write_parquet(path)
    meta = {
        "version": VERSION, "data_version": EXPECTED_VERSION,
        "gate_sha256": APPROVED_GATE_HASH, "seed": SEED,
        "development_rows": int(len(dev)), "holdout_rows": hold.height,
        "development_positive": int(y[dev].sum()),
        "folds": [
            {"fold": k, "rows": int((folds == k).sum()),
             "positive": int(y[folds == k].sum())} for k in range(5)
        ],
        "hashes": {p.name: sha256_file(p) for p in (fold_path, split_path, hold_path)},
        "created_at": datetime.now(UTC).isoformat(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "scope": "within-labelled-distribution; not test-domain performance",
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid probability")
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
    }


def numeric_arrays(frame: pl.DataFrame, names: list[str]) -> np.ndarray:
    x = frame.select(names).to_numpy().astype(np.float32, copy=True)
    x[~np.isfinite(x)] = np.nan
    if "DAYS_EMPLOYED" in names:
        j = names.index("DAYS_EMPLOYED")
        x[x[:, j] == 365243, j] = np.nan
    return x


def logistic_design(
    a: np.ndarray, b: np.ndarray, cats_a: np.ndarray, cats_b: np.ndarray,
) -> tuple:
    # All learned parameters are estimated on the outer training fold.
    imp = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    scale = StandardScaler()
    na = scale.fit_transform(imp.fit_transform(a))
    nb = scale.transform(imp.transform(b))
    enc = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
    ca = enc.fit_transform(cats_a)
    cb = enc.transform(cats_b)
    return (
        hstack([csr_matrix(na), ca], format="csr"),
        hstack([csr_matrix(nb), cb], format="csr"),
    )


def categorical_arrays(frame: pl.DataFrame, names: list[str]) -> np.ndarray:
    # Prefix observed strings to avoid collision with the explicit missing token.
    return np.column_stack([
        np.asarray(["M:" if v is None else "V:" + str(v) for v in frame[c].to_list()])
        for c in names
    ])


def paired_slices(
    y: np.ndarray, predictions: dict, flags: dict[str, np.ndarray],
) -> list[dict]:
    rows = []
    for name, values in flags.items():
        for value in np.unique(values):
            mask = values == value
            n, pos = int(mask.sum()), int(y[mask].sum())
            for model, p in predictions.items():
                result = {
                    "model": model, "slice": name, "value": str(value),
                    "rows": n, "positive": pos,
                }
                if pos >= 20 and n - pos >= 20:
                    result.update(metrics(y[mask], p[mask]))
                else:
                    result["status"] = "INSUFFICIENT_CLASS_COUNTS"
                rows.append(result)
    return rows


def run_baselines(
    root: Path, freeze_dir: Path, run_dir: Path, cfg: dict, threads: int,
) -> dict:
    start = time.perf_counter()
    # Only dev rows are returned to the training routine.
    fold_frame = pl.read_parquet(freeze_dir / "fold_assignments.parquet")
    frame = scan(root, "application_train.csv").join(
        fold_frame.lazy(), on="SK_ID_CURR", how="inner",
    ).sort("SK_ID_CURR").collect(engine="streaming")
    if frame.height != fold_frame.height:
        raise ValueError("Development join changed row count")
    ids, y, folds = (frame[c].to_numpy() for c in ("SK_ID_CURR", "TARGET", "fold"))
    names = [c for c in frame.columns if c not in ("SK_ID_CURR", "TARGET", "fold")]
    if len(names) != 120:
        raise ValueError("Unexpected application feature count")
    numeric = [c for c in names if frame.schema[c].is_numeric()]
    categorical = [c for c in names if c not in numeric]
    base = numeric_arrays(frame, numeric)
    cats = categorical_arrays(frame, categorical)
    raw_cats = [frame[c].to_list() for c in categorical]
    source = history_flags(root, frame.select("SK_ID_CURR"))
    flags = {c: source[c].to_numpy() for c in source.columns}
    flags["EXT_SOURCE_1_missing"] = np.isnan(base[:, numeric.index("EXT_SOURCE_1")])
    flags["NAME_CONTRACT_TYPE"] = categorical_arrays(frame, ["NAME_CONTRACT_TYPE"])[:, 0]
    del source, frame
    oof = {name: np.full(len(y), np.nan) for name in MODELS}
    fold_results = []
    for k in range(5):
        tr, va = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        if not len(va) or not len(tr):
            raise ValueError("Empty training or validation fold")
        print(f"Risk CV fold {k + 1}/5", flush=True)
        t = time.perf_counter()
        dummy = DummyClassifier(strategy=cfg["dummy"]["strategy"])
        dummy.fit(np.zeros((len(tr), 1)), y[tr])
        oof[MODELS[0]][va] = dummy.predict_proba(np.zeros((len(va), 1)))[:, 1]
        fold_results.append({
            "model": MODELS[0], "fold": k, "rows": int(len(va)),
            "positive": int(y[va].sum()), "seconds": time.perf_counter() - t,
            **metrics(y[va], oof[MODELS[0]][va]),
        })
        t = time.perf_counter()
        xt, xv = logistic_design(base[tr], base[va], cats[tr], cats[va])
        params = {key: val for key, val in cfg["logistic_regression"].items() if key != "note"}
        model = LogisticRegression(**params, random_state=SEED)
        with threadpool_limits(limits=threads), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(xt, y[tr])
            oof[MODELS[1]][va] = model.predict_proba(xv)[:, 1]
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        fold_results.append({
            "model": MODELS[1], "fold": k, "rows": int(len(va)),
            "positive": int(y[va].sum()), "seconds": time.perf_counter() - t,
            "converged": converged, "iterations": int(model.n_iter_.max()),
            **metrics(y[va], oof[MODELS[1]][va]),
        })
        del xt, xv, model
        t = time.perf_counter()
        ct, cv = [], []
        for col in raw_cats:
            a, b = fold_encode(col, tr, va)
            a[a < 0], b[b < 0] = np.nan, np.nan
            ct.append(a)
            cv.append(b)
        xt = np.column_stack([base[tr], *ct])
        xv = np.column_stack([base[va], *cv])
        params = {key: val for key, val in cfg["lightgbm"].items() if key != "note"}
        params.update(n_jobs=threads, deterministic=True, force_col_wise=True)
        model = lgb.LGBMClassifier(**params)
        model.fit(xt, y[tr], categorical_feature=list(range(len(numeric), len(names))))
        oof[MODELS[2]][va] = model.predict_proba(xv)[:, 1]
        fold_results.append({
            "model": MODELS[2], "fold": k, "rows": int(len(va)),
            "positive": int(y[va].sum()), "seconds": time.perf_counter() - t,
            **metrics(y[va], oof[MODELS[2]][va]),
        })
        del xt, xv, model
    summary = []
    for name, p in oof.items():
        row = metrics(y, p)
        aucs = [r["roc_auc"] for r in fold_results if r["model"] == name]
        summary.append({
            "model": name, "rows": int(len(y)), "positive": int(y.sum()),
            "mean_fold_auc": float(np.mean(aucs)), "sd_fold_auc": float(np.std(aucs, ddof=1)),
            **row,
        })
    oof_path = run_dir / "oof.parquet"
    pl.DataFrame({"SK_ID_CURR": ids, "fold": folds, **oof}).write_parquet(oof_path)
    return {
        "feature_version": FEATURE_VERSION, "features": names,
        "feature_count": len(names), "numeric_count": len(numeric),
        "categorical_count": len(categorical), "summary": summary,
        "fold_results": fold_results, "subgroup_results": paired_slices(y, oof, flags),
        "oof_sha256": sha256_file(oof_path), "oof_path": str(oof_path),
        "elapsed_seconds": time.perf_counter() - start,
        "process_peak_rss_bytes": peak_rss_bytes(),
        "holdout_evaluated": False, "test_predictions_generated": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.local.yaml"))
    parser.add_argument("--gate", type=Path, default=Path("reports/audits/p1_final_gate.json"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    subprocess.run([sys.executable, "-m", "pytest", "-q"], check=True)
    subprocess.run([sys.executable, "-m", "ruff", "check", "src", "tests"], check=True)
    validation_path = Path("configs/validation.yaml")
    policy = yaml.safe_load(validation_path.read_text(encoding="utf-8"))["validation"]
    if (policy["version"] != VERSION or policy["status"] != "APPROVED_FOR_LOCAL_FREEZE"
            or policy["split_seed"] != SEED or policy["locked_holdout_fraction"] != 0.2
            or policy["cross_validation"]["n_splits"] != 5):
        raise ValueError("Validation configuration differs from approved design")
    cfg_path = Path("configs/model_baseline.yaml")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["models"]
    freeze_dir = Path("artifacts/validation")
    meta = freeze(args.data_dir, freeze_dir, args.gate, args.manifest)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = Path("artifacts/experiments") / f"P2-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    result = {
        "status": "BLOCKED", "run_id": run_id, "freeze": meta,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "config_sha256": sha256_file(cfg_path), "model_config": cfg, "threads": args.threads,
        "validation_config_sha256": sha256_file(validation_path),
        "versions": {"numpy": np.__version__, "polars": pl.__version__,
                     "sklearn": sklearn.__version__, "lightgbm": lgb.__version__},
    }
    try:
        result.update(run_baselines(args.data_dir, freeze_dir, run_dir, cfg, args.threads))
        result["status"] = "BASELINES_COMPLETE_PENDING_REVIEW"
    except Exception as exc:
        result["error"] = str(exc)
        raise
    finally:
        report = write_experiment_report(
            run_dir, Path("reports/audits/p2_baseline_summary.json"), result,
            "BASELINES_COMPLETE_PENDING_REVIEW",
        )
        print(f"P2 status: {result['status']}; report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
