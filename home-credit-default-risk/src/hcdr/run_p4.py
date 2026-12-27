"""P4 GPU-first model comparison on the frozen E015 representation."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import sklearn

from hcdr.adversarial_validation import fold_encode, history_flags
from hcdr.compute import preflight, training_config
from hcdr.data_audit import sha256_file
from hcdr.finish_p1 import peak_rss_bytes
from hcdr.relational_audit import scan
from hcdr.relational_features import BLOCKS, build_blocks
from hcdr.run_artifacts import write_experiment_report
from hcdr.run_p2 import categorical_arrays, metrics, numeric_arrays, paired_slices
from hcdr.run_p3a import ratio_features, verify_reference
from hcdr.run_p3c import P3A_HASH, P3B_HASH, WINDOWS
from hcdr.temporal_features import behavior_inputs, recent

P3C_HASH = "3dd250dd634d49f9d859d6e72a2ca19b9baeecda58e93b960960f91e6e947f5d"
CONTROL = "E015_recent"
IDS = {"catboost": "E018_catboost_gpu", "xgboost": "E019_xgboost_gpu",
       "lightgbm": "E020_lightgbm_gpu"}


def model_config(name: str, reference: dict, platform_id: int, device_id: int) -> dict:
    if name == "catboost":
        return {
            "iterations": 1200, "learning_rate": 0.03, "depth": 6,
            "loss_function": "Logloss", "task_type": "GPU", "devices": "0",
            "random_seed": 2026, "thread_count": 4, "verbose": False,
            "allow_writing_files": False, "gpu_ram_part": 0.75,
            "border_count": 128, "max_ctr_complexity": 1,
            "bootstrap_type": "Bernoulli", "subsample": 0.8,
            "l2_leaf_reg": 3.0,
        }
    if name == "xgboost":
        return {
            "n_estimators": 1200, "learning_rate": 0.03, "max_depth": 6,
            "objective": "binary:logistic", "tree_method": "hist", "device": "cuda:0",
            "max_bin": 255, "subsample": 0.8, "colsample_bytree": 0.8,
            "reg_lambda": 1.0, "random_state": 2026, "n_jobs": 4,
            "enable_categorical": True,
        }
    if name == "lightgbm":
        return training_config(reference, "gpu", platform_id, device_id, 255)
    raise ValueError(f"Unknown model: {name}")


def cuda_device(config: str) -> str:
    device = json.loads(config)["learner"]["generic_param"]["device"]
    if not device.startswith("cuda"):
        raise RuntimeError(f"XGBoost did not train on CUDA: {device}")
    return device


def fit_predict(name, cfg, xt, xv, y, cat_idx, cat_train, cat_valid):
    if name == "catboost":
        import pandas as pd
        from catboost import CatBoostClassifier

        a, b = pd.DataFrame(xt), pd.DataFrame(xv)
        # Keep actual category strings; CatBoost learns statistics on training fold.
        for j, idx in enumerate(cat_idx):
            a[idx] = cat_train[j]
            b[idx] = cat_valid[j]
        model = CatBoostClassifier(**cfg)
        model.fit(a, y, cat_features=cat_idx)
        p = model.predict_proba(b)[:, 1]
        info = {"requested_device": "GPU:0", "trees": int(model.tree_count_)}
    elif name == "xgboost":
        import xgboost as xgb

        types = ["c" if i in cat_idx else "q" for i in range(xt.shape[1])]
        model = xgb.XGBClassifier(**cfg, feature_types=types)
        model.fit(xt, y)
        device = cuda_device(model.get_booster().save_config())
        p = model.predict_proba(xv)[:, 1]
        info = {"reported_device": device, "trees": model.get_booster().num_boosted_rounds()}
    elif name == "lightgbm":
        model = lgb.LGBMClassifier(**cfg)
        model.fit(xt, y, categorical_feature=cat_idx)
        p = model.predict_proba(xv)[:, 1]
        device = "OpenCL GPU" if cfg.get("device_type") == "gpu" else "CPU"
        info = {"requested_device": device, "trees": int(model.n_estimators_)}
    else:
        raise ValueError(name)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid predictions")
    return p, info


def smoke(name: str, cfg: dict) -> dict:
    from importlib.metadata import version

    if name == "catboost":
        from catboost.utils import get_gpu_device_count

        if get_gpu_device_count() < 1:
            raise RuntimeError("CatBoost has no CUDA device")
    rng = np.random.default_rng(2026)
    x = rng.normal(size=(8192, 32)).astype(np.float32)
    x[:, -1] = rng.integers(0, 4, size=len(x))
    y = (x[:, 0] + x[:, 1] > 0).astype(np.int8)
    strings = np.asarray([f"V:{int(v)}" for v in x[:, -1]], dtype=object)
    short = dict(cfg)
    short["iterations" if name == "catboost" else "n_estimators"] = 10
    _, info = fit_predict(name, short, x, x[:64], y, [31], [strings], [strings[:64]])
    return {"version": version(name), **info}


def reference(path: Path, digest: str) -> dict:
    if sha256_file(path) != digest:
        raise ValueError(f"Reviewed report changed: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if sha256_file(Path(data["oof_path"])) != data["oof_sha256"]:
        raise ValueError(f"OOF artifact changed: {path}")
    return data


def verify_profile(profile, previous, matrix):
    actual = dict(profile)
    actual["missing_counts"] = {
        name: int(np.isnan(matrix[:, i]).sum())
        for i, name in enumerate(profile["features"])
    }
    for key in ("features", "eligible_rows", "covered_applications", "missing_counts"):
        if actual[key] != previous[key]:
            raise ValueError(f"Rebuilt feature profile changed: {profile['block']}/{key}")
    return actual



@dataclass
class E015Design:
    base: np.ndarray
    raw_categories: list[list]
    text_categories: list[np.ndarray]
    additional: np.ndarray
    fields: list[str]
    profiles: list[dict]
    eligible_history: dict[str, np.ndarray]
    build_seconds: float

    @property
    def category_indices(self) -> list[int]:
        start = self.base.shape[1]
        return list(range(start, start + len(self.raw_categories)))

    def encode(self, train: np.ndarray, apply: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        train_categories, apply_categories = [], []
        for col in self.raw_categories:
            a, b = fold_encode(col, train, apply)
            a[a < 0], b[b < 0] = np.nan, np.nan
            train_categories.append(a)
            apply_categories.append(b)
        return (
            np.column_stack([self.base[train], *train_categories, self.additional[train]]),
            np.column_stack([self.base[apply], *apply_categories, self.additional[apply]]),
        )


def build_e015(
    root: Path, frame: pl.DataFrame, names: list[str], reference_profiles: list[dict] | None = None,
) -> E015Design:
    """Build the same applicant-local features for development and inference."""
    if set(frame.columns) - {"SK_ID_CURR", "TARGET", "fold"} != set(names):
        raise ValueError("Application schema changed")
    numeric = [c for c in names if frame.schema[c].is_numeric()]
    categorical = [c for c in names if c not in numeric]
    base = numeric_arrays(frame, numeric)
    ratios = ratio_features(base, numeric)
    raw = [frame[c].to_list() for c in categorical]
    text = [np.asarray(["M:" if v is None else "V:" + str(v) for v in col],
                       dtype=object) for col in raw]
    spine = frame.select("SK_ID_CURR")
    tick = time.perf_counter()
    tables, profiles = build_blocks(root, spine)
    for name, entity, date, stream in behavior_inputs(root, spine):
        for width in ((90, 365) if name == "INST" else (3, 12)):
            prefix = f"W_{name}_{width}"
            tables[prefix], profile = recent(stream, spine, prefix, entity, date, width)
            profiles.append(profile)
    previous = {p["block"]: p for p in reference_profiles or []}
    matrices, verified, eligible = {}, [], {}
    for profile in profiles:
        block = profile["block"]
        table = tables.pop(block)
        if not table["SK_ID_CURR"].equals(spine["SK_ID_CURR"]):
            raise ValueError("Feature alignment changed")
        matrix = table.drop("SK_ID_CURR").to_numpy().astype(np.float32)
        if np.isinf(matrix).any():
            raise ValueError("Infinite feature")
        if reference_profiles is not None:
            profile = verify_profile(profile, previous[block], matrix)
        verified.append(profile)
        matrices[block] = matrix
        if block in BLOCKS:
            eligible[f"eligible_{block}"] = matrix[:, -1] == 1
    blocks = BLOCKS + WINDOWS
    by_block = {p["block"]: p["features"] for p in verified}
    fields = numeric + categorical + list(ratios) + [c for b in blocks for c in by_block[b]]
    if len(fields) != 289 or len(set(fields)) != 289:
        raise ValueError("E015 schema mismatch")
    additional = np.column_stack([*ratios.values(), *[matrices[b] for b in blocks]])
    return E015Design(
        base, raw, text, additional, fields, verified, eligible, time.perf_counter() - tick,
    )


def run(root, freeze, p2, p3c, configs, run_dir):
    start = time.perf_counter()
    assignments = pl.read_parquet(freeze / "fold_assignments.parquet").sort("SK_ID_CURR")
    frame = scan(root, "application_train.csv").join(
        assignments.lazy(), on="SK_ID_CURR", how="inner",
    ).sort("SK_ID_CURR").collect(engine="streaming")
    if not frame.select("SK_ID_CURR", "fold").equals(assignments):
        raise ValueError("Development alignment changed")
    y, folds = (frame[c].to_numpy() for c in ("TARGET", "fold"))
    if len(y) != 246008 or int(y.sum()) != 19860:
        raise ValueError("Development population changed")
    stored = pl.read_parquet(p3c["oof_path"]).sort("SK_ID_CURR")
    if not stored.select("SK_ID_CURR", "fold").equals(assignments):
        raise ValueError("Reference OOF alignment changed")
    p0 = stored[CONTROL].to_numpy()
    control = metrics(y, p0)
    expected = next(r for r in p3c["summary"] if r["experiment"] == CONTROL)
    if any(abs(control[k] - expected[k]) > 1e-12 for k in control):
        raise ValueError("E015 metrics failed replay")
    if tuple(expected["blocks"]) != BLOCKS + WINDOWS:
        raise ValueError("E015 block contract changed")
    design = build_e015(root, frame, p2["features"], p3c["block_profiles"])
    spine = frame.select("SK_ID_CURR")
    source = history_flags(root, spine)
    flags = {c: source[c].to_numpy() for c in source.columns}
    flags["EXT_SOURCE_1_missing"] = np.isnan(design.base[:, design.fields.index("EXT_SOURCE_1")])
    flags["NAME_CONTRACT_TYPE"] = categorical_arrays(frame, ["NAME_CONTRACT_TYPE"])[:, 0]
    flags.update(design.eligible_history)
    del frame, source, stored
    cat_idx = design.category_indices
    oof = {CONTROL: p0, **{IDS[name]: np.full(y.size, np.nan) for name in configs}}
    rows = []
    for k in range(5):
        tr, va = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        xt, xv = design.encode(tr, va)
        baseline = metrics(y[va], p0[va])
        for name, cfg in configs.items():
            tick = time.perf_counter()
            experiment = IDS[name]
            print(f"P4 GPU fold {k + 1}/5: {experiment}", flush=True)
            pred, info = fit_predict(
                name, cfg, xt, xv, y[tr], cat_idx,
                [v[tr] for v in design.text_categories], [v[va] for v in design.text_categories],
            )
            if np.isfinite(oof[experiment][va]).any():
                raise ValueError("Repeated OOF assignment")
            oof[experiment][va] = pred
            m = metrics(y[va], pred)
            rows.append({
                "experiment": experiment, "fold": k, "rows": int(len(va)),
                "positive": int(y[va].sum()), **m,
                "delta_auc": m["roc_auc"] - baseline["roc_auc"],
                "seconds": time.perf_counter() - tick, **info,
            })
        del xt, xv
    summary = []
    for name in configs:
        exp = IDS[name]
        m = metrics(y, oof[exp])
        part = [r for r in rows if r["experiment"] == exp]
        summary.append({
            "experiment": exp, "features": 289, **m,
            "delta_vs_E015": {k: m[k] - control[k] for k in m},
            "positive_auc_folds": sum(r["delta_auc"] > 0 for r in part),
            "mean_fold_auc": float(np.mean([r["roc_auc"] for r in part])),
            "sd_fold_auc": float(np.std([r["roc_auc"] for r in part], ddof=1)),
            "fold_seconds": sum(r["seconds"] for r in part),
        })
    path = run_dir / "oof.parquet"
    pl.DataFrame({"SK_ID_CURR": spine["SK_ID_CURR"], "fold": folds, **oof}).write_parquet(path)
    historical_seconds = sum(r["seconds"] for r in p3c["fold_results"]
                             if r["experiment"] == CONTROL)
    return {
        "control_metrics_recomputed": control, "summary": summary, "fold_results": rows,
        "historical_cpu_E015_fold_seconds": historical_seconds,
        "features": design.fields, "block_profiles": design.profiles,
        "subgroup_results": paired_slices(y, oof, flags),
        "oof_path": str(path), "oof_sha256": sha256_file(path),
        "build_seconds": design.build_seconds, "elapsed_seconds": time.perf_counter() - start,
        "process_peak_rss_bytes": peak_rss_bytes(),
        "holdout_evaluated": False, "test_predictions_generated": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=tuple(IDS),
                        default=["catboost", "xgboost"])
    parser.add_argument("--gpu-platform-id", type=int, default=-1)
    parser.add_argument("--gpu-device-id", type=int, default=-1)
    parser.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models):
        parser.error("Duplicate model")
    audit = Path("reports/audits")
    p3c = json.loads((audit / "p3c_temporal_summary.json").read_text(encoding="utf-8"))
    if sha256_file(audit / "p3c_temporal_summary.json") != P3C_HASH:
        raise ValueError("P3C reference differs from reviewed CPU run")
    configs = {name: model_config(name, p3c["model_config"],
                                  args.gpu_platform_id, args.gpu_device_id)
               for name in args.models}
    gpu = {}
    for name, cfg in configs.items():
        print(f"GPU preflight: {name}", flush=True)
        if name == "lightgbm":
            preflight(args.gpu_platform_id, args.gpu_device_id, 255)
        gpu[name] = smoke(name, cfg)
        print(gpu[name], flush=True)
    if args.probe_only:
        return 0
    try:
        hardware = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"], text=True,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        hardware = None
    # Optional dependencies must not change the original baseline environment.
    versions = {"numpy": np.__version__, "polars": pl.__version__,
                "sklearn": sklearn.__version__, "lightgbm": lgb.__version__}
    if versions != p3c["versions"]:
        raise ValueError("Core environment changed; inspect before continuing")
    subprocess.run([sys.executable, "-m", "pytest", "-q"], check=True)
    subprocess.run([sys.executable, "-m", "ruff", "check", "src", "tests"], check=True)
    root, freeze = Path("data/raw/original"), Path("artifacts/validation")
    p2 = verify_reference(root, Path("data/manifest.local.yaml"),
                          audit / "p2_baseline_summary.json", freeze)
    p3a = reference(audit / "p3a_application_summary.json", P3A_HASH)
    p3b = reference(audit / "p3b_relational_summary.json", P3B_HASH)
    p3c = reference(audit / "p3c_temporal_summary.json", P3C_HASH)
    if not all(r["freeze"] == p2["freeze"] for r in (p3a, p3b, p3c)):
        raise ValueError("Frozen lineage mismatch")
    if (p3c["reference_sha256"] != P3B_HASH
            or p3c["control_oof_sha256"] != p3b["oof_sha256"]):
        raise ValueError("P3C reference mismatch")
    if sha256_file(Path("configs/model_baseline.yaml")) != p2["config_sha256"]:
        raise ValueError("Original model config changed")
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = Path("artifacts/experiments") / f"P4-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    out = audit / ("p4_gpu_summary.json" if args.models == ["catboost", "xgboost"]
                   else "p4_gpu_" + "_".join(args.models) + "_summary.json")
    result = {
        "status": "BLOCKED", "run_id": run_id, "reference_sha256": P3C_HASH,
        "control": CONTROL, "freeze": p2["freeze"], "versions": versions,
        "gpu_preflight": gpu, "nvidia_smi_snapshot": hardware,
        "model_configs": configs, "control_oof_sha256": p3c["oof_sha256"],
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "track": "Conservative Relative-time; fixed E015 features",
    }
    try:
        result.update(run(root, freeze, p2, p3c, configs, run_dir))
        result["status"] = "GPU_MODEL_EXPERIMENTS_COMPLETE_PENDING_REVIEW"
    except Exception as exc:
        result["error"] = str(exc)
        raise
    finally:
        report = write_experiment_report(
            run_dir, out, result, "GPU_MODEL_EXPERIMENTS_COMPLETE_PENDING_REVIEW",
        )
        print(f"P4 status: {result['status']}; report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
