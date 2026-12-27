"""P3C: compact-source, hierarchical, recent-window and eligibility experiments."""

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

from hcdr.adversarial_validation import fold_encode, history_flags
from hcdr.compute import preflight, training_config
from hcdr.data_audit import sha256_file
from hcdr.finish_p1 import peak_rss_bytes
from hcdr.relational_audit import scan
from hcdr.relational_features import BLOCKS, build_blocks
from hcdr.run_artifacts import write_experiment_report
from hcdr.run_p2 import categorical_arrays, metrics, numeric_arrays, paired_slices
from hcdr.run_p3a import ratio_features, verify_reference
from hcdr.temporal_features import extensions, relaxed_bureau

P3A_HASH = "9b83a3ec56f10e7ad113c62392b5218ae2e408174007cc29c440b55dfb739b55"
P3B_HASH = "d22c6b04b7244c450000710a039f9bb369e34077bb5f3fce3f540d99e0c80a23"
CONTROL = "E011_all_history"
GPU_CONTROL = "E011_gpu_control"
HIERARCHY = tuple(f"H_{b}" for b in ("BB", "POS", "CARD", "INST"))
WINDOWS = tuple(
    f"W_{b}_{w}" for b in ("BB", "POS", "CARD", "INST")
    for w in ((90, 365) if b == "INST" else (3, 12))
)
SPECS = {
    "E012_no_bb": tuple(b for b in BLOCKS if b != "BB"),
    "E013_core_four": ("BUR", "PREV", "POS", "INST"),
    "E014_hierarchy": BLOCKS + HIERARCHY,
    "E015_recent": BLOCKS + WINDOWS,
    "E016_combined": BLOCKS + HIERARCHY + WINDOWS,
    "E017_relaxed_bureau": ("R_BUR", "R_BB", "PREV", "POS", "CARD", "INST"),
}


def run(root: Path, freeze: Path, ref: dict, p2: dict, run_dir: Path,
        cfg: dict, device: str) -> dict:
    start = time.perf_counter()
    assignment = pl.read_parquet(freeze / "fold_assignments.parquet").sort("SK_ID_CURR")
    frame = scan(root, "application_train.csv").join(
        assignment.lazy(), on="SK_ID_CURR", how="inner",
    ).sort("SK_ID_CURR").collect(engine="streaming")
    if not frame.select("SK_ID_CURR", "fold").equals(assignment):
        raise ValueError("Development alignment changed")
    y, folds = (frame[c].to_numpy() for c in ("TARGET", "fold"))
    if len(y) != 246008 or int(y.sum()) != 19860:
        raise ValueError("Development population changed")
    stored = pl.read_parquet(ref["oof_path"]).sort("SK_ID_CURR")
    if not stored.select("SK_ID_CURR", "fold").equals(assignment):
        raise ValueError("P3B OOF alignment changed")
    p0 = stored[CONTROL].to_numpy()
    control = metrics(y, p0)
    expected = next(r for r in ref["summary"] if r["experiment"] == CONTROL)
    if any(abs(control[k] - expected[k]) > 1e-12 for k in control):
        raise ValueError("Control metrics failed replay")
    names = p2["features"]
    if set(frame.columns) - {"SK_ID_CURR", "TARGET", "fold"} != set(names):
        raise ValueError("Application schema changed")
    numeric = [c for c in names if frame.schema[c].is_numeric()]
    categorical = [c for c in names if c not in numeric]
    base = numeric_arrays(frame, numeric)
    ratios = ratio_features(base, numeric)
    if len(ratios) != 8 or len(names) != 120:
        raise ValueError("Application feature definition changed")
    cats = [frame[c].to_list() for c in categorical]
    spine = frame.select("SK_ID_CURR")
    hflags = history_flags(root, spine)
    flags = {c: hflags[c].to_numpy() for c in hflags.columns}
    flags["EXT_SOURCE_1_missing"] = np.isnan(base[:, numeric.index("EXT_SOURCE_1")])
    flags["NAME_CONTRACT_TYPE"] = categorical_arrays(frame, ["NAME_CONTRACT_TYPE"])[:, 0]
    del frame, hflags, stored

    tick = time.perf_counter()
    tables, profiles = build_blocks(root, spine)
    matrices = {}
    for block, table in tables.items():
        if not table["SK_ID_CURR"].equals(spine["SK_ID_CURR"]):
            raise ValueError("History block alignment changed")
        matrix = table.drop("SK_ID_CURR").to_numpy().astype(np.float32)
        if np.isinf(matrix).any():
            raise ValueError(f"Nonfinite history feature: {block}")
        matrices[block] = matrix
    del tables
    # Raw availability and eligible availability are different estimands.
    mapping = {"BUR": "has_bureau", "PREV": "has_previous", "POS": "has_pos",
               "CARD": "has_card", "INST": "has_installments"}
    for profile in profiles:
        block = profile["block"]
        eligible = matrices[block][:, -1] == 1
        if int(eligible.sum()) != profile["covered_applications"]:
            raise ValueError("Coverage mismatch")
        flags[f"eligible_{block}"] = eligible
        if block in mapping:
            raw = flags[mapping[block]] == 1
            if (eligible & ~raw).any():
                raise ValueError("Eligible history outside raw coverage")
            profile["raw_covered_applications"] = int(raw.sum())
            profile["lost_all_eligible_history"] = int((raw & ~eligible).sum())
        profile["missing_counts"] = {
            name: int(np.isnan(matrices[block][:, i]).sum())
            for i, name in enumerate(profile["features"])
        }
    original = {p["block"]: p for p in ref["block_profiles"]}
    for profile in profiles:
        previous = original[profile["block"]]
        for key in ("features", "eligible_rows", "covered_applications", "missing_counts"):
            if profile[key] != previous[key]:
                raise ValueError(f"Original feature profile changed: {profile['block']}/{key}")
    extra, extra_profiles = extensions(root, spine)
    for block, table in extra.items():
        if not table["SK_ID_CURR"].equals(spine["SK_ID_CURR"]):
            raise ValueError("Extension alignment changed")
        matrix = table.drop("SK_ID_CURR").to_numpy().astype(np.float32)
        if np.isinf(matrix).any():
            raise ValueError(f"Infinite extension: {block}")
        matrices[block] = matrix
    del extra
    for profile in extra_profiles:
        block = profile["block"]
        profile["missing_counts"] = {
            name: int(np.isnan(matrices[block][:, i]).sum())
            for i, name in enumerate(profile["features"])
        }
    profiles.extend(extra_profiles)
    sensitivity = []
    relaxed = relaxed_bureau(root, spine)
    for block, table in relaxed.items():
        if not table["SK_ID_CURR"].equals(spine["SK_ID_CURR"]):
            raise ValueError("Relaxed alignment changed")
        features = original[block]["features"]
        if table.drop("SK_ID_CURR").columns != features:
            raise ValueError("Relaxed feature schema changed")
        matrix = table.select(features).to_numpy().astype(np.float32)
        if np.isinf(matrix).any():
            raise ValueError("Infinite relaxed input")
        old = matrices[block]
        changed = ~np.isclose(old, matrix, rtol=0, atol=0, equal_nan=True)
        sensitivity.append({
            "block": block,
            "conservative_rows": original[block]["eligible_rows"],
            "relaxed_rows": int(table[f"{block}_ROWS"].sum()),
            "conservative_covered": int((old[:, -1] == 1).sum()),
            "relaxed_covered": int((matrix[:, -1] == 1).sum()),
            "lost_all_after_filter": int(((matrix[:, -1] == 1) & (old[:, -1] == 0)).sum()),
            "applications_any_feature_changed": int(changed.any(axis=1).sum()),
            "feature_changed_rows": {
                feature: int(changed[:, i].sum()) for i, feature in enumerate(features)
            },
        })
        matrices[f"R_{block}"] = matrix
    del relaxed
    build_seconds = time.perf_counter() - tick
    specs = {GPU_CONTROL: BLOCKS, **SPECS} if device == "gpu" else SPECS
    matched_name = GPU_CONTROL if device == "gpu" else CONTROL
    oof = {CONTROL: p0, **{name: np.full(y.size, np.nan) for name in specs}}
    rows = []
    for k in range(5):
        tr, va = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        ct, cv = [], []
        for col in cats:
            a, b = fold_encode(col, tr, va)
            a[a < 0], b[b < 0] = np.nan, np.nan
            ct.append(a)
            cv.append(b)
        xt = np.column_stack([base[tr], *ct, *[a[tr] for a in ratios.values()]])
        xv = np.column_stack([base[va], *cv, *[a[va] for a in ratios.values()]])
        baseline_fold = metrics(y[va], p0[va])
        for name, blocks in specs.items():
            tick = time.perf_counter()
            print(f"P3C fold {k + 1}/5: {name}", flush=True)
            train = np.column_stack([xt, *[matrices[b][tr] for b in blocks]])
            valid = np.column_stack([xv, *[matrices[b][va] for b in blocks]])
            model = lgb.LGBMClassifier(**cfg)
            model.fit(train, y[tr], categorical_feature=list(
                range(len(numeric), len(numeric) + len(categorical))
            ))
            if np.isfinite(oof[name][va]).any():
                raise ValueError("Repeated OOF assignment")
            oof[name][va] = model.predict_proba(valid)[:, 1]
            m = metrics(y[va], oof[name][va])
            matched_fold = metrics(y[va], oof[matched_name][va])
            rows.append({
                "experiment": name, "fold": k, "rows": int(len(va)),
                "positive": int(y[va].sum()), **m,
                "delta_auc": m["roc_auc"] - matched_fold["roc_auc"],
                "delta_auc_vs_cpu_E011": m["roc_auc"] - baseline_fold["roc_auc"],
                "seconds": time.perf_counter() - tick,
            })
            del train, valid, model
        del xt, xv
    matched = metrics(y, oof[matched_name])
    summary = []
    for name, blocks in specs.items():
        m = metrics(y, oof[name])
        part = [r for r in rows if r["experiment"] == name]
        summary.append({
            "experiment": name, "blocks": list(blocks),
            "features": 128 + sum(matrices[b].shape[1] for b in blocks),
            **m, "delta_vs_control": {k: m[k] - matched[k] for k in m},
            "delta_vs_cpu_E011": {k: m[k] - control[k] for k in m},
            "positive_auc_folds": sum(r["delta_auc"] > 0 for r in part),
            "mean_fold_auc": float(np.mean([r["roc_auc"] for r in part])),
            "sd_fold_auc": float(np.std([r["roc_auc"] for r in part], ddof=1)),
        })
    cpu_seconds = sum(r["seconds"] for r in ref["fold_results"]
                      if r["experiment"] == CONTROL)
    gpu_seconds = sum(r["seconds"] for r in rows if r["experiment"] == GPU_CONTROL)
    path = run_dir / "oof.parquet"
    pl.DataFrame({"SK_ID_CURR": spine["SK_ID_CURR"], "fold": folds, **oof}).write_parquet(path)
    return {
        "control_metrics_recomputed": matched, "cpu_control_metrics_recomputed": control,
        "matched_control": matched_name, "summary": summary,
        "backend_comparison": {
            "historical_cpu_E011_fold_seconds": cpu_seconds,
            "gpu_E011_fold_seconds": gpu_seconds if device == "gpu" else None,
            "observed_speedup": cpu_seconds / gpu_seconds if gpu_seconds else None,
            "scope": "historical CPU vs current GPU fold pipeline; not simultaneous benchmark",
        },
        "fold_results": rows, "block_profiles": profiles,
        "bureau_eligibility_sensitivity": sensitivity,
        "subgroup_results": paired_slices(y, oof, flags),
        "oof_path": str(path), "oof_sha256": sha256_file(path),
        "build_seconds": build_seconds, "elapsed_seconds": time.perf_counter() - start,
        "process_peak_rss_bytes": peak_rss_bytes(),
        "holdout_evaluated": False, "test_predictions_generated": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.local.yaml"))
    parser.add_argument("--p2", type=Path, default=Path("reports/audits/p2_baseline_summary.json"))
    parser.add_argument("--p3a", type=Path,
                        default=Path("reports/audits/p3a_application_summary.json"))
    parser.add_argument("--p3b", type=Path,
                        default=Path("reports/audits/p3b_relational_summary.json"))
    parser.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--gpu-platform-id", type=int, default=-1)
    parser.add_argument("--gpu-device-id", type=int, default=-1)
    parser.add_argument("--max-bin", type=int, default=255)
    args = parser.parse_args()
    out = Path("reports/audits/p3c_temporal_summary.json")
    cfg_args = (args.device, args.gpu_platform_id, args.gpu_device_id, args.max_bin)
    training_config({}, *cfg_args)
    gpu_info = (preflight(args.gpu_platform_id, args.gpu_device_id, args.max_bin)
                if args.device == "gpu" else None)
    subprocess.run([sys.executable, "-m", "pytest", "-q"], check=True)
    subprocess.run([sys.executable, "-m", "ruff", "check", "src", "tests"], check=True)
    freeze = Path("artifacts/validation")
    p2 = verify_reference(args.data_dir, args.manifest, args.p2, freeze)
    if sha256_file(args.p3a) != P3A_HASH:
        raise ValueError("P3A reference differs from reviewed artifact")
    ref = json.loads(args.p3a.read_text(encoding="utf-8"))
    if ref["freeze"] != p2["freeze"] or ref["reference_sha256"] != sha256_file(args.p2):
        raise ValueError("P3A lineage mismatch")
    if sha256_file(Path(ref["oof_path"])) != ref["oof_sha256"]:
        raise ValueError("P3A OOF hash changed")
    if sha256_file(Path("configs/model_baseline.yaml")) != ref["config_sha256"]:
        raise ValueError("Baseline config changed")
    versions = {"numpy": np.__version__, "polars": pl.__version__,
                "sklearn": sklearn.__version__, "lightgbm": lgb.__version__}
    if versions != ref["versions"]:
        raise ValueError("Baseline environment changed")
    if sha256_file(args.p3b) != P3B_HASH:
        raise ValueError("P3B reference differs from reviewed artifact")
    p3b = json.loads(args.p3b.read_text(encoding="utf-8"))
    if (p3b["freeze"] != ref["freeze"] or p3b["reference_sha256"] != P3A_HASH
            or p3b["model_config"] != ref["model_config"] or p3b["versions"] != versions
            or p3b["control_oof_sha256"] != ref["oof_sha256"]):
        raise ValueError("P3B lineage mismatch")
    if sha256_file(Path(p3b["oof_path"])) != p3b["oof_sha256"]:
        raise ValueError("P3B OOF hash changed")
    ref = p3b
    cfg = training_config(ref["model_config"], *cfg_args)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = Path("artifacts/experiments") / f"P3C-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    result = {
        "status": "BLOCKED", "run_id": run_id, "reference_sha256": P3B_HASH,
        "control": GPU_CONTROL if args.device == "gpu" else CONTROL,
        "freeze": ref["freeze"], "model_config": cfg,
        "reference_cpu_model_config": ref["model_config"],
        "device": args.device, "gpu_preflight": gpu_info,
        "versions": versions, "control_oof_sha256": ref["oof_sha256"],
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "track": "Conservative plus E017 isolated relaxed Bureau sensitivity",
    }
    try:
        result.update(run(args.data_dir, freeze, ref, p2, run_dir, cfg, args.device))
        result["status"] = "TEMPORAL_EXPERIMENTS_COMPLETE_PENDING_REVIEW"
    except Exception as exc:
        result["error"] = str(exc)
        raise
    finally:
        report = write_experiment_report(
            run_dir, out, result, "TEMPORAL_EXPERIMENTS_COMPLETE_PENDING_REVIEW",
        )
        print(f"P3C status: {result['status']}; report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
