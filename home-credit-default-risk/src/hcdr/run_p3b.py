"""P3B: independent history blocks and their union on the E004A control."""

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
from hcdr.data_audit import sha256_file
from hcdr.finish_p1 import peak_rss_bytes
from hcdr.relational_audit import scan
from hcdr.relational_features import BLOCKS, build_blocks
from hcdr.run_artifacts import write_experiment_report
from hcdr.run_p2 import categorical_arrays, metrics, numeric_arrays, paired_slices
from hcdr.run_p3a import ratio_features, verify_reference

P3A_HASH = "9b83a3ec56f10e7ad113c62392b5218ae2e408174007cc29c440b55dfb739b55"
CONTROL = "E004A_ratios"
SPECS = {
    "E005_bureau": ("BUR",),
    "E006_bureau_balance": ("BB",),
    "E007_previous": ("PREV",),
    "E008_pos": ("POS",),
    "E009_card": ("CARD",),
    "E010_installments": ("INST",),
    "E011_all_history": BLOCKS,
}


def run(root: Path, freeze: Path, ref: dict, p2: dict, run_dir: Path) -> dict:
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
        raise ValueError("P3A OOF alignment changed")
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
    if list(ratios) != expected["added"]:
        raise ValueError("Control feature definition changed")
    cats = [frame[c].to_list() for c in categorical]
    spine = frame.select("SK_ID_CURR")
    hflags = history_flags(root, spine)
    flags = {c: hflags[c].to_numpy() for c in hflags.columns}
    flags["EXT_SOURCE_1_missing"] = np.isnan(base[:, numeric.index("EXT_SOURCE_1")])
    flags["NAME_CONTRACT_TYPE"] = categorical_arrays(frame, ["NAME_CONTRACT_TYPE"])[:, 0]
    del frame, hflags, stored

    tick = time.perf_counter()
    tables, profiles = build_blocks(root, spine)
    build_seconds = time.perf_counter() - tick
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
    oof = {CONTROL: p0, **{name: np.full(y.size, np.nan) for name in SPECS}}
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
        for name, blocks in SPECS.items():
            tick = time.perf_counter()
            print(f"P3B fold {k + 1}/5: {name}", flush=True)
            train = np.column_stack([xt, *[matrices[b][tr] for b in blocks]])
            valid = np.column_stack([xv, *[matrices[b][va] for b in blocks]])
            model = lgb.LGBMClassifier(**ref["model_config"])
            model.fit(train, y[tr], categorical_feature=list(
                range(len(numeric), len(numeric) + len(categorical))
            ))
            if np.isfinite(oof[name][va]).any():
                raise ValueError("Repeated OOF assignment")
            oof[name][va] = model.predict_proba(valid)[:, 1]
            m = metrics(y[va], oof[name][va])
            rows.append({
                "experiment": name, "fold": k, "rows": int(len(va)),
                "positive": int(y[va].sum()), **m,
                "delta_auc": m["roc_auc"] - baseline_fold["roc_auc"],
                "seconds": time.perf_counter() - tick,
            })
            del train, valid, model
        del xt, xv
    summary = []
    for name, blocks in SPECS.items():
        m = metrics(y, oof[name])
        part = [r for r in rows if r["experiment"] == name]
        summary.append({
            "experiment": name, "blocks": list(blocks),
            "features": 128 + sum(matrices[b].shape[1] for b in blocks),
            **m, "delta_vs_E004A": {k: m[k] - control[k] for k in m},
            "positive_auc_folds": sum(r["delta_auc"] > 0 for r in part),
            "mean_fold_auc": float(np.mean([r["roc_auc"] for r in part])),
            "sd_fold_auc": float(np.std([r["roc_auc"] for r in part], ddof=1)),
        })
    path = run_dir / "oof.parquet"
    pl.DataFrame({"SK_ID_CURR": spine["SK_ID_CURR"], "fold": folds, **oof}).write_parquet(path)
    return {
        "control_metrics_recomputed": control, "summary": summary,
        "fold_results": rows, "block_profiles": profiles,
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
    args = parser.parse_args()
    out = Path("reports/audits/p3b_relational_summary.json")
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
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = Path("artifacts/experiments") / f"P3B-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    result = {
        "status": "BLOCKED", "run_id": run_id, "reference_sha256": P3A_HASH,
        "control": CONTROL, "freeze": ref["freeze"], "model_config": ref["model_config"],
        "versions": versions, "control_oof_sha256": ref["oof_sha256"],
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "track": "Conservative Relative-time; not certified production PIT",
    }
    try:
        result.update(run(args.data_dir, freeze, ref, p2, run_dir))
        result["status"] = "RELATIONAL_EXPERIMENTS_COMPLETE_PENDING_REVIEW"
    except Exception as exc:
        result["error"] = str(exc)
        raise
    finally:
        report = write_experiment_report(
            run_dir, out, result, "RELATIONAL_EXPERIMENTS_COMPLETE_PENDING_REVIEW",
        )
        print(f"P3B status: {result['status']}; report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
