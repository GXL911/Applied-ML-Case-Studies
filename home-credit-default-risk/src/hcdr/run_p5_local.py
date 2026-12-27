"""Prepare and evaluate one frozen P5 holdout comparison."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl
import yaml
from sklearn.metrics import roc_auc_score

from hcdr.data_audit import sha256_file
from hcdr.relational_audit import scan
from hcdr.run_artifacts import publish_once
from hcdr.run_p2 import metrics
from hcdr.run_p3a import verify_reference
from hcdr.run_p4 import CONTROL, P3C_HASH, build_e015, fit_predict, reference, smoke
from hcdr.run_p4_1 import delong_auc_difference
from hcdr.run_p4_final import REVIEWED_P4_1_SHA256

PROTOCOL = Path("configs/p5_holdout.yaml")
DATA = Path("data/raw/original")
AUDIT = Path("reports/audits")
FREEZE = Path("artifacts/validation")
ACCESS = FREEZE / "p5_holdout_access.json"
COMPONENT = "E018_catboost_gpu"
CHALLENGER = "E015_E018_equal_weight"
ID = "SK_ID_CURR"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, result: dict) -> None:
    if not publish_once(path, json.dumps(result, indent=2, allow_nan=False)):
        raise FileExistsError(f"Output already exists: {path}")


def read_protocol() -> tuple[dict, str]:
    protocol = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))
    if (
        protocol["baseline"] != CONTROL
        or protocol["component"] != COMPONENT
        or protocol["component_weight"] != 0.5
        or protocol["promotion_rule"] != "paired_auc_bootstrap_95_lower_gt_zero"
    ):
        raise ValueError("Unexpected P5 candidate or decision rule")
    return protocol, sha256_file(PROTOCOL)


def frozen_ids(freeze: dict) -> tuple[pl.DataFrame, pl.DataFrame]:
    paths = [FREEZE / name for name in ("fold_assignments.parquet", "locked_holdout_ids.parquet")]
    for path in paths:
        if sha256_file(path) != freeze["hashes"][path.name]:
            raise ValueError(f"Frozen partition has changed: {path}")
    dev, holdout = (pl.read_parquet(p).select(ID).sort(ID) for p in paths)
    combined = pl.concat([dev, holdout])[ID]
    if (
        dev.height != freeze["development_rows"]
        or holdout.height != freeze["holdout_rows"]
        or combined.null_count()
        or combined.n_unique() != combined.len()
    ):
        raise ValueError("Invalid or overlapping development and holdout IDs")
    return dev, holdout


def labels_for(ids: pl.DataFrame) -> np.ndarray:
    rows = (
        scan(DATA, "application_train.csv")
        .join(ids.lazy(), on=ID, how="semi")
        .select(ID, "TARGET")
        .sort(ID)
        .collect(engine="streaming")
    )
    if not rows.select(ID).equals(ids) or set(rows["TARGET"].unique().to_list()) != {0, 1}:
        raise ValueError("Labels do not match the specified partition")
    return rows["TARGET"].to_numpy()


def prepare() -> Path:
    protocol, protocol_hash = read_protocol()
    p4_final_path = Path(protocol["p4_final_report"])
    if sha256_file(p4_final_path) != protocol["p4_final_sha256"]:
        raise ValueError("P4 final report differs from preregistered evidence")
    final = read_json(p4_final_path)
    if final["inputs"]["p4_1_sha256"] != REVIEWED_P4_1_SHA256:
        raise ValueError("P4 final report lacks the reviewed P4.1 source")
    if (
        final["final_decision"]["champion"] != CONTROL
        or final["final_decision"]["locked_holdout_opened"]
        or not any(
            row["candidate"] == COMPONENT and row["candidate_weight"] == 0.5
            for row in final["p4_3"]["p5_screen_candidates"]
        )
    ):
        raise ValueError("P4 final report does not support the frozen comparison")

    p2 = verify_reference(
        DATA, Path("data/manifest.local.yaml"), AUDIT / "p2_baseline_summary.json", FREEZE,
    )
    p3c = reference(AUDIT / "p3c_temporal_summary.json", P3C_HASH)
    p4_1_path = Path(final["inputs"]["p4_1_json"].replace("\\", "/"))
    if sha256_file(p4_1_path) != REVIEWED_P4_1_SHA256:
        raise ValueError("P4.1 report differs from the reviewed artifact")
    p4_1 = read_json(p4_1_path)
    p4 = reference(
        Path(p4_1["inputs"]["p4_catxgb_summary"].replace("\\", "/")),
        p4_1["inputs"]["p4_catxgb_summary_sha256"],
    )
    if not p2["freeze"] == p3c["freeze"] == p4["freeze"]:
        raise ValueError("P5 input reports use different partitions")
    versions = {
        name: version("scikit-learn" if name == "sklearn" else name)
        for name in (*p3c["versions"], "catboost")
    }
    if any(versions[name] != value for name, value in p3c["versions"].items()):
        raise ValueError("Core environment differs from the historical reference")
    if versions["catboost"] != p4["gpu_preflight"]["catboost"]["version"]:
        raise ValueError("CatBoost version differs from E018")

    dev, holdout = frozen_ids(p2["freeze"])
    frame = scan(DATA, "application_train.csv").select(ID, *p2["features"]).sort(ID).collect(
        engine="streaming",
    )
    if not frame.select(ID).equals(pl.concat([dev, holdout]).sort(ID)):
        raise ValueError("Application rows differ from frozen dev and holdout")
    config = {"lightgbm": p3c["model_config"], "catboost": p4["model_configs"]["catboost"]}
    print("P5 GPU preflight for E018", flush=True)
    gpu = smoke("catboost", config["catboost"])
    print("P5 building E015 features for frozen applications", flush=True)
    design = build_e015(DATA, frame, p2["features"])
    if design.fields != p4["features"]:
        raise ValueError("P5 features differ from the P4 ordering")
    train = np.flatnonzero(frame[ID].is_in(dev[ID].implode()).to_numpy())
    apply = np.flatnonzero(frame[ID].is_in(holdout[ID].implode()).to_numpy())
    y_dev = labels_for(dev)
    if int(y_dev.sum()) != p2["freeze"]["development_positive"]:
        raise ValueError("Development positive count changed")
    xt, xv = design.encode(train, apply)
    native_train = [col[train] for col in design.text_categories]
    native_apply = [col[apply] for col in design.text_categories]
    predictions, model_info = {}, {}
    for name, experiment in (("lightgbm", CONTROL), ("catboost", COMPONENT)):
        print(f"P5 fitting {experiment} on {len(train):,} development rows", flush=True)
        raw, model_info[name] = fit_predict(
            name, config[name], xt, xv, y_dev, design.category_indices, native_train, native_apply,
        )
        predictions[experiment] = raw.astype(np.float64)
    print("P5 committing predictions before holdout evaluation", flush=True)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    out = Path("artifacts/experiments") / f"P5-{run_id}"
    out.mkdir(parents=True, exist_ok=False)
    path = out / "holdout_predictions.parquet"
    pl.DataFrame({ID: holdout[ID], **predictions}).write_parquet(path)
    manifest = yaml.safe_load(Path("data/manifest.local.yaml").read_text(encoding="utf-8"))
    source_hash = next(
        x["sha256"] for x in manifest["files"] if x["name"] == "application_train.csv"
    )
    prepared = out / "prepared.json"
    save_json(prepared, {
        "status": "HOLDOUT_PREDICTIONS_FROZEN",
        "run_id": run_id,
        "protocol_sha256": protocol_hash,
        "p4_final_sha256": protocol["p4_final_sha256"],
        "application_train_sha256": source_hash,
        "freeze_sha256": sha256_file(FREEZE / "freeze.json"),
        "predictions_sha256": sha256_file(path),
        "development_rows": len(train),
        "holdout_rows": len(apply),
        "features": design.fields,
        "config": config,
        "versions": versions,
        "polars_threads": pl.thread_pool_size(),
        "gpu_preflight": gpu,
        "model_info": model_info,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "implementation_sha256": {
            str(f): sha256_file(f) for f in (
                Path(__file__), Path("src/hcdr/run_p4.py"), Path("src/hcdr/relational_features.py"),
                Path("src/hcdr/temporal_features.py"), Path("src/hcdr/run_p3a.py"),
                Path("src/hcdr/run_p2.py"), Path("src/hcdr/adversarial_validation.py"),
                Path("src/hcdr/relational_audit.py"),
            )
        },
    })
    print(prepared, flush=True)
    return prepared


def auc_intervals(y: np.ndarray, baseline: np.ndarray, blend: np.ndarray, protocol: dict) -> dict:
    groups = [np.flatnonzero(y == label) for label in (0, 1)]
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    samples = np.empty((protocol["bootstrap_replicates"], 3))
    for i in range(len(samples)):
        indices = np.concatenate([rng.choice(g, g.size, replace=True) for g in groups])
        a = roc_auc_score(y[indices], baseline[indices])
        b = roc_auc_score(y[indices], blend[indices])
        samples[i] = a, b, b - a
    intervals = np.quantile(samples, [0.025, 0.975], axis=0).T.tolist()
    return dict(zip(("baseline", "blend", "delta"), intervals, strict=True))


def evaluate(prepared: Path) -> Path:
    protocol, protocol_hash = read_protocol()
    metadata = read_json(prepared)
    if metadata["status"] != "HOLDOUT_PREDICTIONS_FROZEN" or metadata[
        "protocol_sha256"
    ] != protocol_hash:
        raise ValueError("Predictions were not prepared with the current frozen protocol")
    if sha256_file(FREEZE / "freeze.json") != metadata["freeze_sha256"]:
        raise ValueError("Frozen validation metadata changed")
    _, holdout = frozen_ids(read_json(FREEZE / "freeze.json"))
    path = prepared.parent / "holdout_predictions.parquet"
    if sha256_file(path) != metadata["predictions_sha256"]:
        raise ValueError("Prepared predictions changed")
    if sha256_file(DATA / "application_train.csv") != metadata["application_train_sha256"]:
        raise ValueError("Application file differs from preparation")
    predictions = pl.read_parquet(path)
    if (
        predictions.columns != [ID, CONTROL, COMPONENT]
        or not predictions.select(ID).equals(holdout)
    ):
        raise ValueError("Prepared predictions do not match the locked holdout IDs")
    baseline, component = (predictions[c].to_numpy() for c in (CONTROL, COMPONENT))
    for probability in (baseline, component):
        if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
            raise ValueError("Invalid prepared probabilities")
    blend = (baseline + component) / 2
    report = AUDIT / f"p5_holdout_summary_{metadata['run_id']}.json"
    receipt = {
        "prepared_sha256": sha256_file(prepared),
        "protocol_sha256": protocol_hash,
        "run_id": metadata["run_id"],
    }
    if ACCESS.exists():
        if read_json(ACCESS) != receipt:
            raise ValueError("Locked holdout already reserved for a different frozen comparison")
        if report.is_file():
            print(f"P5 holdout evaluation already recorded: {report}", flush=True)
            return report
        raise ValueError("Locked holdout access is recorded; aggregate report is unavailable")
    lock = {
        "run_id": metadata["run_id"],
        "prediction_sha256": metadata["predictions_sha256"],
        "protocol_sha256": protocol_hash,
        "implementation": "run_p5_local",
    }
    if not publish_once(FREEZE / "p5_holdout_consumed.json", json.dumps(lock, indent=2)):
        raise ValueError("Locked holdout already consumed in this checkout")
    if not publish_once(ACCESS, json.dumps(receipt, indent=2)):
        raise ValueError("Locked holdout access marker already exists")
    print("P5 evaluating the frozen pair on the locked holdout", flush=True)
    y = labels_for(holdout)
    a, b = metrics(y, baseline), metrics(y, blend)
    intervals = auc_intervals(y, baseline, blend, protocol)
    paired_delong = delong_auc_difference(y, baseline, blend)
    paired_delong["method"] = "paired DeLong; asymptotic; conditional on fixed holdout scores"
    result = {
        "status": "LOCKED_HOLDOUT_EVALUATED",
        **receipt,
        "holdout_rows": int(y.size),
        "holdout_positive": int(y.sum()),
        "baseline": {"experiment": CONTROL, "metrics": a},
        "challenger": {"experiment": CHALLENGER, "metrics": b},
        "delta_vs_baseline": {key: b[key] - a[key] for key in a},
        "auc_bootstrap_95": intervals,
        "bootstrap_replicates": protocol["bootstrap_replicates"],
        "bootstrap_seed": protocol["bootstrap_seed"],
        "delong": paired_delong,
        "selected": CHALLENGER if intervals["delta"][0] > 0 else CONTROL,
        "decision_rule": protocol["promotion_rule"],
        "predictions_sha256": metadata["predictions_sha256"],
        "scope": "locked holdout from labelled distribution; fixed paired comparison",
    }
    if not publish_once(report, json.dumps(result, indent=2, allow_nan=False)):
        if read_json(report) != result:
            raise ValueError(f"Existing holdout report differs: {report}")
    print(f"P5 holdout results: {report}", flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--evaluate", type=Path, metavar="PREPARED_JSON")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        evaluate(args.evaluate)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
