"""Test Phil's local-label idea on E030 with outer- and inner-fold isolation."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import version
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KDTree

from hcdr.adversarial_validation import fold_encode
from hcdr.data_audit import sha256_file
from hcdr.relational_audit import scan
from hcdr.run_artifacts import publish_once
from hcdr.run_bottlenecks import ACTIVE_FIELDS, BB_FLAG, RECENCY_ID, RECENCY_SHA
from hcdr.run_domain_sensitivity import BLEND, EXT, FULL, FULL_MANIFEST_SHA, PRODUCT, assign_cells
from hcdr.run_domain_sensitivity import evaluate as stress_evaluate
from hcdr.run_installment_recency import (
    AUDIT,
    DATA,
    FREEZE,
    MANIFEST,
    ORDERED,
    RUNS,
    checkpoint_path,
    publish_parquet,
    read_checkpoint,
    read_metadata,
)
from hcdr.run_p3a import verify_reference
from hcdr.run_p4 import E015Design, fit_predict, reference
from hcdr.run_p4_1 import delong_auc_difference, holm_adjust
from hcdr.run_p6 import ID, TARGET, read_json
from hcdr.run_p6_approval import ARM as CONTROL
from hcdr.run_p6_approval import DEVELOPMENT, DEVELOPMENT_SHA, NEW_FIELDS
from hcdr.run_previous_approval import PRODUCT as PREVIOUS_PRODUCT

COORDS = ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "APP_CREDIT_ANNUITY")
FIELDS = ("KNN_RADIUS_500", "KNN_RISK_500")
ARMS = ("E033_neighbor_radius", "E034_neighbor_risk")
K = 500
PROTOCOL = Path("docs/NEIGHBOR_RISK_EXPERIMENT.md")


def reference_coordinates(train: np.ndarray, apply: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    left, right = [], []
    for a, b in zip(train.T, apply.T, strict=True):
        ranked = np.sort(a)
        scale = 2 * len(ranked)
        left.append(
            (np.searchsorted(ranked, a, "left") + np.searchsorted(ranked, a, "right")) / scale
        )
        right.append(
            (np.searchsorted(ranked, b, "left") + np.searchsorted(ranked, b, "right")) / scale
        )
    return np.column_stack(left), np.column_stack(right)


def neighbor_features(
    x: np.ndarray, y: np.ndarray, ref: np.ndarray, query: np.ndarray, k: int = K
) -> np.ndarray:
    if np.intersect1d(ref, query).size:
        raise ValueError("Reference and query applications overlap")
    observed = np.isfinite(x[:, :3])
    mask = observed @ np.array([1, 2, 4])
    ratio = np.isfinite(x[:, 3]) & (x[:, 3] > 0)
    out = np.full((len(query), 2), np.nan, dtype=np.float32)
    for code in range(1, 8):
        train_rows = ref[(mask[ref] == code) & ratio[ref]]
        apply_rows = np.flatnonzero((mask[query] == code) & ratio[query])
        if train_rows.size < k or not apply_rows.size:
            continue
        cols = [j for j in range(3) if code & (1 << j)] + [3]
        a, b = reference_coordinates(
            x[np.ix_(train_rows, cols)], x[np.ix_(query[apply_rows], cols)]
        )
        index = KDTree(a, leaf_size=40)
        risk = y[train_rows]
        for start in range(0, len(b), 2048):
            batch = slice(start, start + 2048)
            dist, indices = index.query(b[batch], k=k)
            out[apply_rows[batch], 0] = dist[:, -1]
            out[apply_rows[batch], 1] = risk[indices].mean(axis=1)
    return out


def nested_neighbors(
    x: np.ndarray, y: np.ndarray, folds: np.ndarray, outer: int, k: int = K
) -> np.ndarray:
    out = np.full((len(x), 2), np.nan, dtype=np.float32)
    for current in np.unique(folds):
        take = np.flatnonzero(folds == current)
        ref = np.flatnonzero((folds != current) & (folds != outer))
        out[take] = neighbor_features(x, y, ref, take, k)
    return out


def run_fold(fold: int, *, directory: Path, manifest: dict, digest: str, y: np.ndarray) -> None:
    arms = [
        (i, arm)
        for i, arm in enumerate(ARMS, 1)
        if not checkpoint_path(directory, arm, fold).exists()
    ]
    if not arms:
        return
    fields = manifest["base_fields"]
    end, cat_end = manifest["numeric_end"], manifest["categorical_end"]
    frame = pl.read_parquet(manifest["paths"]["base"], columns=[ID, "fold", *fields])
    active = pl.read_parquet(manifest["paths"]["active"])
    approval = pl.read_parquet(manifest["paths"]["approval"], columns=[ID, *NEW_FIELDS])
    if any(not table[ID].equals(frame[ID]) for table in (active, approval)):
        raise ValueError("E030 input rows differ")
    folds = frame["fold"].to_numpy()
    tr, va = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
    ids = frame[ID].gather(va)
    path = directory / f"neighbors-fold-{fold + 1}.parquet"
    if not path.exists():
        print(f"Fold {fold + 1}/5 constructing isolated 500-neighbor features", flush=True)
        values = nested_neighbors(frame.select(COORDS).to_numpy(), y, folds, fold)
        publish_parquet(
            path,
            frame.select(ID).with_columns(
                *(pl.Series(name, values[:, j]) for j, name in enumerate(FIELDS)),
            ),
            {"manifest_sha256": digest, "fold": fold},
        )
    f = pl.read_parquet(path)
    if (
        read_metadata(path) != {"manifest_sha256": digest, "fold": fold}
        or f.columns != [ID, *FIELDS]
        or not f[ID].equals(frame[ID])
    ):
        raise ValueError("Saved nested neighbor inputs do not match this fold")
    neighbors = f.select(FIELDS).to_numpy()
    design = E015Design(
        base=frame.select(fields[:end]).to_numpy(),
        raw_categories=[frame[c].to_list() for c in fields[end:cat_end]],
        text_categories=[],
        additional=frame.select(fields[cat_end:]).to_numpy(),
        fields=fields,
        profiles=[],
        eligible_history={},
        build_seconds=0.0,
    )
    xt, xv = design.encode(tr, va)
    categorical = [*design.category_indices, len(fields) + len(ACTIVE_FIELDS) + 1]
    p_tr, p_va = fold_encode(approval[PREVIOUS_PRODUCT].to_list(), tr, va)
    p_tr[p_tr < 0], p_va[p_va < 0] = np.nan, np.nan
    extra = (
        active.select(ACTIVE_FIELDS)
        .hstack(approval.select(NEW_FIELDS[0], NEW_FIELDS[2]))
        .to_numpy()
    )
    xt = np.column_stack((xt, extra[tr, :3], p_tr, extra[tr, 3]))
    xv = np.column_stack((xv, extra[va, :3], p_va, extra[va, 3]))
    del frame, approval, active, design
    for width, arm in arms:
        start = time.perf_counter()
        print(f"Fold {fold + 1}/5 fitting {arm}", flush=True)
        pred, info = fit_predict(
            "lightgbm",
            manifest["model_config"],
            np.column_stack((xt, neighbors[tr, :width])),
            np.column_stack((xv, neighbors[va, :width])),
            y[tr],
            categorical,
            [],
            [],
        )
        auc = float(roc_auc_score(y[va], pred))
        publish_parquet(
            checkpoint_path(directory, arm, fold),
            pl.DataFrame({ID: ids, "prediction": pred}),
            {
                "experiment": arm,
                "fold": fold,
                "auc": auc,
                **info,
                "features_sha256": digest,
                "neighbor_sha256": sha256_file(path),
                "seconds": time.perf_counter() - start,
            },
        )
        print(f"Fold {fold + 1}/5 saved {arm}, AUC {auc:.6f}", flush=True)


def run(directory: Path, workers: int) -> dict:
    start = time.perf_counter()
    p2 = verify_reference(DATA, MANIFEST, AUDIT / "p2_baseline_summary.json", FREEZE)
    approved = reference(DEVELOPMENT, DEVELOPMENT_SHA)
    recency = reference(AUDIT / f"installment_recency_{RECENCY_ID}.json", RECENCY_SHA)
    source = approved["inputs"]
    paths = {
        "base": source["base_path"],
        "active": source["active_path"],
        "approval": str(Path(approved["oof_path"]).with_name("latest_approval.parquet")),
    }
    if (
        not p2["freeze"] == source["freeze"] == recency["freeze"]
        or any(sha256_file(Path(path)) != source[f"{name}_sha256"] for name, path in paths.items())
        or source["arms"][CONTROL] != NEW_FIELDS
        or source["model_config"]["num_leaves"] != 31
        or sha256_file(Path(lgb.basic._LIB._name)) != source["lightgbm_library_sha256"]
        or version("scikit-learn") != source["versions"]["sklearn"]
    ):
        raise ValueError("Frozen E030 inputs or environment differ")
    base = read_metadata(Path(paths["base"]))
    manifest = {
        "paths": paths,
        "report_sha256": DEVELOPMENT_SHA,
        "recency_report_sha256": RECENCY_SHA,
        "freeze": p2["freeze"],
        "base_fields": base["base_fields"],
        "numeric_end": base["numeric_end"],
        "categorical_end": base["categorical_end"],
        "model_config": source["model_config"],
        "versions": source["versions"],
        "coordinates": list(COORDS),
        "k": K,
        "implementation_sha256": {
            str(p.name): sha256_file(p)
            for p in (
                Path(__file__),
                PROTOCOL,
                Path("src/hcdr/run_domain_sensitivity.py"),
                Path("src/hcdr/run_p4.py"),
            )
        },
    }
    m = directory / "inputs.json"
    publish_once(m, json.dumps(manifest, indent=2, allow_nan=False))
    if read_json(m) != manifest:
        raise ValueError("Experiment inputs changed")
    digest = sha256_file(m)
    assignments = pl.read_parquet(FREEZE / "fold_assignments.parquet").sort(ID)
    frame = pl.read_parquet(paths["base"], columns=[ID, "fold", BB_FLAG, *COORDS])
    labels = scan(DATA, "application_train.csv").select(ID, TARGET, PRODUCT).collect()
    frame = frame.join(labels, on=ID, how="left", maintain_order="left")
    control = pl.read_parquet(approved["oof_path"], columns=[ID, "fold", CONTROL])
    order = pl.read_parquet(recency["oof_path"], columns=[ID, "fold", ORDERED])
    if any(not tab.select(ID, "fold").equals(assignments) for tab in (frame, control, order)):
        raise ValueError("Inputs and control predictions disagree on IDs or folds")
    y, folds = frame[TARGET].to_numpy(), frame["fold"].to_numpy()
    baseline = control[CONTROL].to_numpy()
    historical = approved["results"]["all"]["metrics"][CONTROL]["roc_auc"]
    if abs(roc_auc_score(y, baseline) - historical) > 1e-12:
        raise ValueError("E030 control failed AUC replay")
    all_folds = [int(i) for i in np.unique(folds)]
    fit = partial(run_fold, directory=directory, manifest=manifest, digest=digest, y=y)
    if workers == 1:
        for k in all_folds:
            fit(k)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(fit, all_folds))

    scores = {CONTROL: baseline, **{arm: np.empty(y.size) for arm in ARMS}}
    coverage = np.zeros(len(y), dtype=bool)
    fits = []
    for k in all_folds:
        mask = folds == k
        p = directory / f"neighbors-fold-{k + 1}.parquet"
        f = pl.read_parquet(p)
        if not f[ID].equals(frame[ID]) or read_metadata(p) != {
            "manifest_sha256": digest,
            "fold": k,
        }:
            raise ValueError("Fold neighbor snapshot changed")
        coverage[mask] = np.isfinite(f[FIELDS[1]].to_numpy()[mask])
        for arm in ARMS:
            path = checkpoint_path(directory, arm, k)
            scores[arm][mask], info = read_checkpoint(path, frame[ID].filter(mask), arm, k, digest)
            if info["neighbor_sha256"] != sha256_file(p):
                raise ValueError("Checkpoint used a different neighbor snapshot")
            fits.append({**info, "checkpoint_sha256": sha256_file(path)})
    path = directory / "oof.parquet"
    oof = assignments.with_columns(
        pl.Series("has_neighbors", coverage),
        *(pl.Series(arm, pred) for arm, pred in scores.items()),
    )
    if not publish_parquet(path, oof) and not pl.read_parquet(path).equals(oof):
        raise ValueError("Saved OOF differs from the validated predictions")

    missing = ~np.isfinite(frame.select(COORDS[:3]).to_numpy()).all(axis=1)
    groups = {
        "all": np.ones(len(y), dtype=bool),
        "neighbors_available": coverage,
        "neighbors_and_external_missing": coverage & missing,
        "neighbors_and_external_complete": coverage & ~missing,
    }
    contrasts = ((CONTROL, ARMS[0]), (ARMS[0], ARMS[1]), (CONTROL, ARMS[1]))
    results = {}
    for group, use in groups.items():
        pairs = {
            f"{b}_minus_{a}": delong_auc_difference(y[use], scores[a][use], scores[b][use])
            for a, b in contrasts
        }
        if group == "all":
            adjusted = holm_adjust({name: row["p_value_two_sided"] for name, row in pairs.items()})
            for key, p_value in adjusted.items():
                pairs[key]["holm_p"] = p_value
        results[group] = {"rows": int(use.sum()), "positives": int(y[use].sum()), "paired": pairs}

    if sha256_file(FULL / "prepared.json") != FULL_MANIFEST_SHA:
        raise ValueError("E030 test manifest changed")
    meta = read_json(FULL / "prepared.json")
    test_path = FULL / "test_inputs.npy"
    if sha256_file(test_path) != meta["inference_artifact_sha256"][test_path.name]:
        raise ValueError("E030 test coverage inputs changed")
    if sha256_file(FULL / "ids.parquet") != meta["inference_artifact_sha256"]["ids.parquet"]:
        raise ValueError("E030 test IDs changed")
    test = scan(DATA, "application_test.csv").select(ID, PRODUCT).sort(ID).collect()
    if not test[ID].equals(pl.read_parquet(FULL / "ids.parquet")["test_id"]):
        raise ValueError("E030 test covariates differ in order")
    matrix = np.load(test_path, mmap_mode="r")
    dcell = assign_cells(
        frame[BB_FLAG].to_numpy(), frame[EXT].to_numpy(), frame[PRODUCT].to_numpy()
    )
    tcell = assign_cells(
        matrix[:, meta["fields"].index(BB_FLAG)],
        matrix[:, meta["fields"].index(EXT)],
        test[PRODUCT].to_numpy(),
    )
    scores[BLEND] = (baseline + order[ORDERED].to_numpy()) / 2
    stress = stress_evaluate(y, folds, scores, dcell, tcell)
    summary = {
        key: {
            name: {k: v for k, v in values.items() if k != "pair_breakdown"}
            for name, values in entry["models"].items()
        }
        for key, entry in stress.items()
    }
    return {
        "status": "DEVELOPMENT_COMPARISON_COMPLETE",
        "inputs": manifest,
        "inputs_sha256": digest,
        "oof_path": str(path),
        "oof_sha256": sha256_file(path),
        "fits": fits,
        "results": results,
        "stress": summary,
        "seconds": time.perf_counter() - start,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--resume", type=Path, metavar="RUN_DIR")
    args = parser.parse_args()
    prefix = "neighbor-risk-"
    if args.resume is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        directory = RUNS / f"{prefix}{stamp}"
        directory.mkdir(parents=True, exist_ok=False)
    else:
        directory = args.resume
        if not directory.is_dir() or not directory.name.startswith(prefix):
            parser.error("--resume requires a neighbor-risk directory")
        stamp = directory.name.removeprefix(prefix)
    print(f"Neighbor risk run: {directory}", flush=True)
    path = AUDIT / f"neighbor_risk_{stamp}.json"
    if path.exists():
        if sha256_file(directory / "oof.parquet") != read_json(path)["oof_sha256"]:
            raise ValueError("Completed OOF differs from the aggregate report")
    else:
        publish_once(path, json.dumps(run(directory, args.workers), indent=2, allow_nan=False))
    print(path, flush=True)


if __name__ == "__main__":
    main()
