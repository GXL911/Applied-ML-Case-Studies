"""Audit fixed risk scores under test-like availability and product composition."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from hcdr.data_audit import sha256_file
from hcdr.relational_audit import scan
from hcdr.relational_features import KEY
from hcdr.run_active_payment import ACTIVE, ACTIVE_REPORT, ACTIVE_SHA
from hcdr.run_artifacts import publish_once
from hcdr.run_bottlenecks import BB_ARMS, BB_FLAG, RECENCY_ID, RECENCY_SHA
from hcdr.run_installment_recency import AUDIT, DATA, FREEZE, MANIFEST, ORDERED, RUNS
from hcdr.run_p3a import verify_reference
from hcdr.run_p4 import CONTROL, reference
from hcdr.run_p4_1 import delong_auc_difference, validate_probabilities
from hcdr.run_p6 import read_json
from hcdr.run_p6_approval import ARM as CURRENT
from hcdr.run_p6_approval import DEVELOPMENT as APPROVAL_REPORT
from hcdr.run_p6_approval import DEVELOPMENT_SHA as APPROVAL_SHA

FULL = RUNS / "P6-E030-20261128T184828635851Z"
FULL_MANIFEST_SHA = "28bd036fc49688240cabe45cb8e0309e5d1cb15b62b3a6c7754e3d1f82a7ea34"
PROTOCOL = Path("docs/DOMAIN_SENSITIVITY.md")
PRODUCT = "NAME_CONTRACT_TYPE"
EXT = "EXT_SOURCE_1"
BLEND = "E030_K5_ORDER_equal_blend"
SCENARIOS = ("development", "match_bb", "match_bb_ext1_product")


def assign_cells(bb: np.ndarray, ext: np.ndarray, product: np.ndarray) -> np.ndarray:
    if (
        not np.isin(bb, (0, 1)).all()
        or not np.isin(product, ("Cash loans", "Revolving loans")).all()
    ):
        raise ValueError("Unexpected bureau flag or contract type")
    return 4 * bb.astype(np.int64) + 2 * ~np.isfinite(ext) + (product == "Revolving loans")


def pair_table(y: np.ndarray, p: np.ndarray, cell: np.ndarray, size: int) -> tuple:
    """Return all positive-negative pair counts and correct-order credit by cell."""
    pos = [p[(y == 1) & (cell == i)] for i in range(size)]
    neg = [np.sort(p[(y == 0) & (cell == i)]) for i in range(size)]
    counts = np.outer([len(v) for v in pos], [len(v) for v in neg])
    correct = np.array(
        [
            [
                (np.searchsorted(b, a, "left").sum() + np.searchsorted(b, a, "right").sum()) / 2
                for b in neg
            ]
            for a in pos
        ]
    )
    return counts, correct


def scenario_weights(dev: np.ndarray, test: np.ndarray) -> np.ndarray:
    if np.any((dev == 0) & (test > 0)):
        raise ValueError("Test cells with zero development support")
    return np.divide(test / test.sum(), dev / dev.sum(), out=np.zeros(dev.size), where=dev > 0)


def evaluate(
    y: np.ndarray, fold: np.ndarray, predictions: dict, dev: np.ndarray, test: np.ndarray
) -> dict:
    options = {
        "development": (np.zeros(dev.size, dtype=int), np.zeros(test.size, dtype=int), 1),
        "match_bb": (dev // 4, test // 4, 2),
        "match_bb_ext1_product": (dev, test, 8),
    }
    scenarios = {}
    for name, (dcell, tcell, size) in options.items():
        dev_count, test_count = (np.bincount(c, minlength=size) for c in (dcell, tcell))
        positive = np.bincount(dcell[y == 1], minlength=size)
        w = scenario_weights(dev_count, test_count)
        row_weight = w[dcell]
        pair_weight = np.outer(w, w)
        ess = {
            label: float((rw.sum() ** 2) / (rw @ rw))
            for label, rw in (
                ("all", row_weight),
                ("positive", row_weight[y == 1]),
                ("negative", row_weight[y == 0]),
            )
        }
        model = {}
        for arm, pred in predictions.items():
            count, correct = pair_table(y, pred, dcell, size)
            auc = float((correct * pair_weight).sum() / (count * pair_weight).sum())
            if abs(auc - roc_auc_score(y, pred, sample_weight=row_weight)) > 1e-12:
                raise ValueError("Pair decomposition failed AUC replay")
            errors = (count - correct) * pair_weight
            pairs = count * pair_weight
            model[arm] = {
                "auc": auc,
                "fold_auc": [
                    float(
                        roc_auc_score(
                            y[fold == k], pred[fold == k], sample_weight=row_weight[fold == k]
                        )
                    )
                    for k in np.unique(fold)
                ],
                "pair_breakdown": [
                    {
                        "positive_cell": i,
                        "negative_cell": j,
                        "pairs_dev": int(count[i, j]),
                        "auc": float(correct[i, j] / count[i, j]),
                        "weighted_pair_share": float(pairs[i, j] / pairs.sum()),
                        "weighted_error_share": float(errors[i, j] / errors.sum()),
                    }
                    for i, j in np.ndindex(count.shape)
                    if count[i, j] > 0
                ],
            }
        for row in model.values():
            row["auc_delta_vs_e030"] = row["auc"] - model[CURRENT]["auc"]
        scenarios[name] = {
            "cells": [
                {
                    "cell": i,
                    "development_rows": int(dev_count[i]),
                    "development_positive": int(positive[i]),
                    "test_rows": int(test_count[i]),
                    "weight": float(w[i]),
                }
                for i in range(size)
            ],
            "effective_sample_size": ess,
            "models": model,
        }
    return scenarios


def run() -> dict:
    p2 = verify_reference(DATA, MANIFEST, AUDIT / "p2_baseline_summary.json", FREEZE)
    recent = reference(AUDIT / f"installment_recency_{RECENCY_ID}.json", RECENCY_SHA)
    active = reference(ACTIVE_REPORT, ACTIVE_SHA)
    approval = reference(APPROVAL_REPORT, APPROVAL_SHA)
    if (
        not p2["freeze"]
        == recent["freeze"]
        == active["inputs"]["freeze"]
        == approval["inputs"]["freeze"]
    ):
        raise ValueError("OOF reports describe different development folds")

    snapshot = Path(active["inputs"]["e015_snapshot"])
    if sha256_file(snapshot) != recent["features_sha256"]:
        raise ValueError("Development feature snapshot changed")
    assignments = pl.read_parquet(FREEZE / "fold_assignments.parquet").sort(KEY)
    dev = pl.read_parquet(snapshot, columns=[KEY, "fold", BB_FLAG, EXT])
    apps = scan(DATA, "application_train.csv").select(KEY, PRODUCT, "TARGET").collect()
    dev = dev.join(apps, on=KEY, how="left", maintain_order="left")
    sources = [pl.read_parquet(report["oof_path"]) for report in (recent, active, approval)]
    if any(not df.select(KEY, "fold").equals(assignments) for df in [dev, *sources]):
        raise ValueError("Development predictions or covariates align to different IDs")
    if not sources[0][CONTROL].equals(sources[1][CONTROL]) or not sources[1][ACTIVE].equals(
        sources[2][ACTIVE]
    ):
        raise ValueError("Shared control predictions differ")
    predictions = {
        **{arm: sources[0][arm].to_numpy() for arm in recent["feature_count"]},
        **{arm: sources[1][arm].to_numpy() for arm in (ACTIVE, *BB_ARMS[1:])},
        CURRENT: sources[2][CURRENT].to_numpy(),
    }
    predictions[BLEND] = (predictions[CURRENT] + predictions[ORDERED]) / 2
    for arm, prediction in predictions.items():
        validate_probabilities(prediction, arm)
    y = dev["TARGET"].to_numpy()
    if (y.size, int(y.sum())) != (
        p2["freeze"]["development_rows"],
        p2["freeze"]["development_positive"],
    ):
        raise ValueError("Development label population differs from the freeze")
    dcell = assign_cells(dev[BB_FLAG].to_numpy(), dev[EXT].to_numpy(), dev[PRODUCT].to_numpy())

    if sha256_file(FULL / "prepared.json") != FULL_MANIFEST_SHA:
        raise ValueError("E030 full-fit manifest changed")
    metadata = read_json(FULL / "prepared.json")
    for path, digest in metadata["inference_artifact_sha256"].items():
        if sha256_file(FULL / path) != digest:
            raise ValueError(f"E030 inference inputs changed: {path}")
    official = scan(DATA, "application_test.csv").select(KEY, PRODUCT).sort(KEY).collect()
    ids = pl.read_parquet(FULL / "ids.parquet")["test_id"]
    if not official[KEY].equals(ids):
        raise ValueError("Test coverage rows differ from the frozen prediction input")
    inputs = np.load(FULL / "test_inputs.npy", mmap_mode="r")
    if inputs.shape != (official.height, len(metadata["fields"])):
        raise ValueError("E030 test matrix shape changed")
    b = inputs[:, metadata["fields"].index(BB_FLAG)]
    x = inputs[:, metadata["fields"].index(EXT)]
    tcell = assign_cells(b, x, official[PRODUCT].to_numpy())
    return {
        "status": "COVERAGE_SENSITIVITY_COMPLETE",
        "freeze": p2["freeze"],
        "lineage": {
            "recency_report_sha256": RECENCY_SHA,
            "bottlenecks_report_sha256": ACTIVE_SHA,
            "approval_report_sha256": APPROVAL_SHA,
            "test_manifest_sha256": FULL_MANIFEST_SHA,
            "protocol_sha256": sha256_file(PROTOCOL),
            "implementation_sha256": sha256_file(Path(__file__)),
        },
        "joint_cell_code": {"BB_AVAILABLE": 4, "EXT_SOURCE_1_missing": 2, "current_revolving": 1},
        "scenarios": evaluate(y, dev["fold"].to_numpy(), predictions, dcell, tcell),
        "blend_vs_e030_development": delong_auc_difference(
            y, predictions[CURRENT], predictions[BLEND]
        ),
    }


def main() -> None:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    path = AUDIT / f"domain_sensitivity_{stamp}.json"
    if not publish_once(path, json.dumps(run(), indent=2, allow_nan=False)):
        raise FileExistsError(path)
    print(path)


if __name__ == "__main__":
    main()
