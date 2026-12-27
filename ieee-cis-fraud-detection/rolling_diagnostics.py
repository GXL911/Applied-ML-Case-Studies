"""Verify archived rolling predictions and locate paired AUC changes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from baseline import (
    ID,
    PAST_PROXY,
    TARGET,
    TIME,
    digest,
    group_metrics,
    identity_audit,
    proxy_groups,
    read_core,
)
from rolling_validation import ARMS, DAY, GAP, WINDOW, read_json, save_json

SEED = 2026
REPLICATES = 2000


def pair_tables(
    labels: np.ndarray, scores: np.ndarray, groups: np.ndarray, size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Count pairs and correct-order credit by positive and negative group."""
    positives = [scores[(labels == 1) & (groups == group)] for group in range(size)]
    negatives = [np.sort(scores[(labels == 0) & (groups == group)]) for group in range(size)]
    pairs = np.outer([len(p) for p in positives], [len(n) for n in negatives])
    credit = np.array([
        [(np.searchsorted(n, p, "left").sum() + np.searchsorted(n, p, "right").sum()) / 2
         for n in negatives]
        for p in positives
    ])
    return pairs, credit


def group_deltas(labels: np.ndarray, old: np.ndarray, new: np.ndarray, cohorts: dict) -> list:
    names = list(cohorts)
    if not np.all(np.vstack(list(cohorts.values())).sum(axis=0) == 1):
        raise ValueError("Pair cohorts must form a partition")
    groups = np.select(list(cohorts.values()), list(range(len(names))), default=-1)
    pairs, previous = pair_tables(labels, old, groups, len(names))
    _, current = pair_tables(labels, new, groups, len(names))
    domain_total = int(pairs.sum())
    return [{
        "positive_group": names[i],
        "negative_group": names[j],
        "pairs": int(pairs[i, j]),
        "opportunity_share": float(pairs[i, j] / domain_total),
        "auc_delta_within_pair_type": float((current[i, j] - previous[i, j]) / pairs[i, j]),
        "contribution_to_overall_auc_delta": float((current[i, j] - previous[i, j]) / domain_total),
    } for i, j in np.ndindex(pairs.shape) if pairs[i, j]]


def day_bootstrap(labels: np.ndarray, old: np.ndarray, new: np.ndarray, days: np.ndarray) -> list:
    size = WINDOW // DAY
    pairs, previous = pair_tables(labels, old, days, size)
    _, current = pair_tables(labels, new, days, size)
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(size, np.full(size, 1 / size), size=REPLICATES).astype(float)
    delta = np.einsum("bi,ij,bj->b", weights, current - previous, weights)
    denominator = np.einsum("bi,ij,bj->b", weights, pairs, weights)
    valid = denominator > 0
    if not valid.any():
        raise ValueError("Bootstrap samples have no positive-negative pairs")
    return np.quantile(delta[valid] / denominator[valid], [0.025, 0.975]).tolist()


def verify_report(run: Path, data: Path) -> dict:
    report = read_json(run / "report.json")
    manifest = report["manifest"]
    if (
        digest(run / "manifest.json") != report["manifest_sha256"]
        or digest(run / "splits.parquet") != manifest["splits_sha256"]
        or digest(Path("rolling_validation.py")) != manifest["driver_sha256"]
        or digest(data / "train_transaction.csv")
        != manifest["data_files"]["train_transaction.csv"]["sha256"]
        or digest(data / "train_identity.csv")
        != manifest["data_files"]["train_identity.csv"]["sha256"]
    ):
        raise ValueError("Rolling source artifacts differ")
    assignments = pl.read_parquet(run / "splits.parquet")
    transactions = read_core(data, labelled=True)
    if not assignments[ID].equals(transactions[ID]):
        raise ValueError("The saved assignment has different transaction IDs")
    response = []
    time = transactions[TIME].to_numpy()
    identity = identity_audit(data, "train", transactions)["covered_mask"]
    for window in report["windows"]:
        name = window["window"]["name"]
        start, stop = (window["window"][key] for key in ("start", "stop"))
        val = assignments[f"{name}_validation"].to_numpy()
        if not np.array_equal(val, (time >= start) & (time < stop)):
            raise ValueError("Validation interval changed")
        held = transactions.filter(pl.Series(val))
        labels = held[TARGET].to_numpy()
        masks = {arm: assignments[f"{name}_{arm}"].to_numpy() for arm in ARMS}
        if (
            int(masks["gap30"].sum()) != int(masks["matched_recent"].sum())
            or not np.array_equal(masks["gap30"], time <= start - GAP)
            or not np.array_equal(masks["full_no_gap"], time < start)
            or (masks["matched_recent"] & ~masks["full_no_gap"]).any()
        ):
            raise ValueError("Matched training roles differ")
        scores = {}
        for arm in ARMS:
            path = run / name / f"{arm}-predictions.parquet"
            model = window["models"][arm]
            rec = model["checkpoint"]
            if (
                rec["predictions_sha256"] != digest(path)
                or rec["model_sha256"] != digest(run / name / f"{arm}.txt")
            ):
                raise ValueError("A saved model or prediction file changed")
            stored = pl.read_parquet(path)
            if not stored.select(ID, TARGET).equals(held.select(ID, TARGET)):
                raise ValueError("Paired rows differ")
            scores[arm] = stored["prediction"].to_numpy()
            metrics = group_metrics(labels, scores[arm])
            if any(abs(metrics[m] - model[m]) > 1e-12 for m in ("roc_auc", "average_precision")):
                raise ValueError(f"Metrics failed independent replay: {name}/{arm}")
        old, new = scores["matched_recent"], scores["gap30"]
        proxy = proxy_groups(transactions.filter(pl.Series(masks["gap30"])), held, PAST_PROXY)
        identity_groups = {"present": identity[val], "missing": ~identity[val]}
        partial = group_deltas(labels, old, new, proxy)
        identity_partial = group_deltas(labels, old, new, identity_groups)
        total = window["gap_contrasts"]["matched_recent"]["roc_auc"]
        for pieces in (partial, identity_partial):
            if abs(sum(row["contribution_to_overall_auc_delta"] for row in pieces) - total) > 1e-12:
                raise ValueError("Pair contribution did not reproduce the overall delta")
        ci = day_bootstrap(labels, old, new, (time[val] - start) // DAY)
        response.append({
            "window": name, "gap_minus_matched_roc_auc": total, "day_resample_ci_95": ci,
            "proxy_pair_breakdown": partial, "identity_pair_breakdown": identity_partial,
        })
        print(f"{name}: three saved predictions verified and paired decomposition matched")
    return {
        "base_report_sha256": digest(run / "report.json"),
        "diagnostic_source_sha256": digest(Path(__file__)),
        "replicates": REPLICATES,
        "seed": SEED,
        "resampling_unit": "24-hour relative bucket within each window; conditional on predictions",
        "comparison": "gap30_minus_matched_recent",
        "windows": response,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    args = parser.parse_args()
    save_json(args.run / "diagnostics.json", verify_report(args.run, args.data))


if __name__ == "__main__":
    main()
