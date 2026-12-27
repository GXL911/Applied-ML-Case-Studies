"""Locate time-gap ranking losses using the frozen E001 predictions."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl

from baseline import (
    ID,
    PAST_PROXY,
    TARGET,
    TIME,
    csv_scan,
    digest,
    group_metrics,
    identity_audit,
    proxy_groups,
    read_core,
)
from rolling_diagnostics import pair_tables
from rolling_validation import partition, read_json, save_json

ARCHIVED_ROLLING = Path("reports/rolling_validation.json")
MISSING_FIELDS = ("dist1", "D1", "M1")
AMOUNT_CUTS = (25, 50, 100, 200)
AMOUNT_GROUPS = np.array(["<25", "25-<50", "50-<100", "100-<200", ">=200"])
ARMS = ("matched_recent", "gap30")


def load_rolling(run: Path, data: Path) -> tuple[dict, pl.DataFrame]:
    source = run / "report.json"
    report = read_json(source)
    manifest = report["manifest"]
    if (
        report["status"] != "ROLLING_DEVELOPMENT_COMPLETE"
        or digest(source) != digest(ARCHIVED_ROLLING)
        or digest(run / "manifest.json") != report["manifest_sha256"]
        or digest(run / "splits.parquet") != manifest["splits_sha256"]
        or digest(data / "train_transaction.csv")
        != manifest["data_files"]["train_transaction.csv"]["sha256"]
        or digest(data / "train_identity.csv")
        != manifest["data_files"]["train_identity.csv"]["sha256"]
    ):
        raise ValueError("Rolling validation inputs differ from the archived study")
    return report, pl.read_parquet(run / "splits.parquet")


def load_scores(run: Path, info: dict, query: pl.DataFrame, arm: str) -> np.ndarray:
    name = info["window"]["name"]
    path = run / name / f"{arm}-predictions.parquet"
    model = info["models"][arm]
    if digest(path) != model["checkpoint"]["predictions_sha256"]:
        raise ValueError(f"Frozen scores changed for {name}/{arm}")
    stored = pl.read_parquet(path)
    if not stored.select(ID, TARGET).equals(query.select(ID, TARGET)):
        raise ValueError(f"Score IDs or labels changed for {name}/{arm}")
    scores = stored["prediction"].to_numpy()
    metrics = group_metrics(query[TARGET].to_numpy(), scores)
    if any(abs(metrics[key] - model[key]) > 1e-12 for key in ("roc_auc", "average_precision")):
        raise ValueError(f"Archived scores failed metric replay for {name}/{arm}")
    return scores


def pair_partition(labels: np.ndarray, recent: np.ndarray, gap: np.ndarray, groups: np.ndarray):
    names, codes = np.unique(groups, return_inverse=True)
    pairs, recent_credit = pair_tables(labels, recent, codes, len(names))
    _, gap_credit = pair_tables(labels, gap, codes, len(names))
    pos = np.bincount(codes[labels == 1], minlength=len(names))
    neg = np.bincount(codes[labels == 0], minlength=len(names))
    total = int(pairs.sum())
    cells = [{
        "positive": names[i],
        "negative": names[j],
        "pair_share": float(pairs[i, j] / total),
        "recent_auc": float(recent_credit[i, j] / pairs[i, j]),
        "gap_auc": float(gap_credit[i, j] / pairs[i, j]),
        "delta": float((gap_credit[i, j] - recent_credit[i, j]) / pairs[i, j]),
        "contribution": float((gap_credit[i, j] - recent_credit[i, j]) / total),
    } for i, j in np.ndindex(pairs.shape) if pairs[i, j]]
    counts = {name: {"positives": int(p), "negatives": int(n)}
              for name, p, n in zip(names, pos, neg, strict=True)}
    return {"counts": counts, "cells": cells}


def window_shift(before: list, after: list, field: str) -> dict:
    """Split an across-window change into pair mix, conditional change and support."""
    old = {(c["positive"], c["negative"]): c for c in before}
    new = {(c["positive"], c["negative"]): c for c in after}
    shared = sorted(old.keys() & new.keys())
    mix = sum((new[k]["pair_share"] - old[k]["pair_share"]) * (new[k][field] + old[k][field])
              / 2 for k in shared)
    conditional = sum((new[k]["pair_share"] + old[k]["pair_share"]) * (new[k][field] - old[k][field])
                      / 2 for k in shared)
    support = (
        sum(new[k]["pair_share"] * new[k][field] for k in sorted(new.keys() - old.keys()))
        - sum(old[k]["pair_share"] * old[k][field] for k in sorted(old.keys() - new.keys()))
    )
    total = (sum(c["pair_share"] * c[field] for c in after)
             - sum(c["pair_share"] * c[field] for c in before))
    if abs(total - mix - conditional - support) > 1e-12:
        raise ValueError("Across-window decomposition failed to reconcile")
    return {"total": total, "mix": mix, "conditional": conditional, "changed_support": support}


def observed_groups(transactions: pl.DataFrame, identity: np.ndarray, masks: dict) -> dict:
    val = masks["validation"]
    query = transactions.filter(pl.Series(val))
    proxy = proxy_groups(transactions.filter(pl.Series(masks["gap30"])), query, PAST_PROXY)
    proxy_names = np.select(list(proxy.values()), list(proxy), default="invalid")
    if (proxy_names == "invalid").any():
        raise ValueError("Missing proxy group")
    joint = np.char.add(np.where(identity[val], "identity_present|", "identity_missing|"),
                        proxy_names)
    amount = query["TransactionAmt"].to_numpy()
    amount_groups = np.where(np.isfinite(amount),
                             AMOUNT_GROUPS[np.searchsorted(AMOUNT_CUTS, amount, side="right")],
                             "missing")
    missing = np.full(query.height, "", dtype="U3")
    for field in MISSING_FIELDS:
        blank = query[field].is_null().to_numpy()
        missing = np.char.add(missing, np.where(blank, "1", "0"))
    return {
        "identity_and_proxy": joint,
        "product": query["ProductCD"].fill_null("missing").to_numpy().astype(str),
        "amount": amount_groups,
        "missing_pattern": missing,
    }


def diagnose(run: Path, data: Path) -> dict:
    report, assignments = load_rolling(run, data)
    core = read_core(data, labelled=True)
    raw = csv_scan(data / "train_transaction.csv").select(
        ID, "ProductCD", "TransactionAmt", *MISSING_FIELDS,
    ).sort(ID).collect()
    if not core[ID].equals(raw[ID]) or not core[ID].equals(assignments[ID]):
        raise ValueError("Raw covariates, frozen assignments and labels disagree on transaction IDs")
    identity = identity_audit(data, "train", core)["covered_mask"]
    transactions = core.hstack(raw.drop(ID))
    windows = {}
    for info in report["windows"]:
        name, start, stop = (info["window"][key] for key in ("name", "start", "stop"))
        masks = partition(core[TIME].to_numpy(), core[ID].to_numpy(), start, stop)
        if any(not np.array_equal(m, assignments[f"{name}_{key}"].to_numpy())
               for key, m in masks.items()):
            raise ValueError(f"Frozen assignments differ for {name}")
        query = core.filter(pl.Series(masks["validation"]))
        labels = query[TARGET].to_numpy()
        recent, gap = (load_scores(run, info, query, arm) for arm in ARMS)
        fields = observed_groups(transactions, identity, masks)
        focus = fields["identity_and_proxy"] == "identity_missing|seen"
        counts = {key: int(masks[key].sum()) for key in ("gap30", "matched_recent", "validation")}
        delta = info["gap_contrasts"]["matched_recent"]["roc_auc"]
        layers = {key: pair_partition(labels, recent, gap, groups) for key, groups in fields.items()}
        for key, table in layers.items():
            if abs(sum(cell["contribution"] for cell in table["cells"]) - delta) > 1e-12:
                raise ValueError(f"{name}/{key} failed to reconcile the fixed-window ranking loss")
        windows[name] = {
            "counts": counts,
            "gap_minus_recent_auc": delta,
            "layers": layers,
            "within_identity_missing_seen": {
                key: pair_partition(labels[focus], recent[focus], gap[focus], groups[focus])
                for key, groups in fields.items() if key != "identity_and_proxy"
            },
        }
        print(f"{name}: fixed-window AUC and four pair partitions reconciled", flush=True)
    shifts = {}
    for a, b in combinations(windows, 2):
        shifts[f"{b}_minus_{a}"] = {
            key: {field: window_shift(windows[a]["layers"][key]["cells"], layer["cells"], field)
                  for field in ("gap_auc", "delta")}
            for key, layer in windows[b]["layers"].items()
        }
    return {
        "status": "DRIFT_DIAGNOSTICS_COMPLETE",
        "rolling_report_sha256": digest(run / "report.json"),
        "driver_sha256": digest(Path(__file__)),
        "amount_cuts": AMOUNT_CUTS,
        "missing_fields_in_bit_order": MISSING_FIELDS,
        "windows": windows,
        "across_window_changes": shifts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rolling_run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    args = parser.parse_args()
    save_json(args.output, diagnose(args.rolling_run, args.data))


if __name__ == "__main__":
    main()
