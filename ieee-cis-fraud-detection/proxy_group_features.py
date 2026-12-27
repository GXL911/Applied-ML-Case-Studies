"""Factorial comparison of amount reference and intra-group consistency features."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl

from baseline import (
    ID,
    TARGET,
    TIME,
    aligned_transactions,
    digest,
    encode,
    group_metrics,
    proxy_groups,
    read_core,
)
from long_proxy_batch import PRODUCT, REPLICATES, ap_order, weighted_ap
from parallel_experiments import UID_KEYS, fit_candidate
from proxy_behavior_experiment import (
    FEATURES,
    METRICS,
    entity_statistics,
    feature_labels,
)
from rolling_diagnostics import SEED, pair_tables
from rolling_validation import (
    DAY,
    GAP,
    WINDOW,
    frozen_setup,
    read_json,
    save_json,
    save_parquet,
)

PROTOCOL = Path("reports/PROXY_GROUP_FEATURES_PROTOCOL.md")
SHORT = Path("reports/proxy_validation_extension_results.json")
LONG = Path("reports/proxy_long_batch_results.json")
AMOUNT = "TransactionAmt"
AMOUNT_KEYS = {"wide": ("card1", "addr1"), "same_product_anchor": (*UID_KEYS, PRODUCT)}
AMOUNT_FIELDS = tuple(f"{group}_amount_{stat}" for group in AMOUNT_KEYS for stat in ("delta", "z"))
CONSISTENCY_FIELDS = ("anchor_c14_std", "anchor_v314_distinct", "anchor_v307_distinct")
ARMS = {"e020": AMOUNT_FIELDS, "e021": CONSISTENCY_FIELDS, "e022": (*AMOUNT_FIELDS, *CONSISTENCY_FIELDS)}
CONTRASTS = {
    **{f"{a}_minus_e014": {a: 1, "e014": -1} for a in ARMS},
    "interaction": {"e022": 1, "e020": -1, "e021": -1, "e014": 1},
}


def amount_reference(stream: pl.DataFrame) -> pl.DataFrame:
    amount = pl.col(AMOUNT)
    valid = amount.is_finite() & (amount >= 0)
    groups = []
    _, _, mean, sd, distinct = feature_labels("batch")
    # Reuse the exact distinct-value reduction to rule out variance from roundoff.
    amount_stream = stream.with_columns(pl.when(valid).then(amount).alias("C13"))
    for name, keys in AMOUNT_KEYS.items():
        stats = entity_statistics(amount_stream, keys).select(mean, sd, distinct)
        container = stream.select(AMOUNT).hstack(stats)
        delta = amount.cast(pl.Float64) - pl.col(mean).cast(pl.Float64)
        z = delta / pl.col(sd)
        values = container.select(
            pl.when(valid).then(delta).cast(pl.Float32).alias(f"{name}_amount_delta"),
            pl.when(valid & (pl.col(distinct) >= 2) & (pl.col(sd) > 0) & z.is_finite()).then(z).cast(pl.Float32)
            .alias(f"{name}_amount_z"),
        )
        groups.extend(values.get_columns())
    return stream.select(ID).hstack(groups)


def consistency(stream: pl.DataFrame) -> pl.DataFrame:
    _, _, _, std, distinct = feature_labels("batch")
    seed = stream.select(ID, TIME, *UID_KEYS)
    first = entity_statistics(seed.hstack(stream.select(
        pl.col("C14").alias(AMOUNT), pl.col("V314").alias("C13"),
    )), UID_KEYS)
    second = entity_statistics(seed.hstack(stream.select(
        pl.lit(None, dtype=pl.Float32).alias(AMOUNT), pl.col("V307").alias("C13"),
    )), UID_KEYS)
    return first.select(ID, pl.col(std).alias(CONSISTENCY_FIELDS[0]),
                        pl.col(distinct).alias(CONSISTENCY_FIELDS[1])).hstack(
        second.select(pl.col(distinct).alias(CONSISTENCY_FIELDS[2])),
    )


def confidence(labels: np.ndarray, scores: dict, days: np.ndarray, w: np.ndarray, n_days: int) -> dict:
    draws = np.random.default_rng(SEED).multinomial(
        n_days, np.full(n_days, 1 / n_days), size=REPLICATES,
    )
    auc, ap = {}, {}
    labels_w, days_w = labels[w], days[w]
    positive_days = np.bincount(days_w, weights=labels_w, minlength=n_days)
    for_ap = draws[(draws @ positive_days) > 0]
    for arm, p in scores.items():
        pair, credit = pair_tables(labels, p, days, n_days)
        total = np.einsum("bi,ij,bj->b", draws, pair, draws)
        valid = total > 0
        auc[arm] = np.einsum("bi,ij,bj->b", draws, credit, draws)[valid] / total[valid]
        order, ties = ap_order(p[w])
        y, t = labels_w[order], days_w[order]
        ap[arm] = np.array([weighted_ap(y, draw[t], ties) for draw in for_ap])
    return {name: {metric: np.quantile(sum(c * samples[a] for a, c in contrast.items()),
                                       [0.025, 0.975]).tolist()
                   for metric, samples in (("overall_auc", auc), ("product_w_ap", ap))}
            for name, contrast in CONTRASTS.items()}


def references() -> tuple[list, dict]:
    records = {path: read_json(path) for path in (SHORT, LONG)}
    for path, r in records.items():
        source = Path(r["run_directory"])
        if digest(source / "report.json") != digest(path) or digest(source / "manifest.json") != r["manifest_sha256"]:
            raise ValueError(f"Reference report changed for {path}")
    short, long = records[SHORT], records[LONG]
    early = next(x for x in short["cases"] if x["case"]["name"] == "earlier0")
    cases = [{"case": {**early["case"], "windows": 1, "train_rows": early["train_rows"],
                       "train_positives": early["train_positives"]},
              "source": short["run_directory"], "feature_file": "features-anchor-batch.parquet",
              "feature_sha256": early["feature_hash"], "checkpoint": early["checkpoints"]["e014"]}]
    cases.extend({"case": r["case"], "source": long["run_directory"], "feature_file": "features-e014.parquet",
                  "feature_sha256": r["feature_hashes"]["e014"], "checkpoint": r["checkpoints"]["e014"]}
                 for r in long["runs"] if r["case"]["name"] in ("w0_112", "wm1_140"))
    return cases, {str(path): r["manifest"]["model"] for path, r in records.items()}


def scenario(item: dict, *, data: Path, out: Path, model: dict, config: str) -> dict:
    spec = item["case"]
    name, start, end = (spec[k] for k in ("name", "start", "end"))
    core = read_core(data, labelled=True)
    t, y = core[TIME].to_numpy(), core[TARGET].to_numpy()
    fit, val = t <= start - GAP, (t >= start) & (t < end)
    if int(fit.sum()) != spec["train_rows"] or int(y[fit].sum()) != spec["train_positives"]:
        raise ValueError(f"Frozen training roles changed for {name}")
    used = fit | val
    active = val[used]
    expected = core.select(ID, TARGET).filter(pl.Series(val))
    base = aligned_transactions(data, core).filter(pl.Series(used))
    X, V, cats, _ = encode(base, active)
    if base.width != 391:
        raise ValueError("Expected the archived E001 feature schema")
    stream = core.select(ID, TIME, "card1", "addr1").filter(pl.Series(used)).hstack(
        base.select(AMOUNT, "D1", "C13", "C14", "V314", "V307", PRODUCT),
    ).with_columns((pl.col(TIME) / DAY - pl.col("D1").cast(pl.Float64))
                   .floor().cast(pl.Int32).alias(UID_KEYS[-1]))
    old = Path(item["source"]) / name
    control = old / "e014-predictions.parquet"
    feature_file = old / item["feature_file"]
    if (digest(control) != item["checkpoint"]["predictions_sha256"]
            or digest(feature_file) != item["feature_sha256"]):
        raise ValueError("E014 control inputs changed")
    stored, anchor = pl.read_parquet(control), pl.read_parquet(feature_file)
    if not stored.select(ID, TARGET).equals(expected) or not anchor[ID].equals(stream[ID]):
        raise ValueError("E014 control rows changed")
    saved_features = anchor.select(feature_labels("batch"))
    amount, consistency_block = amount_reference(stream), consistency(stream)
    if not amount[ID].equals(stream[ID]) or not consistency_block[ID].equals(stream[ID]):
        raise ValueError("Added feature rows do not match E014")
    extras = amount.hstack(consistency_block.drop(ID))
    directory = out / name
    directory.mkdir(exist_ok=True)
    snapshot = directory / "new-features.parquet"
    if snapshot.exists():
        if not pl.read_parquet(snapshot).equals(extras):
            raise ValueError("A resumed feature snapshot changed")
    else:
        save_parquet(snapshot, extras)

    support = proxy_groups(stream.filter(pl.Series(~active)), stream.filter(pl.Series(active)), UID_KEYS)
    batch_count = saved_features[feature_labels("batch")[0]].to_numpy()[active]
    repeated_new = support["unseen_complete"] & (batch_count > 0)
    w = base[PRODUCT].filter(pl.Series(active)).fill_null("").to_numpy() == "W"
    groups = {"all": np.ones(int(val.sum()), bool), "product_w": w,
              "unseen_batch_peer": repeated_new, "unseen_batch_peer_w": repeated_new & w}
    scores, receipts = {"e014": stored["prediction"].to_numpy()}, {}
    fields = [*base.columns, *FEATURES]
    common = saved_features.to_numpy()
    first, last = np.column_stack((X, common[~active])), np.column_stack((V, common[active]))
    del X, V
    for arm, names in ARMS.items():
        x = extras.select(names).to_numpy()
        scores[arm], receipts[arm] = fit_candidate(
            directory, arm, expected, np.column_stack((first, x[~active])),
            np.column_stack((last, x[active])), y[fit], [*fields, *names], cats, model, None, config,
        )
    labels = y[val]
    metrics = {a: {g: group_metrics(labels[m], p[m]) for g, m in groups.items()} for a, p in scores.items()}
    deltas = {key: {g: {k: float(sum(c * metrics[a][g][k] for a, c in weights.items()))
                        for k in METRICS} for g in groups} for key, weights in CONTRASTS.items()}
    intervals = confidence(labels, scores, (t[val] - start) // DAY, w, spec["windows"] * WINDOW // DAY)
    coverage = {g: {f: int(extras[f].filter(pl.Series(active)).filter(pl.Series(m)).is_not_null().sum())
                    for f in (*AMOUNT_FIELDS, *CONSISTENCY_FIELDS)} for g, m in groups.items()}
    print(name, {a: round(v["all"]["roc_auc"], 6) for a, v in metrics.items()}, flush=True)
    return {"case": spec, "metrics": metrics, "deltas": deltas, "conditional_day_ci_95": intervals,
            "coverage": coverage, "new_features_sha256": digest(snapshot), "checkpoints": receipts}


def run(data: Path, out: Path, workers: int) -> None:
    previous, files = frozen_setup(data)
    cases, models = references()
    if len(cases) != 3 or any(m != previous["model"] for m in models.values()):
        raise ValueError("Expected three comparisons with the original model settings")
    manifest = {"driver_sha256": digest(Path(__file__)), "protocol_sha256": digest(PROTOCOL),
                "data_files": files, "model": previous["model"], "versions": previous["versions"],
                "seed": SEED, "replicates": REPLICATES, "cases": cases,
                "arms": {a: list(cols) for a, cols in ARMS.items()},
                "reference_sha256": {str(p): digest(p) for p in (SHORT, LONG)},
                "related_source_sha256": {n: digest(Path(n)) for n in (
                    "baseline.py", "proxy_behavior_experiment.py", "parallel_experiments.py",
                    "rolling_validation.py", "rolling_diagnostics.py", "long_proxy_batch.py",
                )}}
    path = out / "manifest.json"
    save_json(path, manifest)
    work = partial(scenario, data=data, out=out, model=previous["model"], config=digest(path))
    if workers == 1:
        rows = [work(c) for c in cases]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(work, cases))
    save_json(out / "report.json", {"status": "PROXY_GROUP_FEATURES_COMPLETE", "manifest": manifest,
                                     "manifest_sha256": digest(path), "run_directory": out.as_posix(),
                                     "results": rows})
    print(f"Saved {out / 'report.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.resume:
        out = args.resume
        if not out.is_dir() or not out.name.startswith("proxy-group-features-"):
            parser.error("--resume expects an existing proxy-group-features directory")
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        out = Path("artifacts/experiments") / f"proxy-group-features-{stamp}"
        out.mkdir(parents=True, exist_ok=False)
    print(f"Proxy group feature run: {out}", flush=True)
    run(args.data, out, args.workers)


if __name__ == "__main__":
    main()
