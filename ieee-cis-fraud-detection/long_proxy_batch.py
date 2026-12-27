"""Stress-test E017 on longer batches and isolate a fixed-cutoff length change."""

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
    csv_scan,
    digest,
    encode,
    group_metrics,
    read_core,
)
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

PROTOCOL = Path("reports/PROXY_LONG_BATCH_PROTOCOL.md")
REFERENCE = Path("reports/proxy_validation_extension_results.json")
REFINEMENT = Path("reports/proxy_refinement_results.json")
PRODUCT = "ProductCD"
REPLICATES = 1000


def ap_order(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(scores)[::-1]
    sorted_scores = scores[order]
    ties = np.r_[0, np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]) + 1]
    return order, ties


def weighted_ap(y_sorted: np.ndarray, weights_sorted: np.ndarray, ties: np.ndarray) -> float:
    positive = np.add.reduceat(weights_sorted * y_sorted, ties)
    total = np.add.reduceat(weights_sorted, ties).cumsum()
    cumulative = positive.cumsum()
    precision = np.divide(cumulative, total, out=np.zeros(len(total), float), where=total > 0)
    return float(np.sum(positive * precision) / cumulative[-1])


def bounds(
    y: np.ndarray, old: np.ndarray, new: np.ndarray, days: np.ndarray, w: np.ndarray, buckets: int,
) -> dict:
    weights = np.random.default_rng(SEED).multinomial(
        buckets, np.full(buckets, 1 / buckets), size=REPLICATES,
    )
    pairs, a = pair_tables(y, old, days, buckets)
    _, b = pair_tables(y, new, days, buckets)
    scale = np.einsum("bi,ij,bj->b", weights, pairs, weights)
    available = scale > 0
    auc = np.einsum("bi,ij,bj->b", weights, b - a, weights)[available] / scale[available]

    labels, w_days = y[w], days[w]
    pos_by_day = np.bincount(w_days, weights=labels, minlength=buckets)
    ordered = []
    for score in (old, new):
        order, ties = ap_order(score[w])
        ordered.append((labels[order], w_days[order], ties))
    ap = []
    for draw in weights[(weights @ pos_by_day) > 0]:
        first, second = (weighted_ap(yy, draw[dd], ties) for yy, dd, ties in ordered)
        ap.append(second - first)
    return {"overall_auc": np.quantile(auc, [0.025, 0.975]).tolist(),
            "product_w_average_precision": np.quantile(ap, [0.025, 0.975]).tolist()}


def compare(scores: dict, y: np.ndarray, product: np.ndarray) -> dict:
    groups = {"all": np.ones(len(y), dtype=bool), "product_w": product == "W"}
    metrics = {arm: {g: group_metrics(y[mask], p[mask]) for g, mask in groups.items()}
               for arm, p in scores.items()}
    delta = {f"e017_minus_{arm}": {g: {m: metrics["e017"][g][m] - metrics[arm][g][m]
                                         for m in METRICS} for g in groups}
             for arm in ("e001", "e014")}
    return {"metrics": metrics, "delta": delta}


def train_batch(spec: dict, *, data: Path, out: Path, model: dict, stamp: str) -> dict:
    name, begin, end = (spec[k] for k in ("name", "start", "end"))
    core = read_core(data, labelled=True)
    t, target = core[TIME].to_numpy(), core[TARGET].to_numpy()
    fit, valid = t <= begin - GAP, (t >= begin) & (t < end)
    if int(fit.sum()) != spec["train_rows"] or int(target[fit].sum()) != spec["train_positives"]:
        raise ValueError(f"Frozen training roles differ for {name}")
    used = fit | valid
    active = valid[used]
    base = aligned_transactions(data, core).filter(pl.Series(used))
    if base.width != 391:
        raise ValueError("Expected the archived E001 fields")
    X, V, cats, _ = encode(base, active)
    query = core.select(ID, TARGET).filter(pl.Series(valid))
    stream = core.select(ID, TIME, "card1", "addr1").filter(pl.Series(used)).hstack(
        base.select("D1", "TransactionAmt", "C13", PRODUCT),
    ).with_columns((pl.col(TIME) / DAY - pl.col("D1").cast(pl.Float64))
                   .floor().cast(pl.Int32).alias(UID_KEYS[-1]))
    path = out / name
    path.mkdir(exist_ok=True)
    snapshots, checkpoints = {}, {}
    if name != "w0_84":
        _, checkpoints["e001"] = fit_candidate(path, "e001", query, X, V, target[fit], base.columns,
                                                cats, model, None, stamp)
    for arm, keys in (("e014", UID_KEYS), ("e017", (*UID_KEYS, PRODUCT))):
        values = entity_statistics(stream, keys).select(ID, *feature_labels("batch"))
        if not values[ID].equals(stream[ID]):
            raise ValueError("Feature construction changed the frozen spine")
        snapshot = path / f"features-{arm}.parquet"
        if snapshot.exists():
            if not pl.read_parquet(snapshot).equals(values):
                raise ValueError(f"Resumed feature snapshot differs for {name}/{arm}")
        else:
            save_parquet(snapshot, values)
        snapshots[arm] = digest(snapshot)
        extra = values.drop(ID).to_numpy()
        _, checkpoints[arm] = fit_candidate(
            path, arm, query, np.column_stack((X, extra[~active])), np.column_stack((V, extra[active])),
            target[fit], [*base.columns, *FEATURES], cats, model, None, stamp,
        )
    print(f"Finished fitting {name}", flush=True)
    return {"case": spec, "feature_hashes": snapshots, "checkpoints": checkpoints}


def saved_scores(out: Path, run: dict, arm: str) -> pl.DataFrame:
    path = out / run["case"]["name"] / f"{arm}-predictions.parquet"
    if digest(path) != run["checkpoints"][arm]["predictions_sha256"]:
        raise ValueError("Predictions differ from the candidate receipt")
    return pl.read_parquet(path)


def comparative_report(raw: pl.DataFrame, out: Path, runs: list) -> None:
    parent = next(row for row in runs if row["case"]["name"] == "w0_112")
    for run in runs:
        spec = run["case"]
        t = raw[TIME].to_numpy()
        valid = (t >= spec["start"]) & (t < spec["end"])
        query = raw.filter(pl.Series(valid))
        product, y, time = (query[c].to_numpy() for c in (PRODUCT, TARGET, TIME))
        scores = {}
        for arm in ("e001", "e014", "e017"):
            src = parent if arm == "e001" and spec["name"] == "w0_84" else run
            val = saved_scores(out, src, arm).join(query.select(ID), on=ID, how="semi", maintain_order="left")
            if not val.select(ID, TARGET).equals(query.select(ID, TARGET)):
                raise ValueError("Long-batch predictions use different rows or labels")
            scores[arm] = val["prediction"].to_numpy()
        report = compare(scores, y, product)
        report["e017_minus_e014_ci_95"] = bounds(y, scores["e014"], scores["e017"],
                                                (time - spec["start"]) // DAY, product == "W",
                                                spec["windows"] * 28)
        value = report["delta"]["e017_minus_e014"]
        report["two_metric_point_check"] = (value["all"]["roc_auc"] >= 0
                                            and value["product_w"]["average_precision"] >= 0)
        run["overall"] = report
        run["bands"] = {}
        for i in range(spec["windows"]):
            begin = spec["start"] + i * WINDOW
            mask = (time >= begin) & (time < begin + WINDOW)
            run["bands"][f"part_{i + 1}"] = compare({a: p[mask] for a, p in scores.items()},
                                                     y[mask], product[mask])
        print(spec["name"], value, flush=True)


def nested_report(
    raw: pl.DataFrame, out: Path, runs: list, existing: dict, previous_refinement: dict,
) -> dict:
    longer = next(row for row in runs if row["case"]["name"] == "w0_112")
    nested = next(row for row in runs if row["case"]["name"] == "w0_84")
    start = longer["case"]["start"]
    result = {}
    for days in (28, 84):
        selected = raw.filter(pl.col(TIME).is_between(start, start + days * DAY, closed="left"))
        y = selected[TARGET].to_numpy()
        product = selected[PRODUCT].to_numpy() == "W"
        result[str(days)] = {}
        for arm in ("e001", "e014", "e017"):
            if days == 84:
                old = saved_scores(out, longer if arm == "e001" else nested, arm)
            else:
                ref = previous_refinement if arm == "e017" else existing
                path = Path(ref["run_directory"]) / ("refinement" if arm == "e017" else ".") / "earlier0"
                original = (ref["results"][1] if arm == "e017" else ref["cases"][1])["checkpoints"][arm]
                prediction = path / f"{arm}-predictions.parquet"
                if digest(prediction) != original["predictions_sha256"]:
                    raise ValueError("Short-batch comparison prediction changed")
                old = pl.read_parquet(prediction)
            new = saved_scores(out, longer, arm)
            aligned = [p.join(selected.select(ID), on=ID, how="semi", maintain_order="left")
                       for p in (old, new)]
            if any(not p.select(ID, TARGET).equals(selected.select(ID, TARGET)) for p in aligned):
                raise ValueError("Nested batch comparison must use exactly the same scored rows")
            a, b = (p["prediction"].to_numpy() for p in aligned)
            same = bool(np.array_equal(a, b))
            if arm == "e001" and not same:
                raise ValueError("E001 must replay exactly on the matched prefix")
            from_scores = {"short": a, "long112": b}
            metrics = {k: {"all": group_metrics(y, s), "product_w": group_metrics(y[product], s[product])}
                       for k, s in from_scores.items()}
            delta = {g: {m: metrics["long112"][g][m] - metrics["short"][g][m] for m in METRICS}
                     for g in ("all", "product_w")}
            result[str(days)][arm] = {"metrics": metrics, "delta": delta, "exact": same}
    return result


def run(data: Path, out: Path, workers: int) -> None:
    earlier, files = frozen_setup(data)
    existing, refined = read_json(REFERENCE), read_json(REFINEMENT)
    for r, archive in ((existing, REFERENCE), (refined, REFINEMENT)):
        location = Path(r["run_directory"])
        if digest(location / "report.json") != digest(archive) or digest(location / "manifest.json") != r["manifest_sha256"]:
            raise ValueError("Prior run and archive must match")
        if r["manifest"]["model"] != earlier["model"]:
            raise ValueError("Prior models do not match E001")
    cases = []
    for name, previous, length in (("w0_112", 1, 4), ("wm1_140", 0, 5), ("w0_84", 1, 3)):
        source = existing["cases"][previous]
        start = source["case"]["start"]
        cases.append({"name": name, "start": start, "end": start + length * WINDOW, "windows": length,
                      "train_rows": source["train_rows"], "train_positives": source["train_positives"]})
    config = {"driver_sha256": digest(Path(__file__)), "protocol_sha256": digest(PROTOCOL),
              "reference_sha256": digest(REFERENCE), "refinement_sha256": digest(REFINEMENT),
              "source_hashes": {name: digest(Path(name)) for name in (
                  "baseline.py", "parallel_experiments.py", "proxy_behavior_experiment.py",
                  "rolling_diagnostics.py", "rolling_validation.py",
              )},
              "model": earlier["model"], "data_files": files, "versions": earlier["versions"],
              "cases": cases, "replicates": REPLICATES, "seed": SEED}
    path = out / "manifest.json"
    save_json(path, config)
    work = partial(train_batch, data=data, out=out, model=earlier["model"], stamp=digest(path))
    if workers == 1:
        runs = [work(c) for c in cases]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            runs = list(pool.map(work, cases))
    raw = csv_scan(data / "train_transaction.csv").select(ID, TIME, TARGET, PRODUCT).sort(ID).collect()
    comparative_report(raw, out, runs)
    prefixes = nested_report(raw, out, runs, existing, refined)
    save_json(out / "report.json", {"status": "LONG_PROXY_BATCH_COMPLETE", "manifest": config,
                                     "manifest_sha256": digest(path), "run_directory": out.as_posix(),
                                     "runs": runs, "fixed_cutoff_extension": prefixes})
    print(f"Saved {out / 'report.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.resume:
        out = args.resume
        if not out.is_dir() or not out.name.startswith("long-proxy-batch-"):
            parser.error("--resume expects an existing long proxy batch directory")
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        out = Path("artifacts/experiments") / f"long-proxy-batch-{stamp}"
        out.mkdir(parents=True, exist_ok=False)
    print(f"Long proxy batch run: {out}", flush=True)
    run(args.data, out, args.workers)


if __name__ == "__main__":
    main()
