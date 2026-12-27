"""Compare equal-sized training histories and two separate UID refinements."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import partial
from hashlib import sha256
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
    read_core,
)
from parallel_experiments import UID_KEYS, fit_candidate
from proxy_behavior_experiment import (
    FEATURES,
    METRICS,
    entity_statistics,
    feature_labels,
)
from rolling_diagnostics import day_bootstrap
from rolling_validation import (
    DAY,
    GAP,
    WINDOW,
    frozen_setup,
    read_json,
    save_json,
    save_parquet,
)

REFERENCE = Path("reports/proxy_validation_extension_results.json")
PROTOCOL = Path("reports/PROXY_REFINEMENT_PROTOCOL.md")
FUTURE = 14 * DAY
PRODUCT = "ProductCD"
REFINEMENTS = {"e017": (True, False), "e018": (False, True), "e019": (True, True)}
FACTORS = {
    "e017_minus_e014": {"e017": 1, "e014": -1},
    "e018_minus_e014": {"e018": 1, "e014": -1},
    "e019_minus_e014": {"e019": 1, "e014": -1},
    "interaction": {"e019": 1, "e018": -1, "e017": -1, "e014": 1},
}
HISTORY = {
    "e006_minus_e001": {"e006": 1, "e001": -1},
    "recent_minus_older_equal": {"recent-equal": 1, "older-equal": -1},
    "e001_minus_recent_equal": {"e001": 1, "recent-equal": -1},
    "recent_equal_minus_e006": {"recent-equal": 1, "e006": -1},
}


def capped_statistics(stream: pl.DataFrame, keys: tuple[str, ...], horizon: int) -> pl.DataFrame:
    """Aggregate all earlier rows and following rows up to an inclusive cutoff."""
    if horizon < 0:
        raise ValueError("The future horizon must be nonnegative")
    key_time = [*keys, TIME]
    events = stream.select(
        *key_time,
        pl.when(pl.col("TransactionAmt").is_finite() & (pl.col("TransactionAmt") >= 0))
        .then(pl.col("TransactionAmt").cast(pl.Float64)).alias("amount"),
        pl.when(pl.col("C13").is_finite()).then(pl.col("C13")).alias("c13"),
    ).drop_nulls(key_time)
    firsts = (
        events.drop_nulls("c13").group_by(*keys, "c13")
        .agg(pl.col(TIME).unique().sort().head(2).alias("first_two"))
        .with_columns(pl.col("first_two").list.first().alias(TIME),
                      pl.col("first_two").list.get(1, null_on_oob=True).alias("next_second"))
        .group_by(key_time).agg(
            pl.len().cast(pl.Int64).alias("distinct_new"),
            (pl.col("next_second").is_null() | (pl.col("next_second") > pl.col(TIME) + horizon))
            .sum().cast(pl.Int64).alias("distinct_only_now"),
        )
    )
    names = ("events", "amount_n", "amount_sum", "amount_sq", "distinct_new")
    buckets = (
        events.group_by(key_time).agg(
            pl.len().cast(pl.Int64).alias("events"),
            pl.col("amount").count().cast(pl.Int64).alias("amount_n"),
            pl.col("amount").sum().alias("amount_sum"),
            pl.col("amount").pow(2).sum().alias("amount_sq"),
        ).join(firsts, on=key_time, how="left", validate="1:1")
        .with_columns(pl.col("distinct_new", "distinct_only_now").fill_null(0))
        .sort(key_time)
        .with_columns(
            ((pl.col(TIME) - pl.col(TIME).shift(1).over(*keys)) / DAY).alias("previous_days"),
            (pl.col(TIME) + horizon).alias("cutoff"),
            *(pl.col(n).cum_sum().over(*keys).alias(f"cumulative_{n}") for n in names),
        )
    )
    prefix = buckets.select(*keys, pl.col(TIME).alias("lookup_second"),
                            *(f"cumulative_{n}" for n in names))
    current = buckets.select(*key_time, "cutoff", "previous_days", "distinct_only_now", *names[:-1])
    current = current.join_asof(prefix, left_on="cutoff", right_on="lookup_second", by=list(keys),
                                strategy="backward", check_sortedness=False)
    n = pl.col("cumulative_amount_n") - pl.col("amount_n")
    mean = (pl.col("cumulative_amount_sum") - pl.col("amount_sum")) / n
    variance = ((pl.col("cumulative_amount_sq") - pl.col("amount_sq")) / n
                - mean.pow(2)).clip(lower_bound=0)
    distinct = pl.col("cumulative_distinct_new") - pl.col("distinct_only_now")
    values = (pl.col("cumulative_events") - pl.col("events"), pl.col("previous_days"),
              pl.when(n >= 1).then(mean), pl.when(n >= 2).then(variance.sqrt()),
              pl.when(distinct >= 1).then(distinct))
    buckets_out = current.select(
        *key_time, *(expr.cast(pl.Float32).alias(f) for expr, f in
                     zip(values, feature_labels("batch"), strict=True)),
    )
    return stream.select(ID, *key_time).join(buckets_out, on=key_time, how="left",
                                             validate="m:1", maintain_order="left").drop(key_time)


def history_masks(core: pl.DataFrame, start: int, eligible: np.ndarray) -> dict:
    t, ids = core[TIME].to_numpy(), core[ID].to_numpy()
    older = t <= start - GAP - WINDOW
    n = int(older.sum())
    if not n or n > eligible.sum() or (older & ~eligible).any():
        raise ValueError("The earlier cutoff must be a nonempty subset of eligible training")
    order = np.lexsort((ids, t))
    selected = order[eligible[order]][-n:]
    recent = np.zeros(len(ids), dtype=bool)
    recent[selected] = True
    return {"older-equal": older, "recent-equal": recent}


def load_controls(source: Path, case: dict, expected: pl.DataFrame, arms: tuple) -> dict:
    predictions = {}
    for arm in arms:
        path = source / case["case"]["name"] / f"{arm}-predictions.parquet"
        saved = pl.read_parquet(path)
        if (digest(path) != case["checkpoints"][arm]["predictions_sha256"]
                or not saved.select(ID, TARGET).equals(expected)):
            raise ValueError(f"The frozen control changed for {case['case']['name']}/{arm}")
        predictions[arm] = saved["prediction"].to_numpy()
    return predictions


def report_sections(
    query: pl.DataFrame, start: int, stop: int, product_w: np.ndarray,
    scores: dict, formula: dict,
) -> dict:
    t, y = query[TIME].to_numpy(), query[TARGET].to_numpy()
    sections = {"overall": (start, stop)}
    if stop - start > WINDOW:
        sections.update({f"w{i + 1}": (start + i * WINDOW, start + (i + 1) * WINDOW)
                         for i in range(3)})
    reports = {}
    for name, (lo, hi) in sections.items():
        keep = (t >= lo) & (t < hi)
        scopes = {"all": keep, "product_w": keep & product_w}
        metric = {arm: {g: group_metrics(y[m], score[m]) for g, m in scopes.items()}
                  for arm, score in scores.items()}
        changes = {}
        for comparison, terms in formula.items():
            value = {g: {k: float(sum(c * metric[a][g][k] for a, c in terms.items()))
                         for k in METRICS} for g in scopes}
            bounds = {}
            if hi - lo == WINDOW and len(terms) == 2:
                new = next(a for a, c in terms.items() if c == 1)
                old = next(a for a, c in terms.items() if c == -1)
                bounds = {g: day_bootstrap(y[m], scores[old][m], scores[new][m], (t[m] - lo) // DAY)
                          for g, m in scopes.items()}
            changes[comparison] = {"delta": value, "conditional_day_ci_95": bounds}
        reports[name] = {"models": metric, "contrasts": changes}
    return reports


def history_job(
    core: pl.DataFrame, source: Path, case: dict, out: Path, data: Path,
    start: int, eligible: np.ndarray, valid: np.ndarray, model: dict, config: str,
) -> tuple[dict, dict]:
    query = core.filter(pl.Series(valid))
    scores = load_controls(source, case, query.select(ID, TARGET), ("e001", "e006"))
    base = aligned_transactions(data, core)
    masks = history_masks(core, start, eligible)
    labels = core[TARGET].to_numpy()
    receipts = {}
    for arm, chosen in masks.items():
        used = chosen | valid
        frame = base.filter(pl.Series(used))
        X, V, categories, _ = encode(frame, valid[used])
        scores[arm], receipts[arm] = fit_candidate(out, arm, query.select(ID, TARGET), X, V,
                                                  labels[chosen], frame.columns, categories, model,
                                                  None, config)
    t, ids = core[TIME].to_numpy(), core[ID].to_numpy()
    extra = {arm: {"rows": int(selected.sum()), "positives": int(labels[selected].sum()),
                   "median_age_days": float(np.median((start - t[selected]) / DAY)),
                   "id_sha256": sha256(ids[selected].tobytes()).hexdigest()}
             for arm, selected in {"full": eligible, **masks}.items()}
    return scores, {"training": extra, "checkpoints": receipts,
                    "overlap": int((masks["older-equal"] & masks["recent-equal"]).sum())}


def refinement_job(
    core: pl.DataFrame, source: Path, case: dict, out: Path, data: Path,
    eligible: np.ndarray, valid: np.ndarray, model: dict, config: str,
) -> tuple[dict, dict]:
    used = eligible | valid
    active = valid[used]
    expected = core.select(ID, TARGET).filter(pl.Series(valid))
    scores = load_controls(source, case, expected, ("e001", "e014"))
    base = aligned_transactions(data, core).filter(pl.Series(used))
    X, V, categories, _ = encode(base, active)
    target = core[TARGET].to_numpy()[eligible]
    stream = core.select(ID, TIME, "card1", "addr1").filter(pl.Series(used)).hstack(
        base.select("D1", "TransactionAmt", "C13", PRODUCT),
    ).with_columns((pl.col(TIME) / DAY - pl.col("D1").cast(pl.Float64))
                   .floor().cast(pl.Int32).alias(UID_KEYS[-1]))
    old_features = source / case["case"]["name"] / "features-anchor-batch.parquet"
    if digest(old_features) != case["feature_hash"]:
        raise ValueError("E014 feature snapshot changed")
    old_frame = pl.read_parquet(old_features)
    if not old_frame[ID].equals(stream[ID]):
        raise ValueError("The original feature spine differs")

    def support(frame: pl.DataFrame) -> dict:
        count = frame[feature_labels("batch")[0]].filter(pl.Series(active))
        return {"rows_with_peer": int((count > 0).sum()), "rows_with_complete_key": int(count.len() - count.null_count())}

    checkpoints, hashes, peer_support = {}, {}, {"e014": support(old_frame)}
    for arm, (with_product, capped) in REFINEMENTS.items():
        keys = (*UID_KEYS, PRODUCT) if with_product else UID_KEYS
        frame = capped_statistics(stream, keys, FUTURE) if capped else entity_statistics(stream, keys)
        frame = frame.select(ID, *feature_labels("batch"))
        if not frame[ID].equals(stream[ID]):
            raise ValueError("Candidate features changed row identity")
        path = out / f"features-{arm}.parquet"
        if path.exists():
            if not pl.read_parquet(path).equals(frame):
                raise ValueError(f"Resumed feature snapshot changed for {arm}")
        else:
            save_parquet(path, frame)
        hashes[arm], peer_support[arm] = digest(path), support(frame)
        extra = frame.drop(ID).to_numpy()
        scores[arm], checkpoints[arm] = fit_candidate(
            out, arm, expected, np.column_stack((X, extra[~active])),
            np.column_stack((V, extra[active])), target, [*base.columns, *FEATURES], categories,
            model, None, config,
        )
    return scores, {"checkpoints": checkpoints, "feature_hashes": hashes, "validation_support": peer_support}


def evaluate(job: tuple, *, data: Path, source: Path, out: Path, model: dict, config: str) -> dict:
    name, case = job
    spec = case["case"]
    start, stop = spec["start"], spec["end"]
    core = read_core(data, labelled=True)
    t = core[TIME].to_numpy()
    eligible, valid = t <= start - GAP, (t >= start) & (t < stop)
    expect = case["overall"]["metrics"]["e001"]["all"]
    if eligible.sum() != case["train_rows"] or valid.sum() != expect["rows"]:
        raise ValueError("The comparison must use the archived training and validation roles")
    directory = out / name / spec["name"]
    directory.mkdir(parents=True, exist_ok=True)
    if name == "history":
        p, extra = history_job(core, source, case, directory, data, start, eligible, valid, model, config)
        contrasts = HISTORY
    else:
        p, extra = refinement_job(core, source, case, directory, data, eligible, valid, model, config)
        contrasts = FACTORS
    query = core.filter(pl.Series(valid))
    product = (
        pl.scan_csv(data / "train_transaction.csv").select(ID, PRODUCT).sort(ID).collect()
    )
    if not product[ID].equals(core[ID]):
        raise ValueError("Products did not align to the frozen spine")
    w = product[PRODUCT].filter(pl.Series(valid)).fill_null("").to_numpy() == "W"
    sections = report_sections(query, start, stop, w, p, contrasts)
    print(name, spec["name"], {a: round(m["all"]["roc_auc"], 6)
                               for a, m in sections["overall"]["models"].items()}, flush=True)
    return {"study": name, "case": spec, "sections": sections, **extra}


def run(data: Path, out: Path, workers: int) -> None:
    baseline, files = frozen_setup(data)
    prior = read_json(REFERENCE)
    source = Path(prior["run_directory"])
    if (digest(source / "report.json") != digest(REFERENCE)
            or digest(source / "manifest.json") != prior["manifest_sha256"]
            or prior["manifest"]["model"] != baseline["model"]):
        raise ValueError("Expected the original validation extension")
    selected = [c for c in prior["cases"] if c["case"]["name"] in ("earlier0", "long84")]
    if [c["case"]["name"] for c in selected] != ["earlier0", "long84"]:
        raise ValueError("Expected W0 and Long84")
    config = {"driver_sha256": digest(Path(__file__)), "protocol_sha256": digest(PROTOCOL),
              "extension_sha256": digest(REFERENCE), "data_files": files, "model": baseline["model"],
              "versions": baseline["versions"], "cases": [c["case"] for c in selected],
              "future_limit_seconds": FUTURE, "refinements": {a: list(x) for a, x in REFINEMENTS.items()},
              "source_hashes": {name: digest(Path(name)) for name in (
                  "baseline.py", "parallel_experiments.py", "rolling_diagnostics.py",
                  "proxy_behavior_experiment.py", "extend_proxy_validation.py", "rolling_validation.py",
              )}}
    path = out / "manifest.json"
    save_json(path, config)
    plan = [(name, case) for case in selected for name in ("history", "refinement")]
    work = partial(evaluate, data=data, source=source, out=out, model=baseline["model"], config=digest(path))
    if workers == 1:
        rows = [work(job) for job in plan]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(work, plan))
    save_json(out / "report.json", {"status": "PROXY_REFINEMENT_COMPLETE", "manifest": config,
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
        if not out.is_dir() or not out.name.startswith("proxy-refinement-"):
            parser.error("--resume expects an existing proxy-refinement directory")
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        out = Path("artifacts/experiments") / f"proxy-refinement-{stamp}"
        out.mkdir(parents=True, exist_ok=False)
    print(f"Proxy refinement run: {out}", flush=True)
    run(args.data, out, args.workers)


if __name__ == "__main__":
    main()
