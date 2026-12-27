"""Run six E031 controls, adapt two follow-ups and review finalists at W3."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from baseline import CATEGORIES, ID, TARGET, TIME, aligned_transactions, digest, encode, proxy_groups, read_core
from card1_frequency_experiment import FREQUENCY, HISTORICAL
from d15_origin_experiment import day_intervals, metric_rows
from e031_bottleneck_audit import verify_scores
from parallel_experiments import HALF_LIFE, UID_KEYS, fit_candidate, recency_weights
from proxy_behavior_experiment import FEATURES, feature_labels
from rolling_validation import DAY, GAP, frozen_setup, read_json, save_json, save_parquet

PROTOCOL = Path("reports/E031_ADAPTIVE_PROTOCOL.md")
STUDY = Path("reports/card1_frequency_results.json")
W3 = Path("reports/e031_w3_review.json")
FIELDS = ("addr1", "card2")
MIN_COUNT = 20
FAMILIES = {"addr1": ("e034", "e035"), "card2": ("e036", "e037"), "model": ("e038", "e039")}


def recipe(*, drop=(), frequency=(), recency=False, cat_smooth=None, rare=()) -> dict:
    return {"drop": list(drop), "frequency": list(frequency), "recency": recency,
            "cat_smooth": cat_smooth, "rare": list(rare)}


FIRST = {
    "e034": recipe(drop=("addr1",)),
    "e035": recipe(drop=("addr1",), frequency=("addr1",)),
    "e036": recipe(drop=("card2",)),
    "e037": recipe(drop=("card2",), frequency=("card2",)),
    "e038": recipe(recency=True),
    "e039": recipe(cat_smooth=40),
}


def category_support(base: pl.DataFrame, active: np.ndarray) -> pl.DataFrame:
    frame = base.select(FIELDS).with_columns(pl.Series("fit", ~active).cast(pl.Int64))
    return frame.select(
        *(pl.when(pl.col(field).is_not_null()).then(pl.col("fit").sum().over(field)).alias(field) for field in FIELDS),
    )


def read_cases() -> tuple[list, dict]:
    study, late = read_json(STUDY), read_json(W3)
    root, w3_root = Path(study["run_directory"]), Path(late["directory"])
    if (digest(root / "report.json") != digest(STUDY)
            or digest(root / "manifest.json") != study["manifest_sha256"]
            or digest(w3_root / "report.json") != late["report_sha256"]
            or read_json(w3_root / "report.json") != late["prefix_review"]):
        raise ValueError("Archived E031 reports changed")
    plan = [*study["manifest"]["cases"], study["manifest"]["confirmation_case"]]
    rows = [*study["screen"], study["confirmation"]]
    cases = [{"ref": c, "e031_run": root.as_posix(), "row": r} for c, r in zip(plan, rows, strict=True)
             if c["case"]["name"] in ("w0_112", "wm1_140", "long84")]
    latest = {"ref": read_json(w3_root / "manifest.json")["case"], "e031_run": w3_root.as_posix(),
              "row": late["prefix_review"]["w3"]}
    return cases, latest


def evaluate(item: dict, *, data: Path, out: Path, plans: dict, params: dict, stamp: str, late: bool = False) -> dict:
    ref, archived = item["ref"], item["row"]
    case = ref["case"]
    name, start, end = (case[k] for k in ("name", "start", "end"))
    core = read_core(data, labelled=True)
    time, y = core[TIME].to_numpy(), core[TARGET].to_numpy()
    fit, val = time <= start - GAP, (time >= start) & (time < end)
    if (int(fit.sum()), int(y[fit].sum())) != (case["train_rows"], case["train_positives"]):
        raise ValueError(f"Training roles changed for {name}")
    used = fit | val
    active = val[used]
    base = aligned_transactions(data, core).filter(pl.Series(used))
    fields = [*base.columns, *FEATURES]
    keep = [i for i, col in enumerate(fields) if col != "card1"]
    names = [fields[i] for i in keep] + [FREQUENCY]
    if len(names) != 396:
        raise ValueError("Unexpected E031 feature set")
    expected = core.select(ID, TARGET).filter(pl.Series(val))
    active_w = base["ProductCD"].filter(pl.Series(active)).fill_null("").to_numpy() == "W"
    stream = core.select(ID, TIME, "card1", "addr1").filter(pl.Series(used)).hstack(base.select("D1"))
    stream = stream.with_columns((pl.col(TIME) / DAY - pl.col("D1").cast(pl.Float64))
                                 .floor().cast(pl.Int32).alias(UID_KEYS[-1]))
    support = category_support(base, active)
    rare_codes = {field: base[field].filter(pl.Series(~active)).drop_nulls().n_unique() for field in FIELDS}
    X, Q, _, _ = encode(base, active)
    del base
    e031_dir, ref_dir = Path(item["e031_run"]) / name, Path(ref["source"]) / name
    coarse_path, freq_path = ref_dir / ref["feature_file"], e031_dir / "frequency-features.parquet"
    if digest(coarse_path) != ref["feature_sha256"] or digest(freq_path) != archived["features_sha256"]:
        raise ValueError(f"E031 inputs changed for {name}")
    coarse, freq = pl.read_parquet(coarse_path), pl.read_parquet(freq_path)
    if not coarse[ID].equals(stream[ID]) or not freq[ID].equals(stream[ID]):
        raise ValueError("Feature transaction order changed")
    old = coarse.select(feature_labels("batch")).to_numpy()
    counts = freq[HISTORICAL].to_numpy()
    X = np.column_stack((np.column_stack((X, old[~active]))[:, keep], counts[~active]))
    Q = np.column_stack((np.column_stack((Q, old[active]))[:, keep], counts[active]))
    control = archived["checkpoints"]["e031"]
    prediction = verify_scores(e031_dir / "e031-predictions.parquet", control, expected)
    booster_path = e031_dir / "e031.txt"
    if digest(booster_path) != control["model_sha256"]:
        raise ValueError("Archived E031 model changed")
    booster = lgb.Booster(model_file=str(booster_path))
    if booster.feature_name() != names or not np.array_equal(
        booster.predict(Q, num_threads=params["n_jobs"]), prediction,
    ):
        raise ValueError("E031 control did not exactly replay")

    directory = out / name
    directory.mkdir(exist_ok=True)
    snapshot = directory / "category-support.parquet"
    trace = stream.select(ID).hstack(support)
    if snapshot.exists():
        if not pl.read_parquet(snapshot).equals(trace):
            raise ValueError("Category-support checkpoint changed")
    else:
        save_parquet(snapshot, trace)
    frequencies, rare_rows = {}, {}
    for field in FIELDS:
        total = np.asarray(support[field].to_numpy(), dtype=np.float64)
        frequencies[field] = np.log1p(total - (~active)).astype(np.float32)
        rare_rows[field] = np.isfinite(total) & (total < MIN_COUNT)
    scores, checkpoints, prefixes = {"e031": prediction}, {}, {}
    if late:
        prefixes["e031"] = booster.predict(Q, num_iteration=300, num_threads=params["n_jobs"])
    for a, settings in plans.items():
        sites = [i for i, col in enumerate(names) if col not in settings["drop"]]
        columns = [names[i] for i in sites]
        new_train, new_test = X, Q
        if settings["drop"] or settings["rare"]:
            new_train, new_test = X[:, sites], Q[:, sites]
        for field in settings["rare"]:
            index = columns.index(field)
            new_train[rare_rows[field][~active], index] = rare_codes[field]
            new_test[rare_rows[field][active], index] = rare_codes[field]
        if settings["frequency"]:
            f = np.column_stack([frequencies[c] for c in settings["frequency"]])
            new_train = np.column_stack((new_train, f[~active]))
            new_test = np.column_stack((new_test, f[active]))
            columns += [f"{c}_log_frequency" for c in settings["frequency"]]
        categories = [i for i, col in enumerate(columns) if col in CATEGORIES]
        model = params if settings["cat_smooth"] is None else {**params, "cat_smooth": settings["cat_smooth"]}
        weights = recency_weights(time[fit]) if settings["recency"] else None
        print(f"Fitting {name}/{a}", flush=True)
        scores[a], checkpoints[a] = fit_candidate(
            directory, a, expected, new_train, new_test, y[fit], columns, categories, model, weights, stamp,
        )
        if late:
            saved = lgb.Booster(model_file=str(directory / f"{a}.txt"))
            prefixes[a] = saved.predict(new_test, num_iteration=300, num_threads=params["n_jobs"])
        del new_train, new_test

    train_keys, val_keys = (stream.filter(pl.Series(mask)) for mask in (~active, active))
    unseen = proxy_groups(train_keys, val_keys, UID_KEYS)["unseen_complete"] & (old[active, 0] > 0)
    masks = {"all": np.ones(expected.height, bool), "w": active_w, "w_new_with_peer": active_w & unseen}
    labels = y[val]
    metrics = metric_rows(labels, scores, masks)
    cap = int(np.ceil(active_w.sum() * .01))
    ids = expected[ID].to_numpy()[active_w]
    head = {a: int(labels[active_w][np.lexsort((ids, -p[active_w]))[:cap]].sum()) for a, p in scores.items()}
    result = {"case": case, "metrics": metrics, "checkpoints": checkpoints, "support_sha256": digest(snapshot),
              "top_one_percent_w": {"rows": cap, "positives": head}}
    if late:
        aliases = {"e014": prediction, **{a: scores[a] for a in plans}}
        result["conditional_day_ci_95"] = day_intervals(labels, aliases, (time[val] - start) // DAY, active_w, 28)
        result["prefix_300_metrics"] = metric_rows(labels, prefixes, masks)
    print(name, {a: round(v["all"]["roc_auc"], 6) for a, v in metrics.items()}, flush=True)
    return result


def summarize(rows: list, plans: dict) -> dict:
    results = {}
    for a in plans:
        auc, ap = [], []
        for row in rows:
            m = row["metrics"]
            auc.append(m[a]["all"]["roc_auc"] - m["e031"]["all"]["roc_auc"])
            ap.append(m[a]["w"]["average_precision"] - m["e031"]["w"]["average_precision"])
        avg_auc, avg_ap = float(np.mean(auc)), float(np.mean(ap))
        results[a] = {"auc_lifts": auc, "w_ap_lifts": ap, "mean_auc_lift": avg_auc, "mean_w_ap_lift": avg_ap,
                      "eligible": sum(x > 0 for x in auc) >= 2 and avg_auc > 0 and min(auc) > -0.003
                      and avg_ap > -0.006 and min(ap) > -0.015}
    return results


def followup(summary: dict) -> tuple[dict, dict]:
    winners = {}
    for group, candidates in FAMILIES.items():
        acceptable = [a for a in candidates if summary[a]["eligible"]]
        winners[group] = max(acceptable, key=lambda a: summary[a]["mean_auc_lift"], default=None)
    ranked = sorted((a for a in winners.values() if a), key=lambda a: -summary[a]["mean_auc_lift"])
    missing = [field for field in FIELDS if winners[field] is None] or list(FIELDS)
    if len(ranked) >= 2:
        lhs, rhs = (FIRST[a] for a in ranked[:2])
        first = recipe(drop=lhs["drop"] + rhs["drop"], frequency=lhs["frequency"] + rhs["frequency"],
                       recency=lhs["recency"] or rhs["recency"], cat_smooth=lhs["cat_smooth"] or rhs["cat_smooth"])
    else:
        first = recipe(frequency=missing)
    return {"e040": first, "e041": recipe(rare=missing)}, {"family_winners": winners, "ranked_winners": ranked}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.resume:
        out = args.resume
        if not out.is_dir() or not out.name.startswith("e031-adaptive-"):
            parser.error("--resume expects an existing e031-adaptive directory")
    else:
        out = Path("artifacts/experiments") / f"e031-adaptive-{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}Z"
        out.mkdir(parents=True, exist_ok=False)
    previous, files = frozen_setup(args.data)
    cases, latest = read_cases()
    manifest = {"driver_sha256": digest(Path(__file__)), "protocol_sha256": digest(PROTOCOL),
                "references": {p.as_posix(): digest(p) for p in (STUDY, W3)},
                "source_sha256": {p: digest(Path(p)) for p in (
                    "baseline.py", "card1_frequency_experiment.py", "d15_origin_experiment.py",
                    "e031_bottleneck_audit.py", "parallel_experiments.py", "proxy_behavior_experiment.py",
                    "rolling_validation.py",
                )}, "data_files": files, "model": previous["model"], "versions": previous["versions"],
                "half_life_seconds": HALF_LIFE, "min_category_count": MIN_COUNT,
                "first_plans": FIRST, "cases": cases, "w3_case": latest}
    path = out / "manifest.json"
    save_json(path, manifest)
    print(f"E031 adaptive run: {out}", flush=True)
    work = partial(evaluate, data=args.data, out=out, params=previous["model"], stamp=digest(path))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        first = list(pool.map(partial(work, plans=FIRST), cases))
        first_summary = summarize(first, FIRST)
        second_plans, choices = followup(first_summary)
        save_json(out / "stage1.json", {"results": first, "summary": first_summary,
                                      "followup_plans": second_plans, "choices": choices})
        print("Adaptive follow-up", second_plans, "after", choices, flush=True)
        second = list(pool.map(partial(work, plans=second_plans), cases))
    second_summary = summarize(second, second_plans)
    combined = first_summary | second_summary
    rank = sorted(combined, key=lambda a: (-combined[a]["mean_auc_lift"], a))
    eligible = [a for a in rank if combined[a]["eligible"]]
    finalist_names = eligible[:2] or rank[:1]
    all_plans = FIRST | second_plans
    finalists = {a: all_plans[a] for a in finalist_names}
    selected_path = out / "selection.json"
    save_json(selected_path, {"summary": combined, "rank": rank, "eligible": eligible, "finalists": finalists})
    print("W3 finalists", finalists, flush=True)
    review = work(latest, plans=finalists, late=True)
    prediction_count = sum(len(r["checkpoints"]) for r in [*first, *second, review])
    save_json(out / "report.json", {"status": "E031_ADAPTIVE_COMPLETE", "run_directory": out.as_posix(),
                                     "manifest_sha256": digest(path), "stage1": first, "stage2": second,
                                     "summary": combined, "followup_plans": second_plans, "choices": choices,
                                     "selection_sha256": digest(selected_path), "w3_finalists": finalist_names,
                                     "w3_review": review, "fits": prediction_count})
    print(f"Saved {out / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
