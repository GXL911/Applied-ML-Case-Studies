"""Audit E031 with a drop-only control, fixed-model masking and pair diagnostics."""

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
from card1_frequency_experiment import FREQUENCY, HISTORICAL, RAW
from d15_origin_experiment import day_intervals, metric_rows
from kaggle_e029_submission import unsupported_w
from long_proxy_batch import REPLICATES
from parallel_experiments import UID_KEYS, fit_candidate
from proxy_behavior_experiment import FEATURES, feature_labels
from rolling_diagnostics import SEED, pair_tables
from rolling_validation import DAY, GAP, WINDOW, frozen_setup, read_json, save_json, save_parquet

STUDY = Path("reports/card1_frequency_results.json")
PREFIXES = (200, 300)


def verify_scores(path: Path, receipt: dict, expected: pl.DataFrame) -> np.ndarray:
    if digest(path) != receipt["predictions_sha256"]:
        raise ValueError(f"The archived prediction changed: {path}")
    offered = pl.read_parquet(path)
    if not offered.select(ID, TARGET).equals(expected):
        raise ValueError(f"Archived labels or transaction IDs changed: {path}")
    return offered["prediction"].to_numpy()


def pair_residuals(y: np.ndarray, p: np.ndarray, groups: dict) -> dict:
    if not np.all(np.vstack(list(groups.values())).sum(axis=0) == 1):
        raise ValueError("Pair analysis groups must form a complete partition")
    codes = np.select(list(groups.values()), list(range(len(groups))), default=-1)
    pairs, credit = pair_tables(y, p, codes, len(groups))
    errors = pairs - credit
    names = list(groups)
    return {"pair_counts": pairs.tolist(), "rank_errors_with_half_ties": errors.tolist(), "groups": names,
            "share_errors_by_positive_group": dict(zip(names, (errors.sum(axis=1) / errors.sum()).tolist(), strict=True)),
            "share_errors_both_w": float(errors[:-1, :-1].sum() / errors.sum()),
            "share_errors_cross_w": float((errors[-1, :-1].sum() + errors[:-1, -1].sum()) / errors.sum())}


def run_case(item: dict, study_row: dict, *, data: Path, out: Path, previous_run: Path, model: dict, stamp: str) -> dict:
    case = item["case"]
    name, start, end = (case[k] for k in ("name", "start", "end"))
    tx = read_core(data, labelled=True)
    time, y = tx[TIME].to_numpy(), tx[TARGET].to_numpy()
    fit, val = time <= start - GAP, (time >= start) & (time < end)
    if int(fit.sum()) != case["train_rows"] or int(y[fit].sum()) != case["train_positives"]:
        raise ValueError(f"Archived case membership changed for {name}")
    used = fit | val
    active = val[used]
    expected = tx.select(ID, TARGET).filter(pl.Series(val))
    base = aligned_transactions(data, tx).filter(pl.Series(used))
    w = base["ProductCD"].filter(pl.Series(active)).fill_null("").to_numpy() == "W"
    inherited_names = [*base.columns, *FEATURES]
    if len(inherited_names) != 396:
        raise ValueError("Expected E014 feature width")
    stream = tx.select(ID, TIME, RAW, "addr1").filter(pl.Series(used)).hstack(base.select("D1", "D3", "ProductCD"))
    stream = stream.with_columns((pl.col(TIME) / DAY - pl.col("D1").cast(pl.Float64))
                                 .floor().cast(pl.Int32).alias(UID_KEYS[-1]))
    x, q, _, _ = encode(base, active)
    del base
    ref_dir = Path(item["source"]) / name
    frequency_dir = previous_run / name
    coarse_path, freq_path = ref_dir / item["feature_file"], frequency_dir / "frequency-features.parquet"
    if digest(coarse_path) != item["feature_sha256"] or digest(freq_path) != study_row["features_sha256"]:
        raise ValueError(f"Archived features changed for {name}")
    coarse, freq = pl.read_parquet(coarse_path), pl.read_parquet(freq_path)
    if not coarse[ID].equals(stream[ID]) or not freq[ID].equals(stream[ID]):
        raise ValueError(f"Archived feature IDs changed for {name}")

    mask = unsupported_w(stream, active, coarse)
    block = coarse.select(feature_labels("batch")).to_numpy()
    keep = [i for i, field in enumerate(inherited_names) if field != RAW]
    fields = [inherited_names[i] for i in keep]
    categories = [i for i, field in enumerate(fields) if field in CATEGORIES]
    train, validation = np.column_stack((x, block[~active]))[:, keep], np.column_stack((q, block[active]))[:, keep]
    del x, q
    e014 = verify_scores(ref_dir / "e014-predictions.parquet", item["checkpoint"], expected)
    receipt = study_row["checkpoints"]["e031"]
    e031 = verify_scores(frequency_dir / "e031-predictions.parquet", receipt, expected)
    model_path = frequency_dir / "e031.txt"
    if digest(model_path) != receipt["model_sha256"]:
        raise ValueError("The archived E031 model changed")
    booster = lgb.Booster(model_file=str(model_path))
    f = freq[HISTORICAL].to_numpy()[active]
    if booster.feature_name() != [*fields, FREQUENCY]:
        raise ValueError("Unexpected E031 model input schema")
    query = np.column_stack((validation, f))
    threads = model["n_jobs"]
    if not np.array_equal(booster.predict(query, num_threads=threads), e031):
        raise ValueError("E031 did not exactly reproduce saved predictions")
    masked = query[mask].copy()
    masked[:, -len(FEATURES) - 1] = 0
    masked[:, -len(FEATURES):-1] = np.nan
    adjusted = e031.copy()
    adjusted[mask] = booster.predict(masked, num_threads=threads)
    if not np.array_equal(e031[~mask], adjusted[~mask]):
        raise ValueError("Mask must leave all unselected E031 scores identical")
    scores = {"e014": e014, "e031": e031, "e031_mask": adjusted}
    if "e030" in study_row["checkpoints"]:
        scores["e030"] = verify_scores(frequency_dir / "e030-predictions.parquet", study_row["checkpoints"]["e030"], expected)
    directory = out / name
    directory.mkdir(exist_ok=True)
    scores["e033"], proof = fit_candidate(directory, "e033", expected, train, validation, y[fit], fields, categories,
                                          model, None, stamp)
    for rounds in PREFIXES:
        scores[f"e031_{rounds}"] = booster.predict(query, num_iteration=rounds, num_threads=threads)
    del train, validation, query
    replays = directory / "e031-masked-predictions.parquet"
    saved_trace = expected.with_columns(pl.Series("prediction", adjusted), pl.Series("selected", mask))
    if replays.exists():
        if not saved_trace.equals(pl.read_parquet(replays)):
            raise ValueError("The masked-score checkpoint changed")
    else:
        save_parquet(replays, saved_trace)

    trained, scored = (stream.filter(pl.Series(m)) for m in (~active, active))
    seen = proxy_groups(trained, scored, UID_KEYS)["seen"]
    new_with_peers = ~seen & (block[active, 0] > 0)
    groups = {"w_seen": w & seen, "w_new_with_peer": w & new_with_peers,
              "w_without_history": w & ~seen & ~new_with_peers, "other_products": ~w}
    masks = {"all": np.ones(expected.height, bool), "w": w, **groups, "selected": mask}
    labels = y[val]
    metrics = metric_rows(labels, scores, masks)
    intervals = day_intervals(labels, {"e014": e031, "mask": adjusted, "e033": scores["e033"]},
                              (time[val] - start) // DAY, w, case["windows"] * WINDOW // DAY)
    # The interval helper compares every supplied score vector with its e014 entry, which is E031 here.
    count = int(np.ceil(w.sum() * .01))
    ids = expected[ID].to_numpy()
    head = {a: int(labels[w][np.lexsort((ids[w], -p[w]))[:count]].sum()) for a, p in scores.items()}
    print(name, {a: round(metrics[a]["all"]["roc_auc"], 6) for a in ("e014", "e031", "e031_mask", "e033")}, flush=True)
    return {"case": case, "metrics": metrics, "paired_day_ci_95_vs_e031": intervals,
            "top_one_percent_w": {"rows": count, "positives": head}, "e031_pair_residuals": pair_residuals(labels, e031, groups),
            "e033_checkpoint": proof, "mask_predictions_sha256": digest(replays)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.resume:
        out = args.resume
        if not out.is_dir() or not out.name.startswith("e031-bottleneck-"):
            parser.error("--resume expects an existing e031-bottleneck directory")
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        out = Path("artifacts/experiments") / f"e031-bottleneck-{stamp}"
        out.mkdir(parents=True, exist_ok=False)
    previous, files = frozen_setup(args.data)
    study = read_json(STUDY)
    old_run = Path(study["run_directory"])
    old_manifest = study["manifest"]
    if (study["status"] != "CARD1_FREQUENCY_COMPLETE" or study["candidate"] != "e031"
            or digest(old_run / "report.json") != digest(STUDY)
            or digest(old_run / "manifest.json") != study["manifest_sha256"]
            or any(old_manifest[k] != previous[k] for k in ("data_files", "versions", "model"))):
        raise ValueError("Unexpected archived E031 experiment")
    cases = [*old_manifest["cases"], old_manifest["confirmation_case"]]
    source_files = ("baseline.py", "card1_frequency_experiment.py", "d15_origin_experiment.py",
                    "d3_chain_experiment.py", "kaggle_e029_submission.py", "parallel_experiments.py",
                    "proxy_behavior_experiment.py", "rolling_diagnostics.py", "rolling_validation.py")
    manifest = {"driver_sha256": digest(Path(__file__)), "study_sha256": digest(STUDY), "cases": cases,
                "data_files": files, "model": previous["model"], "versions": previous["versions"],
                "round_prefixes": list(PREFIXES), "bootstrap": {"seed": SEED, "draws": REPLICATES},
                "related_source_sha256": {p: digest(Path(p)) for p in source_files}}
    path = out / "manifest.json"
    save_json(path, manifest)
    print(f"E031 bottleneck audit: {out}", flush=True)
    work = partial(run_case, data=args.data, out=out, previous_run=old_run, model=previous["model"], stamp=digest(path))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(work, cases, [*study["screen"], study["confirmation"]]))
    save_json(out / "report.json", {"status": "E031_BOTTLENECK_COMPLETE", "manifest_sha256": digest(path),
                                     "run_directory": out.as_posix(), "manifest": manifest, "results": results})
    print(f"Saved {out / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
