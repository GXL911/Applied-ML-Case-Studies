"""Locate E040 ranking errors and test a fixed E039 rank blend."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata

from baseline import ID, TARGET, TIME, csv_scan, digest
from d15_origin_experiment import day_intervals, metric_rows
from e031_bottleneck_audit import verify_scores
from parallel_experiments import UID_KEYS
from rolling_diagnostics import pair_tables
from rolling_validation import DAY, GAP, frozen_setup, read_json, save_json

STUDY = Path("reports/e031_adaptive_results.json")
HEAD = Path("reports/e040_head_review.json")
SCORES = Path("reports/kaggle_e036_e039_e040_scores.json")
ANCHOR = UID_KEYS[-1]
SHARE_E039 = .25
HOUR = 3600


def groups(train: pl.DataFrame, query: pl.DataFrame) -> tuple[dict, np.ndarray, np.ndarray]:
    known = train.select(UID_KEYS).drop_nulls().unique().with_columns(pl.lit(True).alias("known"))
    by_second = query.select(*UID_KEYS, TIME).drop_nulls(UID_KEYS).unique().sort(*UID_KEYS, TIME)
    by_second = by_second.with_columns(
        pl.col(TIME).shift(1).over(*UID_KEYS).alias("prior"),
        pl.col(TIME).shift(-1).over(*UID_KEYS).alias("next"),
    )
    context = query.select(ID, *UID_KEYS, TIME, "ProductCD").join(
        known, on=UID_KEYS, how="left", validate="m:1", maintain_order="left",
    ).join(by_second, on=[*UID_KEYS, TIME], how="left", validate="m:1", maintain_order="left")
    if not context[ID].equals(query[ID]):
        raise ValueError("The cohort join changed validation row order")
    was_seen = context["known"].fill_null(False).to_numpy()
    w = context["ProductCD"].fill_null("").to_numpy() == "W"
    earlier, later = (context[c].is_not_null().to_numpy() for c in ("prior", "next"))
    new = w & ~was_seen & (earlier | later)
    partition = {"w_seen": w & was_seen, "w_new_with_peer": new,
                 "w_without_history": w & ~was_seen & ~new, "other_products": ~w}
    detailed = {**partition, "w_new_prior_only": new & earlier & ~later, "w_new_later_only": new & later & ~earlier,
                "w_new_both": new & earlier & later}
    near = context.select(((pl.col("next") - pl.col(TIME)) <= HOUR).fill_null(False)).to_series().to_numpy()
    return detailed, new & near, w


def residual(y: np.ndarray, predictions: np.ndarray, partition: dict) -> dict:
    labels = list(partition)
    codes = np.select(list(partition.values()), list(range(len(labels))), default=-1)
    if not np.all(np.vstack(list(partition.values())).sum(axis=0) == 1):
        raise ValueError("Expected disjoint pair cohorts")
    pairs, ordered = pair_tables(y, predictions, codes, len(labels))
    misses = pairs - ordered
    return {"group_order": labels, "n_pairs": pairs.tolist(), "pair_errors_half_tie": misses.tolist(),
            "loss_by_positive_group": dict(zip(labels, (misses.sum(axis=1) / pairs.sum()).tolist(), strict=True)),
            "share_of_errors_by_positive_group": dict(zip(labels, (misses.sum(axis=1) / misses.sum()).tolist(), strict=True)),
            "within_w_error_share": float(misses[:-1, :-1].sum() / misses.sum())}


def audit(data: Path, out: Path) -> None:
    previous, files = frozen_setup(data)
    study, head, scored = (read_json(path) for path in (STUDY, HEAD, SCORES))
    run, head_run = Path(study["run_directory"]), Path(head["directory"])
    source = read_json(run / "manifest.json")
    if (digest(run / "report.json") != digest(STUDY) or digest(run / "manifest.json") != study["manifest_sha256"]
            or digest(head_run / "report.json") != digest(HEAD)
            or digest(head_run / "manifest.json") != head["manifest_sha256"]
            or read_json(head_run / "manifest.json")["parent_report_sha256"] != digest(STUDY)
            or source["data_files"] != files):
        raise ValueError("Archived E040 studies changed")
    score = scored["submissions"]["e040"]
    saved = Path(scored["run_directory"])
    if (score["ref"] != 59168114 or score["status"] != "SubmissionStatus.COMPLETE"
            or digest(saved / "e040.txt") != score["model_sha256"]
            or digest(saved / "e040.csv") != score["csv_sha256"]):
        raise ValueError("The scored E040 baseline is not intact")
    manifest = {"driver_sha256": digest(Path(__file__)), "data_files": files, "versions": previous["versions"],
                "references": {p.as_posix(): digest(p) for p in (STUDY, HEAD, SCORES)},
                "control_submission_ref": score["ref"], "score_blend_e039_share": SHARE_E039,
                "near_peer_seconds": HOUR, "gap_seconds": GAP,
                "dependencies": {p: digest(Path(p)) for p in ("baseline.py", "d15_origin_experiment.py",
                                 "e031_bottleneck_audit.py", "parallel_experiments.py", "rolling_diagnostics.py")}}
    path = out / "manifest.json"
    save_json(path, manifest)
    raw = (csv_scan(data / "train_transaction.csv").select(ID, TIME, TARGET, "card1", "addr1", "D1", "ProductCD")
           .sort(ID).collect().with_columns((pl.col(TIME) / DAY - pl.col("D1").cast(pl.Float64)).floor()
                                            .cast(pl.Int32).alias(ANCHOR)))

    rows = []
    initial = zip(source["cases"], study["stage1"], study["stage2"], strict=True)
    archived = [*initial, (source["w3_case"], head["w3_smoothing"], study["w3_review"])]
    for item, smooth, combined in archived:
        spec = item["ref"]["case"]
        name, start, stop = (spec[k] for k in ("name", "start", "end"))
        tr = raw.filter(pl.col(TIME) <= start - GAP)
        val = raw.filter(pl.col(TIME).is_between(start, stop, closed="left"))
        if (tr.height, tr[TARGET].sum()) != (spec["train_rows"], spec["train_positives"]):
            raise ValueError(f"Validation membership changed for {name}")
        expected = val.select(ID, TARGET)
        p0 = verify_scores(Path(item["e031_run"]) / name / "e031-predictions.parquet",
                           item["row"]["checkpoints"]["e031"], expected)
        p39 = verify_scores((head_run if name == "w3" else run) / name / "e039-predictions.parquet",
                            smooth["checkpoints"]["e039"], expected)
        p40 = verify_scores(run / name / "e040-predictions.parquet", combined["checkpoints"]["e040"], expected)
        y = val[TARGET].to_numpy()
        scores = {"e031": p0, "e039": p39, "e040": p40,
                  "rank_blend": ((1 - SHARE_E039) * rankdata(p40) + SHARE_E039 * rankdata(p39)) / len(p40)}
        masks, near, w = groups(tr, val)
        part = {k: masks[k] for k in ("w_seen", "w_new_with_peer", "w_without_history", "other_products")}
        directional = {k: m for k, m in masks.items() if k in ("w_new_prior_only", "w_new_later_only", "w_new_both")}
        expanded = {"all": np.ones(len(y), bool), "w": w, **masks, "w_new_later_within_hour": near}
        top = {}
        ids_w = val[ID].to_numpy()[w]
        cap = int(np.ceil(w.sum() * .01))
        for a, p in scores.items():
            selected = np.zeros(len(y), bool)
            selected[np.flatnonzero(w)[np.lexsort((ids_w, -p[w]))[:cap]]] = True
            top[a] = selected
        head_stats = {a: {g: int((m & selected & (y == 1)).sum()) for g, m in part.items()}
                      for a, selected in top.items()}
        head_complement = {"common_positive": int((top["e039"] & top["e040"] & (y == 1)).sum()),
                           "only_e039_positive": int((top["e039"] & ~top["e040"] & (y == 1)).sum()),
                           "only_e040_positive": int((top["e040"] & ~top["e039"] & (y == 1)).sum())}
        metrics = metric_rows(y, scores, expanded)
        row = {"case": spec, "metrics": metrics,
               "residuals": {a: residual(y, p, part) for a, p in scores.items()},
               "new_w_direction_rows": {g: int(m.sum()) for g, m in directional.items()},
               "head": {"rows": cap, "true_positives": head_stats, "complement_e039_e040": head_complement},
               "rank_correlation_e039_e040": float(np.corrcoef(rankdata(p39), rankdata(p40))[0, 1])}
        if name == "w3":
            row["paired_w3_ci_vs_e040"] = day_intervals(y, {"e014": p40, "rank_blend": scores["rank_blend"]},
                                                        (val[TIME].to_numpy() - start) // DAY, w, 28)["rank_blend"]
        rows.append(row)
        print(name, {a: round(m["all"]["roc_auc"], 6) for a, m in metrics.items()}, flush=True)
    save_json(out / "report.json", {"status": "E040_RESIDUAL_AUDIT_COMPLETE", "directory": out.as_posix(),
                                     "manifest_sha256": digest(path), "results": rows})
    print(f"Saved {out / 'report.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    args = parser.parse_args()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    out = Path("artifacts/experiments") / f"e040-residual-{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    print(f"E040 residual audit: {out}", flush=True)
    audit(args.data, out)


if __name__ == "__main__":
    main()
