"""Hold W3 fixed and replace its older training history with exactly as many recent rows."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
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
from drift_diagnostics import load_rolling, load_scores
from parallel_experiments import fit_candidate
from rolling_diagnostics import day_bootstrap
from rolling_validation import DAY, frozen_setup, read_json, save_json

PROTOCOL = Path("reports/MATCHED_HISTORY_PROTOCOL.md")
EXTENSION = Path("reports/proxy_validation_extension_results.json")


def run(data: Path, reference: Path, out: Path) -> None:
    earlier, files = frozen_setup(data)
    rolling, assignments = load_rolling(reference, data)
    extension = read_json(EXTENSION)
    old_dir = Path(extension["run_directory"])
    if (digest(old_dir / "report.json") != digest(EXTENSION)
            or extension["manifest"]["rolling_split_sha256"] != rolling["manifest"]["splits_sha256"]
            or earlier["model"] != extension["manifest"]["model"]):
        raise ValueError("Expected the original fixed-cutoff extension run")
    cutoff = extension["cases"][-1]
    old_file = old_dir / "long84" / "e001-predictions.parquet"
    if digest(old_file) != cutoff["checkpoints"]["e001"]["predictions_sha256"]:
        raise ValueError("Long84 E001 predictions changed")

    core = read_core(data, labelled=True)
    if not core[ID].equals(assignments[ID]):
        raise ValueError("Transaction spine differs from the frozen assignment")
    info = rolling["windows"][-1]
    if info["window"]["name"] != "w3":
        raise ValueError("Expected the last frozen window to be W3")
    time, ids, label = (core[name].to_numpy() for name in (TIME, ID, TARGET))
    masks = {name: assignments[field].to_numpy() for name, field in (
        ("old", "w1_gap30"), ("full", "w3_gap30"), ("valid", "w3_validation"),
    )}
    full, valid = masks["full"], masks["valid"]
    n = int(masks["old"].sum())
    if n != cutoff["train_rows"] or (masks["old"] & ~full).any():
        raise ValueError("Training roles differ from the reference")
    order = np.lexsort((ids, time))
    most_recent = order[full[order]][-n:]
    chosen = np.zeros(len(ids), dtype=bool)
    chosen[most_recent] = True
    masks["recent"] = chosen
    used = chosen | valid
    query = core.select(ID, TARGET).filter(pl.Series(valid))
    old = pl.read_parquet(old_file).join(query.select(ID), on=ID, how="semi", maintain_order="left")
    if not old.select(ID, TARGET).equals(query):
        raise ValueError("Recorded W3 predictions do not match the same rows")
    p = {"old": old["prediction"].to_numpy(), "full": load_scores(reference, info, query, "gap30")}
    features = aligned_transactions(data, core).filter(pl.Series(used))
    active = valid[used]
    train, held, categorical, _ = encode(features, active)
    if features.width != 391:
        raise ValueError("The E001 feature set differs")

    manifest = {"driver_sha256": digest(Path(__file__)), "protocol_sha256": digest(PROTOCOL),
                "extension_sha256": digest(EXTENSION), "rolling_sha256": digest(reference / "report.json"),
                "split_sha256": rolling["manifest"]["splits_sha256"], "data_files": files,
                "model": earlier["model"], "versions": earlier["versions"],
                "recent_training_id_sha256": sha256(ids[chosen].tobytes()).hexdigest()}
    path = out / "manifest.json"
    save_json(path, manifest)
    p["recent"], checkpoint = fit_candidate(out, "equal-recent", query, train, held, label[chosen],
                                             features.columns, categorical, earlier["model"], None,
                                             digest(path))
    start = info["window"]["start"]
    y = label[valid]
    product = features["ProductCD"].filter(pl.Series(active)).fill_null("").to_numpy() == "W"
    scopes = {"all": np.ones(len(y), bool), "product_w": product}
    days = (time[valid] - start) // DAY
    arms = {}
    for name, score in p.items():
        fit = masks[name]
        arms[name] = {"train_rows": int(fit.sum()), "train_positives": int(label[fit].sum()),
                      "train_median_age_days": float(np.median((start - time[fit]) / DAY)),
                      "groups": {g: group_metrics(y[s], score[s]) for g, s in scopes.items()}}
    contrasts = {}
    for a, b in (("old", "recent"), ("recent", "full"), ("old", "full")):
        d = arms[b]["groups"]["all"]["roc_auc"] - arms[a]["groups"]["all"]["roc_auc"]
        contrasts[f"{b}_minus_{a}"] = {"roc_auc": d, "conditional_day_ci_95": day_bootstrap(y, p[a], p[b], days)}
    save_json(out / "report.json", {"status": "MATCHED_HISTORY_COMPLETE", "run_directory": out.as_posix(),
                                     "manifest": manifest, "manifest_sha256": digest(path), "arms": arms,
                                     "overlap_rows_old_and_recent": int((masks["old"] & chosen).sum()),
                                     "candidate": checkpoint, "contrasts": contrasts})
    print({name: v["groups"]["all"]["roc_auc"] for name, v in arms.items()}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rolling_run", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    args = parser.parse_args()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    out = Path("artifacts/experiments") / f"matched-history-{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    print(f"Matched-history W3 run: {out}", flush=True)
    run(args.data, args.rolling_run, out)


if __name__ == "__main__":
    main()
