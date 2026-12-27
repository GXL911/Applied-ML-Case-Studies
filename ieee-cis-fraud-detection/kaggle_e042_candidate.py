"""Build the fixed E040/E039 rank-blend candidate from verified Kaggle files."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata

from baseline import ID, TARGET, digest
from e040_residual_audit import SCORES, SHARE_E039
from kaggle_batch_submission import make_submission
from rolling_validation import read_json, save_json

AUDIT = Path("reports/e040_residual_results.json")
CSV_SCHEMA = {ID: pl.Int64, TARGET: pl.Float64}


def build(data: Path, out: Path) -> None:
    baseline = read_json(SCORES)
    audit = read_json(AUDIT)
    audit_run, scored_run = Path(audit["directory"]), Path(baseline["run_directory"])
    audit_config = read_json(audit_run / "manifest.json")
    scored_config = read_json(scored_run / "manifest.json")
    template_path = data / "sample_submission.csv"
    if (audit["status"] != "E040_RESIDUAL_AUDIT_COMPLETE" or digest(audit_run / "report.json") != digest(AUDIT)
            or digest(audit_run / "manifest.json") != audit["manifest_sha256"]
            or audit_config["driver_sha256"] != digest(Path("e040_residual_audit.py"))
            or audit_config["score_blend_e039_share"] != SHARE_E039
            or audit_config["references"][SCORES.as_posix()] != digest(SCORES)
            or digest(scored_run / "manifest.json") != baseline["manifest_sha256"]
            or digest(template_path) != scored_config["data_files"][template_path.name]["sha256"]):
        raise ValueError("Official inputs or the fixed local blend changed")
    template = pl.read_csv(template_path, schema_overrides=CSV_SCHEMA)
    parents, ranks = {}, {}
    for a in ("e040", "e039"):
        receipt = baseline["submissions"][a]
        path = scored_run / receipt["fileName"]
        if receipt["status"] != "SubmissionStatus.COMPLETE" or digest(path) != receipt["csv_sha256"]:
            raise ValueError(f"Expected the scored submission file for {a}")
        frame = pl.read_csv(path, schema_overrides=CSV_SCHEMA)
        p = frame[TARGET].to_numpy()
        if not frame.equals(make_submission(template, frame[ID], p)):
            raise ValueError(f"The parent {a} IDs do not exactly match the template")
        parents[a] = {"ref": receipt["ref"], "file": path.as_posix(), "csv_sha256": digest(path)}
        ranks[a] = rankdata(p)
    result = make_submission(template, template[ID],
                             ((1 - SHARE_E039) * ranks["e040"] + SHARE_E039 * ranks["e039"]) / template.height)
    score = result[TARGET].to_numpy()
    if np.unique(score).size < 2:
        raise ValueError("Rank blend produced degenerate predictions")
    target = out / "e042.csv"
    temp = target.with_suffix(".tmp")
    result.write_csv(temp)
    if not result.equals(pl.read_csv(temp, schema_overrides=CSV_SCHEMA)):
        raise ValueError("E042 CSV failed exact text-round-trip validation")
    temp.replace(target)
    save_json(out / "report.json", {"status": "READY_FOR_KAGGLE", "candidate": "e042",
                                     "run_directory": out.as_posix(), "csv_sha256": digest(target),
                                     "driver_sha256": digest(Path(__file__)), "local_audit_sha256": digest(AUDIT),
                                     "parent_scores_sha256": digest(SCORES), "sample_sha256": digest(template_path),
                                     "weights": {"e040": 1 - SHARE_E039, "e039": SHARE_E039},
                                     "parents": parents, "rows": result.height})
    print(f"Validated {target} ({result.height:,} rows)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/original"))
    args = parser.parse_args()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    out = Path("artifacts/experiments") / f"kaggle-e042-{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    build(args.data, out)


if __name__ == "__main__":
    main()
