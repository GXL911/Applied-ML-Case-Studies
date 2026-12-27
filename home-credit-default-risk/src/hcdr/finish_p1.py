"""P1.6: one-command execution and evidence gate; no credit-risk model fitting."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import yaml

from hcdr.data_audit import EXPECTED_FILES, sha256_file
from hcdr.relational_audit import scan
from hcdr.run_artifacts import write_experiment_report

EXPECTED_VERSION = "8d51d902f6cc3c0dd6e3b48378b7adc6afa8d3abfa98b17bd273d12ac3f9b654"
REPORT_COUNTS = {
    "p1_2_candidate_key_audit.csv": 6,
    "p1_2_installments_group_summary.csv": 1,
    "p1_2_installments_multiplicity.csv": 9,
    "p1_2_foreign_key_audit.csv": 9,
    "p1_2_ownership_audit.csv": 6,
    "p1_2_source_coverage.csv": 16,
    "p1_3_column_profile.csv": 338,
    "p1_3_table_summary.csv": 8,
    "p1_3b_joint_masks.csv": 42,
    "p1_3b_conditional_counts.csv": 175,
    "p1_3b_numeric_tails.csv": 13,
    "p1_4a_time_profile.csv": 25,
    "p1_4a_chronology.csv": 7,
    "p1_4a_dictionary_extract.csv": 20,
    "p1_4b_exception_impact.csv": 20,
    "p1_5a_application_drift.csv": 120,
    "p1_5b_domain_folds.csv": 12,
    "p1_5b_domain_summary.csv": 4,
    "p1_5b_domain_importance.csv": 384,
}
SCENARIOS = {
    "history_flags_only": 8,
    "availability_only": 128,
    "application_raw": 120,
    "application_plus_history": 128,
}


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify_manifest(root: Path, manifest_path: Path) -> dict:
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    entries = {r["name"]: r for r in manifest["files"]}
    require(set(entries) == set(EXPECTED_FILES), "Unexpected manifest inventory")
    digest = hashlib.sha256()
    total = 0
    for name in EXPECTED_FILES:
        path = root / name
        print(f"Rehashing {name}", flush=True)
        actual = sha256_file(path)
        require(actual == entries[name]["sha256"], f"Source hash changed: {name}")
        size = path.stat().st_size
        require(size == entries[name]["size_bytes"], f"Source size changed: {name}")
        total += size
        digest.update(name.encode("utf-8"))
        digest.update(actual.encode("ascii"))
    version = digest.hexdigest()
    require(version == manifest["data_version"] == EXPECTED_VERSION, "Data version changed")
    return {
        "data_version": version,
        "raw_bytes": total,
        "files_verified": len(EXPECTED_FILES),
        "source_url": "https://www.kaggle.com/competitions/home-credit-default-risk/data",
        "retrieval_method_reported": "kagglehub.competition_download",
        "retrieval_timestamp": None,
        "timestamp_note": "Original manifest timestamp is metadata audit time, not download time.",
        "manifest_terms_reviewed": manifest.get("data_source", {}).get("terms_reviewed") is True,
    }


def population(root: Path) -> dict:
    a = scan(root, "application_train.csv").select("SK_ID_CURR", "TARGET").collect()
    b = scan(root, "application_test.csv").select("SK_ID_CURR").collect()
    s = scan(root, "sample_submission.csv").select("SK_ID_CURR").collect()
    for frame in (a, b, s):
        key = frame["SK_ID_CURR"]
        require(key.null_count() == 0 and key.n_unique() == frame.height, "Invalid IDs")
    require(a.join(b, on="SK_ID_CURR", how="inner").height == 0, "Train/test overlap")
    require(b["SK_ID_CURR"].equals(s["SK_ID_CURR"]), "Submission alignment changed")
    require(a["TARGET"].null_count() == 0, "Null TARGET")
    require(set(a["TARGET"].unique().to_list()) == {0, 1}, "Nonbinary TARGET")
    result = {"train_rows": a.height, "test_rows": b.height, "positive": int(a["TARGET"].sum())}
    require(result == {"train_rows": 307511, "test_rows": 48744, "positive": 24825},
            "Population changed")
    return result


def verify_domain(summary: list[dict], folds: list[dict]) -> None:
    require(len(summary) == len(SCENARIOS), "Duplicate or absent scenarios")
    require({r["scenario"] for r in summary} == set(SCENARIOS), "Scenario mismatch")
    require(len(folds) == 3 * len(SCENARIOS), "Unexpected domain fold count")
    reference = None
    for row in summary:
        name = row["scenario"]
        require(int(row["features"]) == SCENARIOS[name], f"Feature count: {name}")
        require(int(row["oof_rows"]) == 356255, f"Incomplete OOF: {name}")
        require(int(row["test_rows"]) == 48744, f"Domain population: {name}")
        part = sorted(
            [r for r in folds if r["scenario"] == name], key=lambda r: int(r["fold"])
        )
        require([int(r["fold"]) for r in part] == [1, 2, 3], f"Fold IDs: {name}")
        sizes = [(int(r["validation_rows"]), int(r["validation_test_rows"])) for r in part]
        require(sum(n for n, _ in sizes) == 356255, f"Fold row coverage: {name}")
        require(sum(n for _, n in sizes) == 48744, f"Fold class coverage: {name}")
        require(reference is None or reference == sizes, "Scenario fold denominators differ")
        reference = sizes
        for r in part:
            for key in ("auc", "ap"):
                require(0 <= float(r[key]) <= 1, f"Invalid {key}")
            require(math.isfinite(float(r["log_loss"])) and float(r["log_loss"]) >= 0,
                    "Invalid fold log loss")
        for key in ("pooled_oof_auc", "pooled_oof_ap"):
            require(0 <= float(row[key]) <= 1, f"Invalid {key}")
        mean = sum(float(r["auc"]) for r in part) / 3
        require(abs(mean - float(row["mean_fold_auc"])) < 1e-10, "Fold AUC mean mismatch")
        sd = math.sqrt(sum((float(r["auc"]) - mean) ** 2 for r in part) / 2)
        require(abs(sd - float(row["sd_fold_auc"])) < 1e-10, "Fold AUC SD mismatch")
        loss = float(row["pooled_oof_log_loss"])
        require(math.isfinite(loss) and loss >= 0, "Invalid pooled log loss")


def evidence(output: Path, generated: Path | None = None) -> dict:
    generated = output if generated is None else generated
    reports = {}
    hashes = {}
    for name, count in REPORT_COUNTS.items():
        directory = generated if name.startswith("p1_5") else output
        path = directory / name
        rows = read_rows(path)
        require(len(rows) == count, f"Unexpected evidence row count: {name}")
        reports[name] = rows
        hashes[name] = {"rows": len(rows), "sha256": sha256_file(path)}
    ownership = reports["p1_2_ownership_audit.csv"]
    require(all(int(r["conflicting_prev_ids"]) == int(r["incomplete_pairs"]) == 0
                for r in ownership), "Ownership conflicts")
    union = next(r for r in ownership if r["scope"] == "all_sources")
    require(int(union["distinct_prev_ids"]) == 1719013, "Ownership population changed")
    for r in reports["p1_2_foreign_key_audit.csv"]:
        require(int(r["child_rows"]) == sum(int(r[k]) for k in (
            "null_fk_rows", "orphan_rows", "matched_rows")), "FK row mismatch")
    for r in reports["p1_3b_joint_masks.csv"]:
        require(int(r["rows"]) == sum(int(r[k]) for k in (
            "all_true", "mixed_rows", "all_false")), "Joint mask mismatch")
    for r in reports["p1_4a_time_profile.csv"]:
        require(int(r["rows"]) == sum(int(r[k]) for k in (
            "null_rows", "nonfinite_rows", "sentinel_rows", "negative_rows",
            "zero_rows", "positive_rows")), "Time partition mismatch")
    exceptions = reports["p1_4b_exception_impact.csv"]
    for table, expected in (("bureau", 646), ("bureau_balance", 3712269)):
        rows = [r for r in exceptions if r["table"] == table
                and r["check"] == "conservative_exclusion_union"]
        require(len(rows) == 1 and int(rows[0]["affected_rows"]) == expected,
                f"Temporal exclusion evidence changed: {table}")
    drift = reports["p1_5a_application_drift.csv"]
    names = {r["column"] for r in drift}
    require(len(names) == 120 and not names & {"TARGET", "SK_ID_CURR"}, "Drift schema")
    for r in drift:
        require(int(r["train_rows"]) == 307511 and int(r["test_rows"]) == 48744,
                "Drift population mismatch")
        for k in ("numeric_ks", "categorical_tv"):
            if r[k] != "":
                require(0 <= float(r[k]) <= 1, "Invalid distance")
    summary = reports["p1_5b_domain_summary.csv"]
    verify_domain(summary, reports["p1_5b_domain_folds.csv"])
    importance = reports["p1_5b_domain_importance.csv"]
    for name, n in SCENARIOS.items():
        part = [r for r in importance if r["scenario"] == name]
        require(len({r["feature"] for r in part}) == len(part) == n, "Importance schema")
        require(not {r["feature"] for r in part} & {"TARGET", "SK_ID_CURR"}, "ID leakage")
        require(all(0 <= float(r["mean_normalized_gain"]) <= 1 for r in part),
                "Invalid normalized gain")
    return {
        "report_index": hashes,
        "marginal_drift": drift,
        "domain_summary": summary,
        "domain_folds": reports["p1_5b_domain_folds.csv"],
        "domain_top_gain": {
            name: sorted(
                [r for r in importance if r["scenario"] == name],
                key=lambda r: float(r["mean_normalized_gain"]), reverse=True,
            )[:20] for name in SCENARIOS
        },
        "domain_metadata": json.loads(
            (generated / "p1_5b_domain_metadata.json").read_text(encoding="utf-8")
        ),
    }


def peak_rss_bytes() -> int | None:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                *[(name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
                )],
            ]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counter = Counters()
        counter.cb = ctypes.sizeof(counter)
        if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counter),
                                     counter.cb):
            return int(counter.PeakWorkingSetSize)
        return None
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def benchmark(root: Path) -> dict:
    """Small reproducible IO/aggregation probe, not a full P3 resource benchmark."""
    start = time.perf_counter()
    frame = scan(root, "bureau.csv").select(
        "SK_ID_CURR", "SK_ID_BUREAU", "AMT_CREDIT_SUM",
    ).collect(engine="streaming")
    read_seconds = time.perf_counter() - start
    start = time.perf_counter()
    grouped = frame.group_by("SK_ID_CURR").agg(pl.len().alias("n"))
    aggregation_seconds = time.perf_counter() - start
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "probe.parquet"
        start = time.perf_counter()
        frame.write_parquet(path, compression="zstd")
        write_seconds = time.perf_counter() - start
        parquet_bytes = path.stat().st_size
    return {
        "probe": "bureau, three columns; count aggregation; temporary parquet deleted",
        "rows": frame.height, "groups": grouped.height, "read_seconds": read_seconds,
        "aggregation_seconds": aggregation_seconds, "parquet_write_seconds": write_seconds,
        "parquet_bytes": parquet_bytes, "process_peak_rss_bytes": peak_rss_bytes(),
        "free_disk_bytes": shutil.disk_usage(root).free,
        "limit": "not full relational pipeline peak; original archive size unavailable",
    }


def run_step(args: list[str], timings: dict, name: str) -> None:
    start = time.perf_counter()
    subprocess.run(args, check=True)
    timings[name] = round(time.perf_counter() - start, 3)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.local.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/audits"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--terms-reviewed", action="store_true",
                        help="Attest only after reviewing Kaggle competition rules.")
    args = parser.parse_args()
    out = args.output_dir
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = Path("artifacts/experiments") / f"P1-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    timings = {}
    result = {
        "status": "BLOCKED",
        "timings_seconds": timings,
        "run_id": run_id,
        "prior_evidence_dir": out.as_posix(),
        "generated_evidence_dir": run_dir.as_posix(),
    }
    try:
        start = time.perf_counter()
        result["provenance"] = verify_manifest(args.data_dir, args.manifest)
        timings["rehash"] = time.perf_counter() - start
        result["population"] = population(args.data_dir)
        run_step([sys.executable, "-m", "pytest", "-q"], timings, "pytest")
        run_step([sys.executable, "-m", "ruff", "check", "src", "tests"], timings, "ruff")
        common = ["--data-dir", str(args.data_dir), "--output-dir", str(run_dir)]
        run_step([sys.executable, "-m", "hcdr.drift_audit", *common], timings, "marginal")
        run_step([sys.executable, "-m", "hcdr.adversarial_validation", *common,
                  "--threads", str(args.threads)], timings, "domain")
        result["evidence"] = evidence(out, generated=run_dir)
        result["resource_probe"] = benchmark(args.data_dir)
        result["environment"] = {"python": platform.python_version(), "polars": pl.__version__}
        result["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True,
        ).strip()
        result["tracked_changes"] = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], text=True,
        ).splitlines()
        tracked = subprocess.check_output(
            ["git", "ls-files", "--full-name"], text=True,
        ).splitlines()
        prohibited = [
            p for p in tracked if "/data/raw/" in "/" + p
            or "/data/interim/" in "/" + p or "/data/processed/" in "/" + p
            or p.endswith("manifest.local.yaml") or p.endswith("dictionary_extract.csv")
            or "/artifacts/" in "/" + p
        ]
        require(not prohibited, "Raw/local-only paths tracked by Git")
        terms = args.terms_reviewed or result["provenance"]["manifest_terms_reviewed"]
        result["terms_reviewed_operator_attestation"] = terms
        result["open_restrictions"] = [
            "No production PIT certification; enforce conservative pre-aggregation filters.",
            "No installment monetary sums or deduplication until semantics checked.",
            "No unmapped bureau balance applicant features.",
            "No automatic clipping, imputation or feature dropping based on test.",
            "Target-conditioned checks deferred to P2 development only.",
            "Full P3 resource benchmark and feature-level eligibility deferred.",
            "Natural-person grouping and official temporal split remain unverified.",
        ]
        result["validation_status"] = "P2_PROPOSED_NOT_FROZEN"
        result["status"] = (
            "CONDITIONAL_PASS_PENDING_REVIEW" if terms else "BLOCKED_TERMS_ATTESTATION"
        )
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:
        result["error"] = str(exc)
        print(f"Gate blocked: {exc}", file=sys.stderr)
    finally:
        report = write_experiment_report(
            run_dir,
            out / "p1_final_gate.json",
            result,
            "CONDITIONAL_PASS_PENDING_REVIEW",
        )
        print(f"Gate: {result['status']}. Attempt report: {report}")
    return 0 if result["status"] == "CONDITIONAL_PASS_PENDING_REVIEW" else 1


if __name__ == "__main__":
    raise SystemExit(main())
