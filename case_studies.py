"""Unified clean-room CLI for Applied-ML-Case-Studies.

Supports two execution levels without requiring legacy local artifact caches:
  1. ``python -m case_studies verify --all``
     Runs offline verification suites (evidence consistency, M5 WRMSSE reference
     tests, IEEE-CIS strict online invariance & unit tests, Home Credit tests)
     with zero Kaggle data downloads.
  2. ``python -m case_studies run --case ieee-cis --data-root <path> --output <json>``
     Runs the clean-room F0-F3 online-vs-batch & review-budget benchmark from
     official raw Kaggle CSV files.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def _run(cmd: list[str], cwd: Path) -> int:
    print(f"$ ({cwd.name}) {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=cwd).returncode


def cmd_verify(selected: str) -> int:
    py = sys.executable
    steps: list[tuple[str, list[str], Path]] = []
    if selected in ("all", "evidence"):
        steps.append(("evidence", [py, "-m", "pytest", "tests/test_evidence_consistency.py", "-q"], ROOT))
    if selected in ("all", "m5"):
        steps.append(("m5", [py, "-m", "pytest", "-q"], ROOT / "m5-forecasting-accuracy"))
        steps.append(("m5-compile", [py, "-m", "compileall", "-q", "work/m5"], ROOT / "m5-forecasting-accuracy"))
    if selected in ("all", "ieee-cis"):
        steps.append(("ieee-cis", [py, "-m", "pytest", "-q"], ROOT / "ieee-cis-fraud-detection"))
    if selected in ("all", "home-credit"):
        steps.append(("home-credit", [py, "-m", "pytest", "-q"], ROOT / "home-credit-default-risk"))

    for label, cmd, cwd in steps:
        code = _run(cmd, cwd)
        if code != 0:
            print(f"[FAIL] {label} exited with code {code}", file=sys.stderr)
            return code
    print("ALL_SELECTED_VERIFICATIONS_PASSED")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    py = sys.executable
    if args.case == "ieee-cis":
        cmd = [
            py, "online_decision_benchmark.py",
            "--data-root", str(args.data_root),
            "--output-json", str(args.output),
            "--windows", *args.windows,
            "--protocols", *args.protocols,
            "--n-jobs", str(args.n_jobs),
        ]
        return _run(cmd, ROOT / "ieee-cis-fraud-detection")
    raise ValueError(f"Unsupported clean-room case: {args.case}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m case_studies")
    sub = parser.add_subparsers(dest="command", required=True)

    p_verify = sub.add_parser("verify", help="Run zero-download offline verification suites")
    p_verify.add_argument("--case", choices=("all", "evidence", "m5", "ieee-cis", "home-credit"), default="all")

    p_run = sub.add_parser("run", help="Run clean-room benchmark directly from official raw Kaggle data")
    p_run.add_argument("--case", choices=("ieee-cis",), required=True)
    p_run.add_argument("--data-root", type=Path, required=True)
    p_run.add_argument("--output", type=Path, required=True)
    p_run.add_argument("--windows", nargs="+", default=["long84", "w3"])
    p_run.add_argument(
        "--protocols",
        nargs="+",
        default=["F0_frozen_history", "F1_strict_online", "F2_delayed_7d", "F2_delayed_30d", "F3_competition_batch"],
    )
    p_run.add_argument("--n-jobs", type=int, default=8)

    args = parser.parse_args(argv)
    if args.command == "verify":
        return cmd_verify(args.case)
    return cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
