"""Verify scored Home Credit artifacts and optionally record their local replay manifest."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import polars as pl
from sklearn.metrics import roc_auc_score

from hcdr.data_audit import sha256_file
from hcdr.run_artifacts import publish_once
from hcdr.run_bottlenecks import RECENCY_ID, RECENCY_SHA
from hcdr.run_domain_sensitivity import BLEND
from hcdr.run_installment_recency import ORDERED
from hcdr.run_p3a import verify_reference
from hcdr.run_p4 import reference
from hcdr.run_p6 import AUDIT, DATA, FREEZE, ID, TARGET, read_json, scan, submission_frame, verify
from hcdr.run_p6_approval import ARM, DEVELOPMENT, DEVELOPMENT_SHA

RUNS = Path("artifacts/experiments")
MANIFEST = AUDIT / "P7_REPRODUCTION_MANIFEST.json"
STRESS = "20261128T185439446210Z"


def replay() -> dict:
    p2 = verify_reference(
        DATA, Path("data/manifest.local.yaml"), AUDIT / "p2_baseline_summary.json", FREEZE
    )
    entries = (
        ("P6-20261128T093200839202Z", "p6_kaggle_scores_20261128T093200839202Z.json", None),
        (
            "P6-E021-20261128T120854912502Z",
            "p6_e021_kaggle_score_20261128T120854912502Z.json",
            "E021_active",
        ),
        ("P6-E030-20261128T184828635851Z", "p6_e030_kaggle_score_20261128T184828635851Z.json", ARM),
    )
    scored = {}
    for name, score_name, single in entries:
        directory, receipt = RUNS / name, AUDIT / score_name
        local, remote = read_json(directory / "run.json"), read_json(receipt)
        if local["prepared_sha256"] != sha256_file(directory / "prepared.json"):
            raise ValueError(f"Prepared fingerprint changed: {name}")
        if single is not None and remote["local_run_sha256"] != sha256_file(directory / "run.json"):
            raise ValueError(f"Fit receipt changed: {name}")
        scores = remote["submissions"] if single is None else {single: remote["submission"]}
        reproduced = verify(directory, tuple(scores))
        for arm, score in scores.items():
            if reproduced[arm] != local["submission_files"][arm]:
                raise ValueError(f"Local model or CSV lineage changed: {arm}")
            if reproduced[arm]["csv_sha256"] != score["csv_sha256"]:
                raise ValueError(f"Recorded Kaggle CSV fingerprint differs: {arm}")
            scored[arm] = {
                **reproduced[arm],
                "run_directory": directory.as_posix(),
                "score_receipt": receipt.as_posix(),
                "score_receipt_sha256": sha256_file(receipt),
                **{
                    key: score[key]
                    for key in (
                        "submission_id",
                        "public_auc",
                        "private_auc",
                    )
                },
            }

    directory = RUNS / f"domain-blend-{STRESS}"
    prepared = directory / "prepared.json"
    meta = read_json(prepared)
    receipt = AUDIT / f"p6_e030_k5_blend_kaggle_score_{STRESS}.json"
    remote = read_json(receipt)
    if meta["blend"] != {ARM: 0.5, ORDERED: 0.5} or remote["prepared_sha256"] != sha256_file(
        prepared
    ):
        raise ValueError("Blend lineage differs")
    official = scan(DATA, "sample_submission.csv").select(ID).collect()[ID]
    parents = []
    for arm in (ARM, ORDERED):
        source = scored[arm]
        if meta["source_csv_sha256"][arm] != source["csv_sha256"]:
            raise ValueError(f"Blend parent changed: {arm}")
        frame = pl.read_csv(Path(source["run_directory"]) / f"{arm}.csv")
        if not frame[ID].equals(official):
            raise ValueError(f"Parent official IDs differ: {arm}")
        parents.append(frame[TARGET].to_numpy())
    csv = directory / f"{BLEND}.csv"
    observed = pl.read_csv(csv)
    expected = submission_frame(official, official, (parents[0] + parents[1]) / 2)
    score = remote["submission"]
    csv_hash = sha256_file(csv)
    if (
        not observed.equals(expected)
        or not csv_hash == meta["output_sha256"] == score["csv_sha256"]
    ):
        raise ValueError("Scored blend failed exact replay")
    print(f"Verified {BLEND}: {observed.height:,} IDs and exact blend replay")
    scored[BLEND] = {
        "rows": observed.height,
        "csv_sha256": csv_hash,
        "run_directory": directory.as_posix(),
        "score_receipt": receipt.as_posix(),
        "score_receipt_sha256": sha256_file(receipt),
        **{key: score[key] for key in ("submission_id", "public_auc", "private_auc")},
    }

    recency = reference(AUDIT / f"installment_recency_{RECENCY_ID}.json", RECENCY_SHA)
    approval = reference(DEVELOPMENT, DEVELOPMENT_SHA)
    a = pl.read_parquet(approval["oof_path"], columns=[ID, "fold", ARM])
    b = pl.read_parquet(recency["oof_path"], columns=[ID, "fold", ORDERED])
    frozen = pl.read_parquet(FREEZE / "fold_assignments.parquet").sort(ID)
    if any(not x.select(ID, "fold").equals(frozen) for x in (a, b)):
        raise ValueError("Blend OOF predictions differ from the frozen sample")
    labels = scan(DATA, "application_train.csv").select(ID, TARGET).collect()
    y = a.select(ID).join(labels, on=ID, how="left", maintain_order="left")[TARGET].to_numpy()
    oof_auc = float(roc_auc_score(y, (a[ARM].to_numpy() + b[ORDERED].to_numpy()) / 2))
    stress = AUDIT / f"domain_sensitivity_{STRESS}.json"
    if sha256_file(stress) != meta["development_report_sha256"]:
        raise ValueError("Blend development report changed")
    expected_auc = read_json(stress)["scenarios"]["development"]["models"][BLEND]["auc"]
    if abs(oof_auc - expected_auc) > 1e-12:
        raise ValueError("Blend development AUC failed replay")
    code = [
        Path(__file__),
        *(
            Path("src/hcdr") / name
            for name in (
                "run_p6.py",
                "run_p6_active.py",
                "run_p6_approval.py",
                "run_domain_sensitivity.py",
                "run_previous_approval.py",
                "run_installment_recency.py",
                "relational_features.py",
                "temporal_features.py",
            )
        ),
    ]
    return {
        "status": "LOCAL_ARTIFACT_REPLAY_VERIFIED",
        "freeze": p2["freeze"],
        "recorded_git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "working_source_sha256": {
            str(p.relative_to(Path.cwd()) if p.is_absolute() else p).replace(
                "\\", "/"
            ): sha256_file(p)
            for p in code
        },
        "python": platform.python_version(),
        "versions": {
            name: version(name) for name in ("scikit-learn", "lightgbm", "polars", "numpy")
        },
        "scored": scored,
        "blend_oof_auc": oof_auc,
        "blend_development_report_sha256": sha256_file(stress),
        "open_reproduction_gate": "independent clean-checkout replay of historical training",
        "p5_source_gap": "historical run_p5.py source does not match the recorded fingerprint",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="record the verified local closeout")
    args = parser.parse_args()
    outcome = replay()
    if args.record:
        publish_once(MANIFEST, json.dumps(outcome, indent=2, allow_nan=False))
    if MANIFEST.exists():
        recorded = read_json(MANIFEST)
        # Track the original checkout without requiring the same commit for artifact replay.
        actual = {**outcome, "recorded_git_head": recorded["recorded_git_head"]}
        if recorded != actual:
            raise ValueError("Working evidence differs from the recorded P7 replay manifest")
    print(
        f"Verified {len(outcome['scored'])} scored files, blend OOF {outcome['blend_oof_auc']:.9f}"
    )


if __name__ == "__main__":
    main()
