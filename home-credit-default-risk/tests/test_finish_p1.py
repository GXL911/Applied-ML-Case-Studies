import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from hcdr import finish_p1
from hcdr.adversarial_validation import fold_encode, history_flags, scores
from hcdr.finish_p1 import SCENARIOS, verify_domain


def test_fold_vocabulary_excludes_validation_only_values():
    t, v = fold_encode(["b", "a", None, "new", "b"], np.array([0, 1, 2]), np.array([3, 4]))
    assert t.tolist() == [1, 0, -1]
    assert v.tolist() == [-1, 1]


def test_domain_metrics_perfect_ranking():
    result = scores(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8]))
    assert result["auc"] == result["ap"] == 1
    assert result["log_loss"] > 0


def test_history_flags_preserve_order_and_orphan_rows(tmp_path):
    pl.DataFrame({"SK_ID_CURR": [10]}).write_csv(tmp_path / "bureau.csv")
    pl.DataFrame({"SK_ID_CURR": [20], "SK_ID_PREV": [1]}).write_csv(
        tmp_path / "previous_application.csv"
    )
    for name in ("POS_CASH_balance.csv", "credit_card_balance.csv", "installments_payments.csv"):
        pl.DataFrame({"SK_ID_CURR": [10, 20, 10], "SK_ID_PREV": [2, 1, 2]}).write_csv(
            tmp_path / name
        )
    result = history_flags(tmp_path, pl.DataFrame({"SK_ID_CURR": [30, 10, 20]}))
    assert result.height == 3 and result.width == 8
    assert result["has_bureau"].to_list() == [0, 1, 0]
    assert result["has_pos_orphan"].to_list() == [0, 1, 0]
    assert result["has_installments"].to_list() == [0, 1, 1]


def synthetic_domain_reports():
    summary = []
    folds = []
    for name, count in SCENARIOS.items():
        summary.append({
            "scenario": name, "features": count, "oof_rows": 356255,
            "test_rows": 48744, "pooled_oof_auc": 0.6, "pooled_oof_ap": 0.2,
            "mean_fold_auc": 0.6, "sd_fold_auc": 0.0, "pooled_oof_log_loss": 0.4,
        })
        for i, size in enumerate((118752, 118752, 118751), 1):
            folds.append({
                "scenario": name, "fold": i, "validation_rows": size,
                "validation_test_rows": 16248, "auc": 0.6, "ap": 0.2, "log_loss": 0.4,
            })
    return summary, folds


def test_gate_accepts_reconciled_domain_reports():
    verify_domain(*synthetic_domain_reports())


def test_gate_rejects_incomplete_oof():
    summary, folds = synthetic_domain_reports()
    summary[0]["oof_rows"] -= 1
    with pytest.raises(ValueError, match="Incomplete OOF"):
        verify_domain(summary, folds)


def test_gate_rejects_repeated_fold():
    summary, folds = synthetic_domain_reports()
    folds[0]["fold"] = 2
    with pytest.raises(ValueError, match="Fold IDs"):
        verify_domain(summary, folds)


@pytest.mark.parametrize("existing_gate", [True, False])
@pytest.mark.parametrize("blocked", [True, False])
def test_p1_rerun_isolates_attempt_and_preserves_reviewed_evidence(
    tmp_path, monkeypatch, existing_gate, blocked,
):
    monkeypatch.chdir(tmp_path)
    audit = tmp_path / "audit"
    audit.mkdir()
    gate = audit / "p1_final_gate.json"
    drift = audit / "p1_5a_application_drift.csv"
    original = b"reviewed bytes\n"
    drift.write_bytes(original)
    if existing_gate:
        gate.write_bytes(original)
    monkeypatch.setattr(sys, "argv", ["finish_p1", "--output-dir", str(audit)])
    monkeypatch.setattr(
        finish_p1, "verify_manifest", lambda *_: {"manifest_terms_reviewed": True},
    )
    monkeypatch.setattr(finish_p1, "population", lambda _: {})
    monkeypatch.setattr(finish_p1, "benchmark", lambda _: {})
    monkeypatch.setattr(finish_p1.subprocess, "check_output", lambda *_, **__: "")

    def run_step(args, timings, name):
        if name == "marginal":
            path = Path(args[args.index("--output-dir") + 1])
            (path / drift.name).write_bytes(b"new audit bytes\n")

    def check_evidence(output, generated):
        assert output == audit
        assert (generated / drift.name).read_bytes() == b"new audit bytes\n"
        if blocked:
            raise ValueError("simulated evidence failure")
        return {}

    monkeypatch.setattr(finish_p1, "run_step", run_step)
    monkeypatch.setattr(finish_p1, "evidence", check_evidence)

    assert finish_p1.main() == int(blocked)
    attempt, = tmp_path.glob("artifacts/experiments/P1-*/run.json")
    report = json.loads(attempt.read_bytes())
    assert report["status"] == ("BLOCKED" if blocked else "CONDITIONAL_PASS_PENDING_REVIEW")
    assert drift.read_bytes() == original
    if existing_gate:
        assert gate.read_bytes() == original
    elif blocked:
        assert not gate.exists()
    else:
        assert gate.read_bytes() == attempt.read_bytes()
