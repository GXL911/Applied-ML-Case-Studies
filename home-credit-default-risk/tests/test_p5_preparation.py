from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from hcdr.data_audit import EXPECTED_FILES, sha256_file
from hcdr.run_artifacts import write_experiment_report
from hcdr.run_p4_2 import verify_source_hashes
from hcdr.run_p5_local import auc_intervals


def test_rerun_preserves_existing_reference(tmp_path: Path):
    target = tmp_path / "summary.json"
    first = write_experiment_report(tmp_path / "first", target, {"status": "OK"}, "OK")
    digest = sha256_file(target)
    for num, status in enumerate(("BLOCKED", "OK")):
        report = write_experiment_report(
            tmp_path / str(num), target, {"status": status, "attempt": num}, "OK",
        )
        assert report.is_file() and sha256_file(report) != digest
        assert sha256_file(target) == sha256_file(first) == digest


def test_failed_first_run_keeps_diagnostics_without_publishing_reference(tmp_path: Path):
    alias = tmp_path / "summary.json"
    result = write_experiment_report(tmp_path / "first", alias, {"status": "BLOCKED"}, "OK")
    assert result.is_file()
    assert not alias.exists()


def test_history_hash_is_verified_if_history_will_be_used(tmp_path: Path):
    entries = []
    for name in EXPECTED_FILES:
        path = tmp_path / name
        path.write_text(name)
        entries.append({"name": name, "sha256": sha256_file(path)})
    registered = "".join(row["name"] + row["sha256"] for row in entries)
    frozen = {"files": entries, "data_version": sha256(registered.encode("ascii")).hexdigest()}
    (tmp_path / "bureau.csv").write_text("changed")
    assert set(verify_source_hashes(tmp_path, frozen, False)) == {"application_train.csv"}
    with pytest.raises(ValueError, match="bureau.csv SHA256"):
        verify_source_hashes(tmp_path, frozen, True)


def test_paired_intervals_have_zero_delta_for_same_predictions():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.2, 0.4, 0.8, 0.5, 0.7, 0.9])
    intervals = auc_intervals(y, p, p, {"bootstrap_seed": 9, "bootstrap_replicates": 20})
    assert intervals["baseline"] == intervals["blend"]
    assert intervals["delta"] == [0.0, 0.0]


def test_holdout_receipt_binds_exact_prepared_artifact(tmp_path: Path, monkeypatch):
    import polars as pl
    import yaml

    from hcdr import run_p5_local as run_p5

    freeze = tmp_path / "validation"
    data = tmp_path / "data"
    audit = tmp_path / "audit"
    freeze.mkdir()
    data.mkdir()
    (data / "application_train.csv").write_text(
        "SK_ID_CURR,TARGET\n1,0\n2,1\n3,0\n4,1\n5,0\n6,1\n",
        encoding="utf-8",
    )
    paths = {
        "fold_assignments.parquet": [1, 2],
        "locked_holdout_ids.parquet": [3, 4, 5, 6],
    }
    for name, ids in paths.items():
        pl.DataFrame({run_p5.ID: ids}).write_parquet(freeze / name)
    run_p5.save_json(freeze / "freeze.json", {
        "development_rows": 2,
        "holdout_rows": 4,
        "hashes": {name: sha256_file(freeze / name) for name in paths},
    })
    config = tmp_path / "protocol.yaml"
    config.write_text(yaml.safe_dump({
        "baseline": run_p5.CONTROL,
        "component": run_p5.COMPONENT,
        "component_weight": 0.5,
        "promotion_rule": "paired_auc_bootstrap_95_lower_gt_zero",
        "bootstrap_seed": 9,
        "bootstrap_replicates": 20,
    }), encoding="utf-8")
    monkeypatch.setattr(run_p5, "PROTOCOL", config)
    monkeypatch.setattr(run_p5, "DATA", data)
    monkeypatch.setattr(run_p5, "FREEZE", freeze)
    monkeypatch.setattr(run_p5, "AUDIT", audit)
    monkeypatch.setattr(run_p5, "ACCESS", freeze / "access.json")
    predictions = pl.DataFrame({
        run_p5.ID: [3, 4, 5, 6],
        run_p5.CONTROL: [0.2, 0.5, 0.4, 0.6],
        run_p5.COMPONENT: [0.2, 0.5, 0.4, 0.6],
    })
    prepared = []
    for run_id in ("one", "two"):
        directory = tmp_path / run_id
        directory.mkdir()
        parquet = directory / "holdout_predictions.parquet"
        predictions.write_parquet(parquet)
        path = directory / "prepared.json"
        run_p5.save_json(path, {
            "run_id": run_id,
            "status": "HOLDOUT_PREDICTIONS_FROZEN",
            "protocol_sha256": sha256_file(config),
            "freeze_sha256": sha256_file(freeze / "freeze.json"),
            "predictions_sha256": sha256_file(parquet),
            "application_train_sha256": sha256_file(data / "application_train.csv"),
        })
        prepared.append(path)
    report = run_p5.evaluate(prepared[0])
    result = run_p5.read_json(report)
    assert result["selected"] == run_p5.CONTROL
    assert "holdout" in result["delong"]["method"]

    def no_more_labels(_):
        pytest.fail("An existing result should be reused before reading labels")

    monkeypatch.setattr(run_p5, "labels_for", no_more_labels)
    assert run_p5.evaluate(prepared[0]) == report
    with pytest.raises(ValueError, match="different frozen comparison"):
        run_p5.evaluate(prepared[1])
