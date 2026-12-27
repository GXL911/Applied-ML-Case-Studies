from __future__ import annotations

import numpy as np
import pytest

import hcdr.run_p5 as p5


def test_encode_categories_fits_only_on_training_rows() -> None:
    raw = [["B", "A", "UNSEEN", None, "B"]]
    encoded = p5.encode_categories(raw, np.array([0, 1, 4]))
    values = encoded[0]
    assert values[0] == 1.0
    assert values[1] == 0.0
    assert np.isnan(values[2])
    assert np.isnan(values[3])
    assert values[4] == 1.0


def test_id_indices_requires_exact_sorted_subset() -> None:
    all_ids = np.array([10, 20, 30, 40], dtype=np.int64)
    assert p5._id_indices(all_ids, np.array([20, 40]), "test").tolist() == [1, 3]
    with pytest.raises(ValueError, match="exact subset"):
        p5._id_indices(all_ids, np.array([20, 41]), "test")


def test_validate_predictions_rejects_bad_probability_values() -> None:
    assert p5._validate_predictions(np.array([0.1, 0.9]), 2, "x").tolist() == [0.1, 0.9]
    with pytest.raises(ValueError, match="invalid probabilities"):
        p5._validate_predictions(np.array([0.1, 1.1]), 2, "x")
    with pytest.raises(ValueError, match="shape mismatch"):
        p5._validate_predictions(np.array([[0.1, 0.2]]), 2, "x")


def test_paired_bootstrap_is_deterministic_and_zero_for_identical_predictions() -> None:
    rng = np.random.default_rng(9)
    y = np.r_[np.zeros(120, dtype=np.int8), np.ones(40, dtype=np.int8)]
    p = rng.uniform(0.05, 0.95, size=y.size)
    first = p5._paired_bootstrap(y, p, p, replicates=100, seed=2026)
    second = p5._paired_bootstrap(y, p, p, replicates=100, seed=2026)
    assert first == second
    for result in first["deltas_candidate_minus_reference"].values():
        assert result["ci_95_percentile"] == [0.0, 0.0]
        assert result["probability_delta_positive"] == 0.0
        assert result["median"] == 0.0


def test_holdout_lock_is_exclusive_within_checkout(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(p5, "FREEZE_DIR", tmp_path)
    lock = p5.acquire_holdout_lock("run-1", "pred-hash", "protocol-hash")
    assert lock.is_file()
    with pytest.raises(FileExistsError, match="already consumed"):
        p5.acquire_holdout_lock("run-2", "other-pred-hash", "other-protocol-hash")
    content = p5._read_json(lock)
    assert content["run_id"] == "run-1"
    assert content["prediction_sha256"] == "pred-hash"


def test_fixed_protocol_weights_match_the_frozen_p5_candidate() -> None:
    assert p5.REFERENCE_WEIGHT == 0.5
    assert p5.CANDIDATE_WEIGHT == 0.5
    assert p5.REFERENCE == "E015_recent"
    assert p5.CANDIDATE == "E018_catboost_gpu"


def test_repository_p5_honors_recorded_local_access(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(p5, "FREEZE_DIR", tmp_path)
    (tmp_path / "p5_holdout_access.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="recorded local P5 run"):
        p5.acquire_holdout_lock("new-run", "pred", "protocol")
    with pytest.raises(RuntimeError, match="recorded local P5 run"):
        p5._run_prepare(tmp_path, tmp_path / "unused-manifest.yaml", 1000)
    assert not (tmp_path / "p5_holdout_consumed.json").exists()


def test_primary_decision_requires_positive_auc_and_positive_lower_bound() -> None:
    assert p5.primary_decision(0.001, 0.0001) == "ENSEMBLE_CONFIRMED_PRIMARY"
    assert p5.primary_decision(0.001, 0.0) == "E015_RETAINED_NO_HOLDOUT_CONFIRMATION"
    assert p5.primary_decision(-0.001, 0.0001) == "E015_RETAINED_NO_HOLDOUT_CONFIRMATION"


def test_protocol_inputs_require_complete_matching_hashes(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source.py"
    source.write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(p5, "SOURCE_HASH_PATHS", ("source.py",))
    protocol = {
        "input_code_and_config_hashes": {"source.py": p5.sha256_file(source)}
    }
    p5._verify_protocol_inputs(protocol)

    source.write_text("VALUE = 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        p5._verify_protocol_inputs(protocol)


def test_protocol_inputs_reject_missing_hash_entries(monkeypatch) -> None:
    monkeypatch.setattr(p5, "SOURCE_HASH_PATHS", ("source.py", "other.py"))
    with pytest.raises(ValueError, match="complete frozen code/config hash set"):
        p5._verify_protocol_inputs(
            {"input_code_and_config_hashes": {"source.py": "abc"}}
        )


def test_prediction_freeze_is_single_and_bound_to_one_run(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(p5, "FREEZE_DIR", tmp_path)
    marker = p5.acquire_prediction_freeze("run-1", "pred", "protocol", "ids")
    assert marker.is_file()
    p5.verify_prediction_freeze("run-1", "pred", "protocol", "ids")
    with pytest.raises(FileExistsError, match="second prediction run"):
        p5.acquire_prediction_freeze("run-2", "other", "other", "other")
    with pytest.raises(ValueError, match="single frozen Holdout prediction set"):
        p5.verify_prediction_freeze("run-2", "pred", "protocol", "ids")


def test_holdout_policy_requires_every_one_shot_restriction() -> None:
    policy = {
        "one_prediction_run": True,
        "one_adjudication_run": True,
        "no_holdout_tuning": True,
        "no_holdout_calibration": True,
        "no_alternative_blend_grid": True,
    }
    p5._verify_holdout_policy({"holdout_policy": policy})
    policy["one_prediction_run"] = False
    with pytest.raises(ValueError, match="one-shot Holdout restrictions"):
        p5._verify_holdout_policy({"holdout_policy": policy})
