import pytest

from hcdr.compute import nvidia_device, training_config


def test_gpu_preserves_learning_parameters_and_reference():
    base = {"n_estimators": 1200, "random_state": 2026,
            "deterministic": True, "force_col_wise": True}
    gpu = training_config(base, "gpu", 1, 0)
    assert gpu["device_type"] == "gpu"
    assert gpu["gpu_platform_id"] == 1 and gpu["gpu_device_id"] == 0
    assert gpu["max_bin"] == 255
    assert gpu["n_estimators"] == 1200 and gpu["random_state"] == 2026
    assert "deterministic" not in gpu and "force_col_wise" not in gpu
    assert base["deterministic"] is True and "device_type" not in base


def test_cpu_preserves_original_config():
    base = {"deterministic": True, "n_jobs": 4}
    assert training_config(base, "cpu") == base
    with pytest.raises(ValueError, match="GPU-only"):
        training_config(base, "cpu", max_bin=63)


def test_reject_unsupported_device_and_bins():
    with pytest.raises(ValueError):
        training_config({}, "cuda")
    with pytest.raises(ValueError):
        training_config({}, "gpu", max_bin=256)


def test_preflight_requires_nvidia_device_log():
    line = "[LightGBM] [Info] Using GPU Device: NVIDIA GeForce RTX 4070, Vendor: NVIDIA"
    assert nvidia_device(line) == line
    for log in ("GPU trainer", "Using GPU Device: Intel CPU, Vendor: Intel"):
        with pytest.raises(RuntimeError, match="No NVIDIA"):
            nvidia_device(log)
