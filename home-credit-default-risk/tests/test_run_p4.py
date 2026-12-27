import json

import numpy as np
import pytest

from hcdr.run_p4 import IDS, cuda_device, model_config, verify_profile


def test_gpu_model_config_is_explicit():
    assert model_config("catboost", {}, -1, -1)["task_type"] == "GPU"
    xgb = model_config("xgboost", {}, -1, -1)
    assert xgb["device"] == "cuda:0" and xgb["tree_method"] == "hist"
    assert xgb["enable_categorical"] is True
    assert len(set(IDS.values())) == 3


def test_xgboost_cpu_fallback_is_rejected():
    def config(device):
        return json.dumps({"learner": {"generic_param": {"device": device}}})

    assert cuda_device(config("cuda:0")) == "cuda:0"
    with pytest.raises(RuntimeError, match="did not train on CUDA"):
        cuda_device(config("cpu"))


def test_profile_rebuild_checks_missingness_and_counts():
    profile = {"block": "T", "features": ["a"], "eligible_rows": 2,
               "covered_applications": 2}
    expected = {**profile, "missing_counts": {"a": 1}}
    matrix = np.array([[1.0], [np.nan]])
    assert verify_profile(profile, expected, matrix) == expected
    with pytest.raises(ValueError, match="missing_counts"):
        verify_profile(profile, expected, np.ones((2, 1)))


def test_optional_opencl_configuration_does_not_mutate_reference():
    ref = {"deterministic": True, "force_col_wise": True, "n_estimators": 1200}
    cfg = model_config("lightgbm", ref, 1, 0)
    assert cfg["device_type"] == "gpu"
    assert cfg["gpu_platform_id"] == 1
    assert cfg["n_estimators"] == 1200
    assert ref["deterministic"] is True
