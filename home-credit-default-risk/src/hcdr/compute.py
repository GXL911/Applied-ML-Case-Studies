"""Explicit LightGBM execution backend and isolated NVIDIA OpenCL preflight."""

from __future__ import annotations

import argparse
import subprocess
import sys

import lightgbm as lgb
import numpy as np


def training_config(reference: dict, device: str, platform_id: int = -1,
                    device_id: int = -1, max_bin: int = 255) -> dict:
    cfg = dict(reference)
    if device == "cpu":
        if max_bin != 255 or platform_id != -1 or device_id != -1:
            raise ValueError("GPU-only settings cannot change the CPU reference")
        return cfg
    if device != "gpu":
        raise ValueError("Native Windows LightGBM requires OpenCL device_type=gpu")
    if not 2 <= max_bin <= 255 or platform_id < -1 or device_id < -1:
        raise ValueError("Invalid GPU settings")
    cfg.pop("deterministic", None)
    cfg.pop("force_col_wise", None)
    cfg.update(device_type="gpu", gpu_platform_id=platform_id, gpu_device_id=device_id,
               gpu_use_dp=False, max_bin=max_bin)
    return cfg


def nvidia_device(log: str) -> str:
    devices = [line.strip() for line in log.splitlines() if "Using GPU Device:" in line]
    if not devices or not all("nvidia" in line.lower() for line in devices):
        raise RuntimeError("No NVIDIA OpenCL device confirmed; inspect platform/device IDs")
    return devices[-1]


def preflight(platform_id: int, device_id: int, max_bin: int) -> dict:
    """Run outside the training process, so an incompatible backend fails early."""
    command = [
        sys.executable, "-m", "hcdr.compute", "--probe",
        "--gpu-platform-id", str(platform_id), "--gpu-device-id", str(device_id),
        "--max-bin", str(max_bin),
    ]
    proc = subprocess.run(command, capture_output=True, text=True, errors="replace")
    log = proc.stdout + "\n" + proc.stderr
    print(log, flush=True)
    if proc.returncode:
        raise RuntimeError("LightGBM GPU preflight failed; no silent CPU fallback")
    device = nvidia_device(log)
    return {"backend": "OpenCL", "device_log": device, "platform_id": platform_id,
            "device_id": device_id, "max_bin": max_bin, "lightgbm_version": lgb.__version__}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--gpu-platform-id", type=int, default=-1)
    parser.add_argument("--gpu-device-id", type=int, default=-1)
    parser.add_argument("--max-bin", type=int, default=255)
    args = parser.parse_args()
    if not args.probe:
        print(preflight(args.gpu_platform_id, args.gpu_device_id, args.max_bin))
        return 0
    rng = np.random.default_rng(2026)
    x = rng.normal(size=(8192, 32)).astype(np.float32)
    y = (x[:, 0] + x[:, 1] > 0).astype(np.int8)
    x[:, -1] = rng.integers(0, 8, size=len(y))
    cfg = training_config(
        {"n_estimators": 10, "num_leaves": 31, "n_jobs": 4, "verbosity": 1},
        "gpu", args.gpu_platform_id, args.gpu_device_id, args.max_bin,
    )
    model = lgb.LGBMClassifier(**cfg)
    model.fit(x, y, categorical_feature=[31])
    if not np.isfinite(model.predict_proba(x[:64])).all():
        raise ValueError("Nonfinite GPU smoke-test predictions")
    print("GPU smoke test completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
