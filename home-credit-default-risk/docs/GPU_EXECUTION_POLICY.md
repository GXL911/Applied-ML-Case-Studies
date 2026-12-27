# GPU-first execution policy — Windows / NVIDIA

2026-11-25. Hardware reported by operator: RTX 4070 8 GB, Windows 11.
Keep Polars aggregation, data validation and scoring on CPU. Prefer GPU for tree training; native Windows LightGBM uses OpenCL device_type=gpu, not device_type=cuda. CatBoost/XGBoost CUDA are planned for P4, not implemented in this change. GPU does not guarantee speedup for small tabular data. No environment reinstall until the smoke test identifies a concrete failure.

## Run P3C

    git pull --ff-only
    nvidia-smi
    python -m hcdr.run_p3c --device gpu

GPU is the default. The runner first executes a synthetic LightGBM GPU fit in a subprocess and requires the NVIDIA device line. It fails rather than silently falling back to CPU. The preflight can also be run separately with python -m hcdr.compute. If the default OpenCL device is not NVIDIA, use the actual OpenCL platform and device IDs from an OpenCL device enumerator; pass --gpu-platform-id N --gpu-device-id M to both commands. CUDA indices from nvidia-smi are not necessarily OpenCL indices. If a GPU build or driver is missing, report the error before changing dependencies; preserve the reviewed environment. Explicit CPU fallback: python -m hcdr.run_p3c --device cpu.

GPU mode fits E011_gpu_control on the same five folds, same 233 feature columns and model learning parameters before each fold's E012–E017. 35 fits total, rather than 30 on CPU. Historic E011 CPU OOF is verified and retained, and both CPU-reference and matched-device deltas are reported. The GPU control is not a new feature intervention. All GPU candidates share backend and bin count. Remove CPU-only deterministic/force_col_wise settings; single-precision GPU histogram accumulation, default max_bin=255 preserved. Exact numerical equality across backends or GPU reruns not guaranteed. A faster max_bin=63 is an optional separate experiment (--max-bin 63), not a silent substitution. No GPU feature pipeline migration, holdout use, test predictions or E017 promotion.

Backend comparison uses recorded historical CPU E011 fold wall times and current GPU E011 fold wall times, including fold matrix assembly and evaluation; different sessions and OpenCL warm-up limit inference. nvidia-smi -l 1 in a second terminal can monitor utilization and memory; peak GPU memory not automatically sampled by this implementation. No parallel fold training on one 8GB card by default. Preserve prior summaries and immutable run folders.

References:
- https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html
- https://lightgbm.readthedocs.io/en/stable/GPU-Targets.html
- https://lightgbm.readthedocs.io/en/stable/Parameters.html
- https://catboost.ai/docs/en/concepts/python-installation
- https://xgboost.readthedocs.io/en/stable/gpu/

Four synthetic configuration/log parser tests added; hardware probe and actual model training still require the operator machine.
