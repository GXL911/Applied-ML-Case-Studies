# P4 — GPU-first fixed-representation model comparison

P3C CPU run accepted, E015 289 inputs, AUC .785220155. Do not rerun P1–P3C. Preserve the exact uploaded P3C summary (SHA-256 3dd250dd634d49f9d859d6e72a2ca19b9baeecda58e93b960960f91e6e947f5d) and all local OOF and frozen assignment files.

From home-credit-default-risk in hcdr-research:

    git pull --ff-only
    nvidia-smi
    python -m pip show catboost xgboost

If missing/incompatible, install the optional packages only (avoid broad upgrades):

    python -m pip install "catboost>=1.2,<2" "xgboost>=3,<4"

Preserve NumPy 2.4.6, Polars 2.2.0, scikit-learn 1.9.1 and LightGBM 4.7.0; runner refuses changed core versions. If dependency resolution changes these, inspect and restore or use a separate cloned environment; do not overwrite previous outputs. Actual installed versions recorded, no claim of hardware compatibility until preflight.

    python -m hcdr.run_p4

Default E018 CatBoost CUDA + E019 XGBoost CUDA, 10 full fits plus two small synthetic GPU probes. If one backend fails, run the other explicitly: --models catboost or --models xgboost. Optional --models lightgbm executes E020 (5 fits), with NVIDIA OpenCL preflight. Use --probe-only to check without full CV. No silent CPU training fallback. XGBoost checks trained booster device; host prediction may run on CPU. CatBoost explicitly requests GPU, checks CUDA count, and must finish GPU fit. GPU memory peak not automatically measured; nvidia-smi -l 1 in separate terminal. OpenCL IDs independent of CUDA IDs.

All models use E015 features (120 original + 8 ratios + 105 direct + 56 recent). Verify immutable input/report/OOF hashes and E015 metrics; rebuild direct and window profiles and compare counts, column names and missingness (not independent full feature value hash). Same five frozen folds, 246008 development. No hierarchy, no relaxed bureau, no label-dependent feature construction outside model fitting. CatBoost receives native strings, XGBoost/LightGBM fold-local categorical codes, unknown/null NaN. Compare complete learner pipelines, not isolated architecture or matched FLOP budget. Fixed 1200 iterations, learning rate .03, no search, no early stopping on outer folds. CatBoost depth 6, Bernoulli .8, single CTR complexity, border count 128, GPU RAM fraction .75. XGBoost depth 6, hist 255, subsample/colsample .8. Optional LightGBM keeps original learning settings; OpenCL numerical differences possible. GPU nondeterminism possible; report version, requested device, timing and metric deltas. A CPU-to-different-model runtime contrast is not a pure hardware speedup.

Primary OOF AUC; secondary AP/log loss/Brier, fold stability and 32 existing subgroup slices. E015 CPU remains comparator; no final champion declaration without review. No holdout metrics, test predictions, calibration fitting or leaderboard selection. Four new synthetic configuration/profile tests, 59 total expected. No new real hardware test by reviewer.

Default output reports/audits/p4_gpu_summary.json; explicit subset output p4_gpu_<models>_summary.json. Upload only aggregate summary; run-specific OOF and report stay local in artifacts/experiments/P4-*. Optional subset outputs are separate. P5 will address paired OOF uncertainty, domain-score stress, cross-fitted calibration and final candidate selection. Do not continually optimize development folds.
