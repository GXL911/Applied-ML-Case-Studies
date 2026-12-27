
import polars as pl

paths = {
    "E015": r"artifacts\experiments\P3C-20261125T131148990162Z\oof.parquet",
    "E018_E019": r"artifacts\experiments\P4-20261125T143940295466Z\oof.parquet",
    "E020": r"artifacts\experiments\P4-20261125T161030683544Z\oof.parquet",
}

frames = {name: pl.read_parquet(path) for name, path in paths.items()}

# 1. Basic integrity
print("===== BASIC INTEGRITY =====")

for name, df in frames.items():
    unique_ids = df["SK_ID_CURR"].n_unique()
    print(
        name,
        "rows =", df.height,
        "unique_ids =", unique_ids,
        "duplicate_rows =", df.height - unique_ids,
        "null_ids =", df["SK_ID_CURR"].null_count(),
    )

# 2. Prepare canonical prediction frames
base = frames["E015"].select(
    "SK_ID_CURR",
    "fold",
    "E015_recent",
)

cat = frames["E018_E019"].select(
    "SK_ID_CURR",
    pl.col("fold").alias("fold_cat"),
    pl.col("E015_recent").alias("E015_cat"),
    "E018_catboost_gpu",
    "E019_xgboost_gpu",
)

lgb = frames["E020"].select(
    "SK_ID_CURR",
    pl.col("fold").alias("fold_lgb"),
    pl.col("E015_recent").alias("E015_lgb"),
    "E020_lightgbm_gpu",
)

# Stop if any source contains duplicate IDs
if any(
    df.height != df["SK_ID_CURR"].n_unique()
    for df in [base, cat, lgb]
):
    raise ValueError("Duplicate SK_ID_CURR detected.")

# 3. Compare complete ID sets
print("\n===== ID SET COMPARISON =====")

for name, other in [("CAT", cat), ("LGB", lgb)]:
    missing = base.select("SK_ID_CURR").join(
        other.select("SK_ID_CURR"),
        on="SK_ID_CURR",
        how="anti",
    ).height

    extra = other.select("SK_ID_CURR").join(
        base.select("SK_ID_CURR"),
        on="SK_ID_CURR",
        how="anti",
    ).height

    print(name, "missing =", missing, "extra =", extra)

# 4. Keyed one-to-one joins
joined = (
    base
    .join(cat, on="SK_ID_CURR", how="left")
    .join(lgb, on="SK_ID_CURR", how="left")
)

print("\n===== JOIN =====")
print("Joined rows:", joined.height)

# 5. Fold consistency
print("\n===== FOLD CONSISTENCY =====")

for col in ["fold_cat", "fold_lgb"]:
    mismatch = joined.filter(
        pl.col("fold") != pl.col(col)
    ).height

    print(col, "mismatches =", mismatch)

# 6. E015 baseline consistency
print("\n===== BASELINE CONSISTENCY =====")

for col in ["E015_cat", "E015_lgb"]:
    diff = (pl.col("E015_recent") - pl.col(col)).abs()

    max_diff = joined.select(diff.max()).item()
    mismatch = joined.filter(diff > 1e-12).height

    print(
        col,
        "max_abs_diff =", max_diff,
        "mismatches =", mismatch,
    )

# 7. Prediction validity
print("\n===== PREDICTION VALIDITY =====")

prediction_cols = [
    "E015_recent",
    "E018_catboost_gpu",
    "E019_xgboost_gpu",
    "E020_lightgbm_gpu",
]

for col in prediction_cols:
    s = joined[col]

    non_finite = joined.select(
        (~pl.col(col).is_finite()).sum()
    ).item()

    print(
        col,
        "null =", s.null_count(),
        "non_finite =", non_finite,
        "min =", s.min(),
        "max =", s.max(),
    )

# 8. Final audit
print("\n===== FINAL =====")

checks = {
    "row_count": joined.height == 246008,
    "all_ids_unique": (
        base.height == base["SK_ID_CURR"].n_unique()
        and cat.height == cat["SK_ID_CURR"].n_unique()
        and lgb.height == lgb["SK_ID_CURR"].n_unique()
    ),
    "same_id_sets": (
        base.select("SK_ID_CURR").join(
            cat.select("SK_ID_CURR"),
            on="SK_ID_CURR", how="anti"
        ).height == 0
        and base.select("SK_ID_CURR").join(
            lgb.select("SK_ID_CURR"),
            on="SK_ID_CURR", how="anti"
        ).height == 0
    ),
    "fold_consistent": (
        joined.filter(pl.col("fold") != pl.col("fold_cat")).height == 0
        and joined.filter(pl.col("fold") != pl.col("fold_lgb")).height == 0
    ),
    "baseline_consistent": all(
        joined.filter(
            (pl.col("E015_recent") - pl.col(c)).abs() > 1e-12
        ).height == 0
        for c in ["E015_cat", "E015_lgb"]
    ),
    "predictions_valid": all(
        joined[c].null_count() == 0
        and joined.select((~pl.col(c).is_finite()).sum()).item() == 0
        and joined[c].min() >= 0
        and joined[c].max() <= 1
        for c in prediction_cols
    ),
}

for name, passed in checks.items():
    print(f"{name}: {'PASS' if passed else 'FAIL'}")

print(
    "\nOVERALL:",
    "PASS" if all(checks.values()) else "FAIL"
)
