"""P1.3A: bounded-batch, aggregate-only column profiles without target analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from hcdr.relational_audit import scan

TABLES = (
    "application_train.csv",
    "application_test.csv",
    "bureau.csv",
    "bureau_balance.csv",
    "previous_application.csv",
    "POS_CASH_balance.csv",
    "credit_card_balance.csv",
    "installments_payments.csv",
)
FIELDS = (
    "null_rows",
    "nan_rows",
    "infinite_rows",
    "distinct_nonmissing",
    "zero_rows",
    "negative_rows",
    "positive_rows",
    "sentinel_365243_rows",
    "blank_string_rows",
    "xna_rows",
    "xap_rows",
    "unknown_rows",
    "min_finite",
    "max_finite",
    "q25_finite",
    "median_finite",
    "q75_finite",
)


def profile_batch(
    frame: pl.LazyFrame, columns: list[str], *, quantiles: bool = False
) -> list[dict]:
    """Profile columns with exact counts; optional exact finite-value quantiles.

    Nulls reflect the existing CSV parser: empty/NA/NaN tokens may be normalized
    to null before this function runs. No source values are modified or exported.
    """
    schema = frame.collect_schema()
    exprs = [pl.len().cast(pl.Int64).alias("_rows")]
    for i, name in enumerate(columns):
        c = pl.col(name)
        dtype = schema[name]
        missing = c.is_null()
        exprs.append(missing.sum().cast(pl.Int64).alias(f"{i}_null_rows"))
        if dtype.is_float():
            missing = missing | c.is_nan().fill_null(False)
            exprs.extend(
                [
                    c.is_nan().fill_null(False).sum().cast(pl.Int64).alias(f"{i}_nan_rows"),
                    c.is_infinite()
                    .fill_null(False)
                    .sum()
                    .cast(pl.Int64)
                    .alias(f"{i}_infinite_rows"),
                ]
            )
        exprs.append(
            c.filter(~missing).n_unique().cast(pl.Int64).alias(f"{i}_distinct_nonmissing")
        )
        if dtype.is_numeric():
            finite = c.is_not_null()
            if dtype.is_float():
                finite = finite & c.is_finite().fill_null(False)
            value = c.filter(finite)
            # Skip numeric value diagnostics on identifiers. Key audits are separate.
            if not name.startswith("SK_ID_"):
                for label, predicate in (
                    ("zero_rows", value == 0),
                    ("negative_rows", value < 0),
                    ("positive_rows", value > 0),
                ):
                    exprs.append(predicate.sum().cast(pl.Int64).alias(f"{i}_{label}"))
                if name.startswith("DAYS_"):
                    exprs.append(
                        (value == 365243)
                        .sum()
                        .cast(pl.Int64)
                        .alias(f"{i}_sentinel_365243_rows")
                    )
                exprs.extend(
                    [
                        value.min().cast(pl.Float64).alias(f"{i}_min_finite"),
                        value.max().cast(pl.Float64).alias(f"{i}_max_finite"),
                    ]
                )
                if quantiles:
                    for label, q in (
                        ("q25_finite", 0.25),
                        ("median_finite", 0.5),
                        ("q75_finite", 0.75),
                    ):
                        exprs.append(
                            value.quantile(q, interpolation="linear")
                            .cast(pl.Float64)
                            .alias(f"{i}_{label}")
                        )
        elif dtype == pl.String:
            normalized = c.str.strip_chars().str.to_uppercase()
            for label, token in (
                ("blank_string_rows", ""),
                ("xna_rows", "XNA"),
                ("xap_rows", "XAP"),
                ("unknown_rows", "UNKNOWN"),
            ):
                exprs.append(
                    (normalized == token).fill_null(False).sum()
                    .cast(pl.Int64).alias(f"{i}_{label}")
                )

    result = frame.select(exprs).collect(engine="streaming").to_dicts()[0]
    rows = result["_rows"]
    records = []
    for i, name in enumerate(columns):
        record = {"column": name, "dtype": str(schema[name]), "rows": rows}
        for field in FIELDS:
            record[field] = result.get(f"{i}_{field}")
        missing_rows = record["null_rows"] + (record["nan_rows"] or 0)
        if not 0 <= missing_rows <= rows:
            raise ValueError(f"Missing count out of range: {name}")
        record["missing_rows"] = missing_rows
        record["missing_pct"] = 100 * missing_rows / rows if rows else None
        records.append(record)
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/audits"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--quantiles", action="store_true", help="Exact; may need more RAM.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    records = []
    for table in TABLES:
        frame = scan(args.data_dir, table)
        columns = [name for name in frame.collect_schema().names() if name != "TARGET"]
        print(f"Profiling {table}: {len(columns)} columns", flush=True)
        for start in range(0, len(columns), args.batch_size):
            batch = columns[start : start + args.batch_size]
            profiles = profile_batch(frame, batch, quantiles=args.quantiles)
            records.extend({"table": table, **record} for record in profiles)
        print(f"Completed {table}", flush=True)

    output = pl.DataFrame(records, infer_schema_length=None)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "p1_3_column_profile.csv"
    output.write_csv(path)
    summary = output.group_by("table").agg(
        pl.len().alias("profiled_columns"),
        (pl.col("missing_rows") > 0).sum().alias("columns_with_missing"),
        (pl.col("missing_pct") == 100).sum().alias("all_missing_columns"),
        (pl.col("missing_pct") >= 50).sum().alias("columns_missing_ge_50pct"),
        pl.col("missing_pct").max().alias("max_missing_pct"),
    ).sort("table")
    summary.write_csv(args.output_dir / "p1_3_table_summary.csv")
    print(summary)
    print(f"Column profile: {path}")
    print("Diagnostic only; no imputation, dropping, encoding, or model fitting.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
