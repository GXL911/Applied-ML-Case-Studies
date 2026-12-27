"""P1.4A: relative-time evidence, not automatic leakage classification."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import polars as pl

from hcdr.relational_audit import scan

TIME_FIELDS = {
    "application_train.csv": (
        "DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_REGISTRATION",
        "DAYS_ID_PUBLISH", "DAYS_LAST_PHONE_CHANGE",
    ),
    "application_test.csv": (
        "DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_REGISTRATION",
        "DAYS_ID_PUBLISH", "DAYS_LAST_PHONE_CHANGE",
    ),
    "bureau.csv": (
        "DAYS_CREDIT", "DAYS_CREDIT_ENDDATE", "DAYS_ENDDATE_FACT", "DAYS_CREDIT_UPDATE",
    ),
    "bureau_balance.csv": ("MONTHS_BALANCE",),
    "previous_application.csv": (
        "DAYS_DECISION", "DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE",
        "DAYS_LAST_DUE_1ST_VERSION", "DAYS_LAST_DUE", "DAYS_TERMINATION",
    ),
    "POS_CASH_balance.csv": ("MONTHS_BALANCE",),
    "credit_card_balance.csv": ("MONTHS_BALANCE",),
    "installments_payments.csv": ("DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT"),
}


def ordinary_time(column: str) -> pl.Expr:
    """Exclude candidate sentinel for diagnostic arithmetic, not raw cleaning."""
    c = pl.col(column)
    valid = c.is_finite().fill_null(False)
    if column.startswith("DAYS_"):
        valid = valid & (c != 365243).fill_null(False)
    return valid


def time_profile(frame: pl.LazyFrame, column: str) -> dict:
    c = pl.col(column)
    valid = ordinary_time(column)
    sentinel = (c == 365243).fill_null(False) if column.startswith("DAYS_") else pl.lit(False)
    result = frame.select(
        pl.len().alias("rows"),
        c.is_null().sum().alias("null_rows"),
        (c.is_not_null() & ~c.is_finite().fill_null(False)).sum().alias("nonfinite_rows"),
        pl.when(sentinel).then(1).otherwise(0).sum().alias("sentinel_rows")
        if column.startswith("DAYS_") else pl.lit(0).alias("sentinel_rows"),
        (valid & (c < 0)).sum().alias("negative_rows"),
        (valid & (c == 0)).sum().alias("zero_rows"),
        (valid & (c > 0)).sum().alias("positive_rows"),
        c.filter(valid).min().alias("ordinary_min"),
        c.filter(valid).max().alias("ordinary_max"),
    ).collect(engine="streaming").to_dicts()[0]
    partition = (
        "null_rows", "nonfinite_rows", "sentinel_rows", "negative_rows", "zero_rows",
        "positive_rows",
    )
    if sum(result[key] for key in partition) != result["rows"]:
        raise ValueError(f"Time profile does not reconcile: {column}")
    return result


def chronology(frame: pl.LazyFrame, left: str, right: str) -> dict:
    """Compare ordinary numeric relative dates; no automatic error verdict."""
    valid = ordinary_time(left) & ordinary_time(right)
    a, b = pl.col(left), pl.col(right)
    result = frame.select(
        pl.len().alias("rows"),
        valid.sum().alias("comparable_rows"),
        (valid & (a < b)).sum().alias("left_before_right"),
        (valid & (a == b)).sum().alias("same_day"),
        (valid & (a > b)).sum().alias("left_after_right"),
    ).collect(engine="streaming").to_dicts()[0]
    result["not_comparable"] = result["rows"] - result["comparable_rows"]
    if sum(result[k] for k in (
        "left_before_right", "same_day", "left_after_right"
    )) != result["comparable_rows"]:
        raise ValueError(f"Chronology does not reconcile: {left}, {right}")
    return result


def dictionary_rows(path: Path, wanted: set[str]) -> tuple[str, list[dict]]:
    """Read the supplied field dictionary strictly, with explicit encoding fallback."""
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            with path.open(encoding=encoding, newline="") as handle:
                reader = csv.DictReader(handle)
                if not {"Table", "Row", "Description"}.issubset(reader.fieldnames or []):
                    raise ValueError("Unexpected dictionary header")
                rows = [
                    {
                        "dictionary_table": row["Table"],
                        "column": row["Row"].strip(),
                        "description": row["Description"],
                        "special": row.get("Special", ""),
                    }
                    for row in reader
                    if row.get("Row", "").strip() in wanted
                ]
            return encoding, rows
        except UnicodeDecodeError:
            continue
    raise ValueError("Unable to decode official local dictionary")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/audits"))
    args = parser.parse_args()
    profiles = []
    pairs = []
    comparisons = {
        "bureau.csv": (
            ("DAYS_ENDDATE_FACT", "DAYS_CREDIT"),
            ("DAYS_CREDIT_UPDATE", "DAYS_CREDIT"),
        ),
        "previous_application.csv": (
            ("DAYS_FIRST_DRAWING", "DAYS_DECISION"),
            ("DAYS_FIRST_DUE", "DAYS_DECISION"),
            ("DAYS_LAST_DUE", "DAYS_FIRST_DUE"),
            ("DAYS_TERMINATION", "DAYS_DECISION"),
        ),
        "installments_payments.csv": (("DAYS_ENTRY_PAYMENT", "DAYS_INSTALMENT"),),
    }
    for table, fields in TIME_FIELDS.items():
        print(f"Temporal audit: {table}", flush=True)
        frame = scan(args.data_dir, table)
        for column in fields:
            profiles.append({"table": table, "column": column, **time_profile(frame, column)})
        for left, right in comparisons.get(table, ()):
            pairs.append({
                "table": table, "left": left, "right": right,
                **chronology(frame, left, right),
            })
    wanted = {column for fields in TIME_FIELDS.values() for column in fields}
    encoding, definitions = dictionary_rows(
        args.data_dir / "HomeCredit_columns_description.csv", wanted
    )
    absent = sorted(wanted - {row["column"] for row in definitions})
    print(f"Dictionary encoding: {encoding}; unmatched field names: {absent}", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(profiles, infer_schema_length=None).write_csv(
        args.output_dir / "p1_4a_time_profile.csv"
    )
    pl.DataFrame(pairs, infer_schema_length=None).write_csv(
        args.output_dir / "p1_4a_chronology.csv"
    )
    pl.DataFrame(
        definitions,
        schema={
            "dictionary_table": pl.String, "column": pl.String,
            "description": pl.String, "special": pl.String,
        },
    ).write_csv(args.output_dir / "p1_4a_dictionary_extract.csv")
    print("Relative-time diagnostics complete. No point-in-time eligibility is assumed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
