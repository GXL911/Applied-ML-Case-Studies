"""P1.4B: quantify temporal exceptions without exporting IDs or labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from hcdr.relational_audit import scan
from hcdr.temporal_audit import ordinary_time


def exception_counts(
    frame: pl.LazyFrame, mask: pl.Expr, key: str, owner: str = "SK_ID_CURR"
) -> dict:
    """Count affected rows and distinct non-null entities and owners."""
    return frame.filter(mask.fill_null(False)).select(
        pl.len().alias("affected_rows"),
        pl.col(key).drop_nulls().n_unique().alias("affected_keys"),
        pl.col(owner).drop_nulls().n_unique().alias("affected_applications"),
        pl.col(owner).null_count().alias("unmapped_rows"),
    ).collect(engine="streaming").to_dicts()[0]


def before(left: str, right: str) -> pl.Expr:
    return ordinary_time(left) & ordinary_time(right) & (pl.col(left) < pl.col(right))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/audits"))
    args = parser.parse_args()
    root = args.data_dir
    bureau = scan(root, "bureau.csv")
    prev = scan(root, "previous_application.csv")
    inst = scan(root, "installments_payments.csv")
    results = []

    def record(
        table: str, frame: pl.LazyFrame, name: str, mask: pl.Expr, key: str
    ) -> None:
        print(f"Temporal exception: {table}.{name}", flush=True)
        results.append({
            "table": table, "check": name,
            **exception_counts(frame, mask, key),
        })

    update_positive = pl.col("DAYS_CREDIT_UPDATE") > 0
    update_zero = pl.col("DAYS_CREDIT_UPDATE") == 0
    credit_zero = pl.col("DAYS_CREDIT") == 0
    unsafe = update_positive | update_zero | credit_zero
    for name, mask in (
        ("update_positive", update_positive),
        ("update_zero", update_zero),
        ("credit_zero", credit_zero),
        ("conservative_exclusion_union", unsafe),
        ("end_before_credit", before("DAYS_ENDDATE_FACT", "DAYS_CREDIT")),
        ("update_before_credit", before("DAYS_CREDIT_UPDATE", "DAYS_CREDIT")),
        ("enddate_beyond_100_years", pl.col("DAYS_CREDIT_ENDDATE").abs() > 36525),
        ("actual_end_beyond_100_years", pl.col("DAYS_ENDDATE_FACT").abs() > 36525),
        ("update_beyond_100_years", pl.col("DAYS_CREDIT_UPDATE").abs() > 36525),
    ):
        record("bureau", bureau, name, mask, "SK_ID_BUREAU")

    # Join only the ID/owner/eligibility columns; no monetary attributes or labels.
    parent = bureau.select(
        "SK_ID_BUREAU", "SK_ID_CURR", unsafe.alias("_unsafe_parent"),
    ).collect(engine="streaming")
    if parent["SK_ID_BUREAU"].null_count():
        raise ValueError("Null bureau parent key")
    if parent["SK_ID_BUREAU"].n_unique() != parent.height:
        raise ValueError("Nonunique bureau parent key")
    balance = scan(root, "bureau_balance.csv").select(
        "SK_ID_BUREAU", "MONTHS_BALANCE",
    ).join(parent.lazy(), on="SK_ID_BUREAU", how="left")
    unmapped = pl.col("SK_ID_CURR").is_null()
    month_zero = pl.col("MONTHS_BALANCE") == 0
    parent_unsafe = pl.col("_unsafe_parent").fill_null(False)
    for name, mask in (
        ("month_zero_all", month_zero),
        ("month_zero_unmapped", month_zero & unmapped),
        ("month_zero_mapped", month_zero & ~unmapped),
        ("unsafe_parent_all_months", parent_unsafe),
        ("unsafe_parent_month_zero_overlap", parent_unsafe & month_zero),
        ("unmapped_all_months", unmapped),
        ("conservative_exclusion_union", unmapped | month_zero | parent_unsafe),
    ):
        record("bureau_balance", balance, name, mask, "SK_ID_BUREAU")

    for name, mask in (
        ("drawing_before_decision", before("DAYS_FIRST_DRAWING", "DAYS_DECISION")),
        ("first_version_due_positive",
         ordinary_time("DAYS_LAST_DUE_1ST_VERSION")
         & (pl.col("DAYS_LAST_DUE_1ST_VERSION") > 0)),
    ):
        record("previous_application", prev, name, mask, "SK_ID_PREV")

    record(
        "installments", inst, "payment_earlier_than_minus_2922",
        pl.col("DAYS_ENTRY_PAYMENT") < -2922, "SK_ID_PREV",
    )
    record(
        "installments", inst, "payment_date_null",
        pl.col("DAYS_ENTRY_PAYMENT").is_null(), "SK_ID_PREV",
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "p1_4b_exception_impact.csv"
    pl.DataFrame(results).write_csv(path)
    print(f"Aggregate report: {path}")
    print("No raw IDs or labels exported. Counts overlap unless explicitly disjoint.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
