"""P1.3B: targeted, target-free joint-missingness and tail diagnostics."""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from hcdr.relational_audit import scan

HOUSING = (
    "APARTMENTS", "BASEMENTAREA", "YEARS_BEGINEXPLUATATION", "YEARS_BUILD",
    "COMMONAREA", "ELEVATORS", "ENTRANCES", "FLOORSMAX", "FLOORSMIN",
    "LANDAREA", "LIVINGAPARTMENTS", "LIVINGAREA", "NONLIVINGAPARTMENTS",
    "NONLIVINGAREA",
)
LIFECYCLE = (
    "DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE", "DAYS_LAST_DUE_1ST_VERSION",
    "DAYS_LAST_DUE", "DAYS_TERMINATION", "NFLAG_INSURED_ON_APPROVAL",
)
DRAWINGS = tuple(
    f"{kind}_DRAWINGS_{channel}_CURRENT"
    for kind in ("AMT", "CNT")
    for channel in ("ATM", "OTHER", "POS")
)


def null_mask(column: str) -> pl.Expr:
    return pl.col(column).is_null()


def sentinel_mask(column: str) -> pl.Expr:
    return (pl.col(column) == 365243).fill_null(False)


def token_mask(column: str, token: str) -> pl.Expr:
    return (pl.col(column) == token).fill_null(False)


def joint_masks(frame: pl.LazyFrame, masks: list[pl.Expr]) -> dict:
    """Measure actual within-row agreement, not equality of marginal counts."""
    if len(masks) < 2:
        raise ValueError("Joint audit requires at least two masks")
    masks = [m.fill_null(False) for m in masks]
    any_true = pl.any_horizontal(masks)
    all_true = pl.all_horizontal(masks)
    result = frame.select(
        pl.len().alias("rows"),
        all_true.sum().alias("all_true"),
        any_true.sum().alias("any_true"),
        (any_true & ~all_true).sum().alias("mixed_rows"),
        (~any_true).sum().alias("all_false"),
    ).collect(engine="streaming").to_dicts()[0]
    if result["all_true"] + result["mixed_rows"] + result["all_false"] != result["rows"]:
        raise ValueError("Joint-mask counts do not reconcile")
    return result


def conditional_counts(
    frame: pl.LazyFrame, group: str, masks: dict[str, pl.Expr]
) -> list[dict]:
    """Return aggregate counts by a categorical context."""
    result = frame.group_by(group).agg(
        pl.len().alias("rows"),
        *[expr.fill_null(False).sum().alias(name) for name, expr in masks.items()],
    ).sort(group).collect(engine="streaming")
    return result.to_dicts()


def tail_profile(frame: pl.LazyFrame, column: str) -> dict:
    """Exact finite numeric quantiles; one column per scan."""
    c = pl.col(column)
    valid = c.filter(c.is_finite().fill_null(False))
    result = frame.select(
        pl.len().alias("rows"),
        valid.len().alias("finite_rows"),
        valid.min().alias("min"),
        *[
            valid.quantile(q, interpolation="linear").alias(label)
            for label, q in (
                ("p01", .01), ("p50", .5), ("p95", .95),
                ("p99", .99), ("p999", .999),
            )
        ],
        valid.max().alias("max"),
    ).collect(engine="streaming").to_dicts()[0]
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/audits"))
    parser.add_argument("--tails", action="store_true", help="Include exact tail quantiles.")
    args = parser.parse_args()
    joints = []
    contexts = []
    tails = []

    def joint(table: str, frame: pl.LazyFrame, name: str, masks: list[pl.Expr]) -> None:
        joints.append({"table": table, "check": name, **joint_masks(frame, masks)})

    def context(
        table: str, frame: pl.LazyFrame, group: str, masks: dict[str, pl.Expr]
    ) -> None:
        for row in conditional_counts(frame, group, masks):
            for name in masks:
                contexts.append({
                    "table": table, "group_field": group, "group_value": row[group],
                    "metric": name, "rows": row["rows"], "flagged_rows": row[name],
                    "flagged_pct": 100 * row[name] / row["rows"],
                })

    def profile_tails(table: str, frame: pl.LazyFrame, columns: tuple[str, ...]) -> None:
        if args.tails:
            for column in columns:
                print(f"Quantiles: {table}.{column}", flush=True)
                tails.append({"table": table, "column": column, **tail_profile(frame, column)})

    for split in ("train", "test"):
        table = f"application_{split}.csv"
        frame = scan(args.data_dir, table)
        print(f"Joint and conditional audit: {table}", flush=True)
        for base in HOUSING:
            joint(table, frame, base, [
                null_mask(f"{base}_{suffix}") for suffix in ("AVG", "MODE", "MEDI")
            ])
        joint(table, frame, "bureau_request_windows", [
            null_mask(f"AMT_REQ_CREDIT_BUREAU_{suffix}")
            for suffix in ("HOUR", "DAY", "WEEK", "MON", "QRT", "YEAR")
        ])
        joint(table, frame, "social_circle", [
            null_mask(f"{prefix}_{days}_CNT_SOCIAL_CIRCLE")
            for prefix in ("OBS", "DEF") for days in (30, 60)
        ])
        joint(table, frame, "employment_sentinel_vs_org_xna", [
            sentinel_mask("DAYS_EMPLOYED"), token_mask("ORGANIZATION_TYPE", "XNA")
        ])
        context(table, frame, "NAME_INCOME_TYPE", {
            "employment_sentinel": sentinel_mask("DAYS_EMPLOYED"),
            "org_xna": token_mask("ORGANIZATION_TYPE", "XNA"),
            "ext_source_1_null": null_mask("EXT_SOURCE_1"),
        })
        context(table, frame, "FLAG_OWN_CAR", {"car_age_null": null_mask("OWN_CAR_AGE")})
        profile_tails(table, frame, ("AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY"))

    table = "previous_application.csv"
    frame = scan(args.data_dir, table)
    print(f"Joint and conditional audit: {table}", flush=True)
    for name, fields in (
        ("interest_rates", ("RATE_INTEREST_PRIMARY", "RATE_INTEREST_PRIVILEGED")),
        ("down_payment", ("AMT_DOWN_PAYMENT", "RATE_DOWN_PAYMENT")),
        ("lifecycle", LIFECYCLE),
    ):
        joint(table, frame, name, [null_mask(c) for c in fields])
    context(table, frame, "NAME_CONTRACT_STATUS", {
        **{f"null_{c}": null_mask(c) for c in LIFECYCLE},
        **{f"sentinel_{c}": sentinel_mask(c) for c in LIFECYCLE if c.startswith("DAYS_")},
        "interest_null": null_mask("RATE_INTEREST_PRIMARY"),
        "down_payment_null": null_mask("AMT_DOWN_PAYMENT"),
        "reject_xap": token_mask("CODE_REJECT_REASON", "XAP"),
        "reject_xna": token_mask("CODE_REJECT_REASON", "XNA"),
    })

    table = "bureau.csv"
    frame = scan(args.data_dir, table)
    print(f"Conditional audit: {table}", flush=True)
    context(table, frame, "CREDIT_ACTIVE", {
        f"null_{c}": null_mask(c) for c in (
            "AMT_ANNUITY", "AMT_CREDIT_MAX_OVERDUE", "DAYS_ENDDATE_FACT",
            "AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM_LIMIT",
        )
    })
    profile_tails(table, frame, ("AMT_CREDIT_SUM", "AMT_CREDIT_MAX_OVERDUE"))

    table = "credit_card_balance.csv"
    frame = scan(args.data_dir, table)
    print(f"Joint and conditional audit: {table}", flush=True)
    joint(table, frame, "drawing_channels", [null_mask(c) for c in DRAWINGS])
    joint(table, frame, "installment_regularity", [
        null_mask("AMT_INST_MIN_REGULARITY"), null_mask("CNT_INSTALMENT_MATURE_CUM")
    ])
    context(table, frame, "NAME_CONTRACT_STATUS", {
        "drawing_atm_null": null_mask("AMT_DRAWINGS_ATM_CURRENT"),
        "payment_null": null_mask("AMT_PAYMENT_CURRENT"),
        "limit_zero": pl.col("AMT_CREDIT_LIMIT_ACTUAL") == 0,
        "balance_negative": pl.col("AMT_BALANCE") < 0,
    })
    profile_tails(table, frame, ("AMT_BALANCE", "SK_DPD"))

    table = "POS_CASH_balance.csv"
    frame = scan(args.data_dir, table)
    print(f"Joint and conditional audit: {table}", flush=True)
    joint(table, frame, "installment_counts", [
        null_mask("CNT_INSTALMENT"), null_mask("CNT_INSTALMENT_FUTURE")
    ])
    context(table, frame, "NAME_CONTRACT_STATUS", {
        "installment_null": null_mask("CNT_INSTALMENT"),
        "future_installment_null": null_mask("CNT_INSTALMENT_FUTURE"),
    })
    profile_tails(table, frame, ("SK_DPD",))

    table = "installments_payments.csv"
    frame = scan(args.data_dir, table)
    print(f"Joint audit: {table}", flush=True)
    joint(table, frame, "actual_payment_missing", [
        null_mask("DAYS_ENTRY_PAYMENT"), null_mask("AMT_PAYMENT")
    ])
    joint(table, frame, "schedule_missing", [
        null_mask("DAYS_INSTALMENT"), null_mask("AMT_INSTALMENT")
    ])
    profile_tails(table, frame, ("AMT_INSTALMENT", "AMT_PAYMENT"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(joints).write_csv(args.output_dir / "p1_3b_joint_masks.csv")
    pl.DataFrame(contexts).write_csv(args.output_dir / "p1_3b_conditional_counts.csv")
    if args.tails:
        pl.DataFrame(tails, infer_schema_length=None).write_csv(
            args.output_dir / "p1_3b_numeric_tails.csv"
        )
    print(f"Aggregate reports saved to {args.output_dir}")
    print("No raw rows exported; no target analysis or automatic cleaning.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
