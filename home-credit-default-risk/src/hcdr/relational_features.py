"""P3B direct, conservative relative-time history feature blocks."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from hcdr.relational_audit import scan

KEY = "SK_ID_CURR"
BLOCKS = ("BUR", "BB", "PREV", "POS", "CARD", "INST")


def finite(name: str) -> pl.Expr:
    x = pl.col(name).cast(pl.Float64)
    return pl.when(x.is_finite()).then(x).otherwise(None)


def historical(name: str) -> pl.Expr:
    x = finite(name)
    return (x < 0).fill_null(False)


def selected(frame: pl.LazyFrame, spine: pl.DataFrame) -> pl.LazyFrame:
    return frame.join(spine.select(KEY).lazy(), on=KEY, how="semi")


def stats(prefix: str, fields: tuple[str, ...]) -> list[pl.Expr]:
    result = []
    for name in fields:
        x = finite(name)
        result.extend([
            x.mean().alias(f"{prefix}_{name}_MEAN"),
            x.max().alias(f"{prefix}_{name}_MAX"),
            x.count().alias(f"{prefix}_{name}_N"),
        ])
    return result


def rate(prefix: str, name: str, condition: pl.Expr, valid: pl.Expr) -> pl.Expr:
    return pl.when(valid.fill_null(False)).then(
        condition.cast(pl.Float64)
    ).otherwise(None).mean().alias(f"{prefix}_{name}_RATE")


def finish(
    frame: pl.LazyFrame, spine: pl.DataFrame, prefix: str, entity: str,
    expressions: list[pl.Expr],
) -> tuple[pl.DataFrame, dict]:
    counts = [f"{prefix}_ROWS", f"{prefix}_ENTITIES"]
    agg = frame.group_by(KEY).agg(
        pl.len().alias(counts[0]),
        pl.col(entity).drop_nulls().n_unique().alias(counts[1]),
        *expressions,
    ).collect(engine="streaming")
    if agg[KEY].null_count() or agg[KEY].n_unique() != agg.height:
        raise ValueError(f"Nonunique aggregation: {prefix}")
    covered = agg.height
    eligible_rows = int(agg[counts[0]].sum())
    result = spine.select(KEY).join(agg, on=KEY, how="left", maintain_order="left")
    if not result[KEY].equals(spine[KEY]):
        raise ValueError(f"Spine alignment changed: {prefix}")
    # Only explicit counts become zero in the absence of eligible records.
    count_fields = [c for c in agg.columns if c in counts or c.endswith("_N")]
    result = result.with_columns(pl.col(count_fields).fill_null(0))
    result = result.with_columns(
        (pl.col(counts[0]) > 0).cast(pl.UInt8).alias(f"{prefix}_AVAILABLE")
    )
    return result, {
        "block": prefix, "eligible_rows": eligible_rows,
        "covered_applications": covered, "population": spine.height,
        "features": [c for c in result.columns if c != KEY],
    }


def bureau_eligible(frame: pl.LazyFrame) -> pl.LazyFrame:
    return frame.filter(historical("DAYS_CREDIT") & historical("DAYS_CREDIT_UPDATE"))


def bureau_block(
    root: Path, spine: pl.DataFrame, *, conservative: bool = True,
) -> tuple[pl.DataFrame, dict]:
    frame = selected(scan(root, "bureau.csv"), spine)
    if conservative:
        frame = bureau_eligible(frame)
    status = pl.col("CREDIT_ACTIVE")
    return finish(frame, spine, "BUR", "SK_ID_BUREAU", [
        *stats("BUR", ("DAYS_CREDIT", "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT",
                       "AMT_CREDIT_SUM_OVERDUE", "CREDIT_DAY_OVERDUE")),
        rate("BUR", "ACTIVE", status == "Active", status.is_not_null()),
        rate("BUR", "CLOSED", status == "Closed", status.is_not_null()),
        rate("BUR", "OVERDUE", finite("CREDIT_DAY_OVERDUE") > 0,
             finite("CREDIT_DAY_OVERDUE").is_not_null()),
    ])


def balance_block(
    root: Path, spine: pl.DataFrame, *, conservative: bool = True,
) -> tuple[pl.DataFrame, dict]:
    parent_frame = selected(scan(root, "bureau.csv"), spine)
    if conservative:
        parent_frame = bureau_eligible(parent_frame)
    parent = parent_frame.select("SK_ID_BUREAU", KEY).collect(engine="streaming")
    if parent["SK_ID_BUREAU"].null_count() or (
        parent["SK_ID_BUREAU"].n_unique() != parent.height
    ):
        raise ValueError("Bureau balance parent is not unique")
    frame = scan(root, "bureau_balance.csv")
    if conservative:
        frame = frame.filter(historical("MONTHS_BALANCE"))
    frame = frame.select("SK_ID_BUREAU", "MONTHS_BALANCE", "STATUS").join(
        parent.lazy(), on="SK_ID_BUREAU", how="inner",
    )
    status = pl.col("STATUS").cast(pl.String)
    observed = status.is_in(["0", "1", "2", "3", "4", "5"])
    return finish(frame, spine, "BB", "SK_ID_BUREAU", [
        *stats("BB", ("MONTHS_BALANCE",)),
        rate("BB", "DELINQUENT_NUMERIC_STATUS", status.is_in(["1", "2", "3", "4", "5"]),
             observed),
        rate("BB", "CLOSED", status == "C", status.is_not_null()),
        rate("BB", "UNKNOWN_X", status == "X", status.is_not_null()),
        observed.fill_null(False).sum().alias("BB_NUMERIC_STATUS_N"),
    ])


def previous_block(root: Path, spine: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    frame = selected(scan(root, "previous_application.csv"), spine).filter(
        historical("DAYS_DECISION")
    )
    status = pl.col("NAME_CONTRACT_STATUS")
    return finish(frame, spine, "PREV", "SK_ID_PREV", [
        *stats("PREV", ("DAYS_DECISION", "AMT_APPLICATION", "AMT_CREDIT",
                        "AMT_ANNUITY", "AMT_DOWN_PAYMENT")),
        *[rate("PREV", name.upper().replace(" ", "_"), status == name,
               status.is_not_null())
          for name in ("Approved", "Refused", "Canceled", "Unused offer")],
    ])


def monthly_block(
    root: Path, spine: pl.DataFrame, filename: str, prefix: str,
    fields: tuple[str, ...],
) -> tuple[pl.DataFrame, dict]:
    frame = selected(scan(root, filename), spine).filter(historical("MONTHS_BALANCE"))
    dpd = finite("SK_DPD")
    return finish(frame, spine, prefix, "SK_ID_PREV", [
        *stats(prefix, ("MONTHS_BALANCE", "SK_DPD", "SK_DPD_DEF", *fields)),
        rate(prefix, "DPD_POSITIVE", dpd > 0, dpd.is_not_null()),
    ])


def installment_block(root: Path, spine: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    # Raw payment records, NOT unique payments, obligations or complete settlements.
    frame = selected(scan(root, "installments_payments.csv"), spine).filter(
        historical("DAYS_ENTRY_PAYMENT") & historical("DAYS_INSTALMENT")
    ).with_columns(
        (finite("DAYS_ENTRY_PAYMENT") - finite("DAYS_INSTALMENT")).alias("PAYMENT_LAG")
    )
    lag = finite("PAYMENT_LAG")
    return finish(frame, spine, "INST", "SK_ID_PREV", [
        *stats("INST", ("DAYS_ENTRY_PAYMENT", "PAYMENT_LAG")),
        rate("INST", "LATE_RECORD", lag > 0, lag.is_not_null()),
        rate("INST", "EARLY_RECORD", lag < 0, lag.is_not_null()),
    ])


def build_blocks(root: Path, spine: pl.DataFrame) -> tuple[dict, list[dict]]:
    if spine[KEY].null_count() or spine[KEY].n_unique() != spine.height:
        raise ValueError("Invalid development spine")
    factories = {
        "BUR": lambda: bureau_block(root, spine),
        "BB": lambda: balance_block(root, spine),
        "PREV": lambda: previous_block(root, spine),
        "POS": lambda: monthly_block(
            root, spine, "POS_CASH_balance.csv", "POS",
            ("CNT_INSTALMENT", "CNT_INSTALMENT_FUTURE"),
        ),
        "CARD": lambda: monthly_block(
            root, spine, "credit_card_balance.csv", "CARD",
            ("AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL", "AMT_TOTAL_RECEIVABLE"),
        ),
        "INST": lambda: installment_block(root, spine),
    }
    tables, profiles = {}, []
    for name in BLOCKS:
        print(f"Building conservative history block: {name}", flush=True)
        table, profile = factories[name]()
        tables[name] = table
        profiles.append(profile)
    return tables, profiles
