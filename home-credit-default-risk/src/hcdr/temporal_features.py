"""P3C: bounded loan-level and recent-history extensions, no outcome inputs."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from hcdr.relational_audit import scan
from hcdr.relational_features import (
    KEY,
    balance_block,
    bureau_block,
    bureau_eligible,
    finish,
    finite,
    historical,
    selected,
    stats,
)


def behavior_inputs(root: Path, spine: pl.DataFrame):
    """Yield four eligible record streams, with one risk signal each."""
    parent = bureau_eligible(selected(scan(root, "bureau.csv"), spine)).select(
        "SK_ID_BUREAU", KEY
    ).collect(engine="streaming")
    if parent["SK_ID_BUREAU"].null_count() or (
        parent["SK_ID_BUREAU"].n_unique() != parent.height
    ):
        raise ValueError("Ambiguous bureau owner")
    bb = scan(root, "bureau_balance.csv").filter(historical("MONTHS_BALANCE")).join(
        parent.lazy(), on="SK_ID_BUREAU", how="inner",
    )
    status = pl.col("STATUS").cast(pl.String)
    signal = pl.when(status.is_in(["0", "1", "2", "3", "4", "5"])).then(
        status.cast(pl.Float64, strict=False)
    ).otherwise(None)
    yield "BB", "SK_ID_BUREAU", "MONTHS_BALANCE", bb.with_columns(signal.alias("SIGNAL"))
    for prefix, file in (("POS", "POS_CASH_balance.csv"), ("CARD", "credit_card_balance.csv")):
        frame = selected(scan(root, file), spine).filter(historical("MONTHS_BALANCE"))
        yield prefix, "SK_ID_PREV", "MONTHS_BALANCE", frame.with_columns(
            finite("SK_DPD").alias("SIGNAL")
        )
    inst = selected(scan(root, "installments_payments.csv"), spine).filter(
        historical("DAYS_ENTRY_PAYMENT") & historical("DAYS_INSTALMENT")
    ).with_columns(
        (finite("DAYS_ENTRY_PAYMENT") - finite("DAYS_INSTALMENT")).alias("SIGNAL")
    )
    yield "INST", "SK_ID_PREV", "DAYS_ENTRY_PAYMENT", inst


def hierarchy(frame: pl.LazyFrame, spine: pl.DataFrame, prefix: str, entity: str):
    signal = finite("SIGNAL")
    loans = frame.group_by(KEY, entity).agg(
        signal.mean().alias("LOAN_MEAN"),
        (signal > 0).cast(pl.Float64).mean().alias("LOAN_POS_RATE"),
    )
    return finish(loans, spine, prefix, entity, [
        *stats(prefix, ("LOAN_MEAN", "LOAN_POS_RATE")),
    ])


def recent(frame: pl.LazyFrame, spine: pl.DataFrame, prefix: str, entity: str,
           date: str, width: int):
    eligible = frame.filter(historical(date) & (finite(date) >= -width))
    return summarize_signal(eligible, spine, prefix, entity)


def summarize_signal(frame: pl.LazyFrame, spine: pl.DataFrame, prefix: str, entity: str):
    signal = finite("SIGNAL")
    return finish(frame, spine, prefix, entity, [
        *stats(prefix, ("SIGNAL",)),
        (signal > 0).cast(pl.Float64).mean().alias(f"{prefix}_POS_RATE"),
    ])


def extensions(root: Path, spine: pl.DataFrame) -> tuple[dict, list[dict]]:
    tables, profiles = {}, []
    for name, entity, date, frame in behavior_inputs(root, spine):
        print(f"P3C building hierarchical and recent features: {name}", flush=True)
        prefix = f"H_{name}"
        tables[prefix], profile = hierarchy(frame, spine, prefix, entity)
        profiles.append(profile)
        for width in ((90, 365) if name == "INST" else (3, 12)):
            prefix = f"W_{name}_{width}"
            tables[prefix], profile = recent(frame, spine, prefix, entity, date, width)
            profiles.append(profile)
    return tables, profiles


def relaxed_bureau(root: Path, spine: pl.DataFrame):
    """Only BUR/BB time rules relaxed; owner mapping still mandatory."""
    return {
        "BUR": bureau_block(root, spine, conservative=False)[0],
        "BB": balance_block(root, spine, conservative=False)[0],
    }
