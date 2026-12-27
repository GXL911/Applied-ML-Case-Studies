"""Audit previous-ID ownership and train/test source coverage without labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from hcdr.relational_audit import checked_parent, scan

SOURCES = {
    "previous": "previous_application.csv",
    "pos": "POS_CASH_balance.csv",
    "card": "credit_card_balance.csv",
    "installments": "installments_payments.csv",
}


def owner_pairs(frame: pl.LazyFrame) -> pl.DataFrame:
    """Keep distinct observed ID-owner pairs, including null components."""
    return frame.select("SK_ID_PREV", "SK_ID_CURR").unique().collect(engine="streaming")


def owner_conflicts(pairs: pl.DataFrame) -> dict:
    """Count distinct previous IDs with more than one non-null owner."""
    valid = pairs.drop_nulls(["SK_ID_PREV", "SK_ID_CURR"])
    counts = valid.group_by("SK_ID_PREV").agg(
        pl.col("SK_ID_CURR").n_unique().alias("owners")
    )
    return {
        "distinct_prev_ids": counts.height,
        "conflicting_prev_ids": counts.filter(pl.col("owners") > 1).height,
        "max_owners": counts["owners"].max(),
        "incomplete_pairs": pairs.height - valid.height,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/audits"))
    args = parser.parse_args()
    root = args.data_dir
    app = pl.concat(
        [
            scan(root, f"application_{split}.csv")
            .select("SK_ID_CURR")
            .with_columns(pl.lit(split).alias("split"))
            for split in ("train", "test")
        ]
    ).collect(engine="streaming")
    if app["SK_ID_CURR"].null_count() or app["SK_ID_CURR"].n_unique() != app.height:
        raise ValueError("Application population key is invalid")
    parent = checked_parent(scan(root, SOURCES["previous"]), "SK_ID_PREV", "SK_ID_CURR")
    pairs = {}
    ownership = []
    coverage = []
    for name, filename in SOURCES.items():
        print(f"Auditing ownership: {name}", flush=True)
        pair = owner_pairs(scan(root, filename))
        pairs[name] = pair
        ownership.append({"scope": name, **owner_conflicts(pair)})
    combined = pl.concat(list(pairs.values())).unique()
    ownership.append({"scope": "all_sources", **owner_conflicts(combined)})
    orphan_pairs = combined.join(parent.select("SK_ID_PREV"), on="SK_ID_PREV", how="anti")
    ownership.append({"scope": "all_sources_orphan_prev", **owner_conflicts(orphan_pairs)})
    print(pl.DataFrame(ownership).to_dicts(), flush=True)

    for name, filename in {"bureau": "bureau.csv", **SOURCES}.items():
        owners = (
            scan(root, filename).select("SK_ID_CURR").unique().collect(engine="streaming")
        )
        flags = owners.with_columns(pl.lit(True).alias("has_source"))
        joined = app.join(flags, on="SK_ID_CURR", how="left")
        stats = joined.group_by("split").agg(
            pl.len().alias("population"),
            pl.col("has_source").fill_null(False).sum().alias("covered"),
        ).sort("split")
        for record in stats.to_dicts():
            coverage.append(
                {
                    "source": name,
                    **record,
                    "coverage_pct": 100 * record["covered"] / record["population"],
                }
            )

    # Applicant coverage for the orphan portion of each direct-owner child.
    for name in ("pos", "card", "installments"):
        orphan = pairs[name].join(parent.select("SK_ID_PREV"), on="SK_ID_PREV", how="anti")
        flags = orphan.select("SK_ID_CURR").unique().with_columns(
            pl.lit(True).alias("has_orphan")
        )
        stats = app.join(flags, on="SK_ID_CURR", how="left").group_by("split").agg(
            pl.len().alias("population"),
            pl.col("has_orphan").fill_null(False).sum().alias("covered"),
        ).sort("split")
        for record in stats.to_dicts():
            coverage.append(
                {
                    "source": f"{name}_orphan_prev",
                    **record,
                    "coverage_pct": 100 * record["covered"] / record["population"],
                }
            )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(ownership).write_csv(args.output_dir / "p1_2_ownership_audit.csv")
    pl.DataFrame(coverage).write_csv(args.output_dir / "p1_2_source_coverage.csv")
    print(pl.DataFrame(coverage).to_dicts(), flush=True)
    print(f"Aggregate reports saved to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
