"""P1.2.2: aggregate-only foreign-key integrity audit (no raw rows exported)."""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl


def scan(root: Path, name: str) -> pl.LazyFrame:
    return pl.scan_csv(
        root / name,
        infer_schema_length=10_000,
        null_values=["", "NA", "NaN"],
    )


def checked_parent(
    frame: pl.LazyFrame, key: str, owner: str | None = None
) -> pl.DataFrame:
    """Reject ambiguous parent keys before a child-to-parent join."""
    cols = [key] + ([owner] if owner is not None else [])
    parent = frame.select(cols).collect(engine="streaming")
    if parent[key].null_count() or parent[key].n_unique() != parent.height:
        raise ValueError(f"Parent key {key} contains nulls or is not unique")
    if owner is not None:
        parent = parent.rename({owner: "_parent_owner"})
    return parent.with_columns(pl.lit(True).alias("_matched"))


def audit_relation(
    name: str,
    child: pl.LazyFrame,
    parent: pl.DataFrame,
    key: str,
    *,
    check_owner: bool = False,
) -> dict:
    """Count row-weighted FK outcomes and distinct-key coverage."""
    keys = [key, "SK_ID_CURR"] if check_owner else [key]
    groups = child.select(keys).group_by(keys).agg(
        pl.len().cast(pl.Int64).alias("_n")
    )
    joined = groups.join(parent.lazy(), on=key, how="left")
    matched = pl.col("_matched").fill_null(False)
    null_key = pl.col(key).is_null()
    orphan = ~null_key & ~matched
    n = pl.col("_n")
    exprs = [
        n.sum().alias("child_rows"),
        n.filter(null_key).sum().alias("null_fk_rows"),
        n.filter(orphan).sum().alias("orphan_rows"),
        n.filter(matched).sum().alias("matched_rows"),
        pl.col(key).filter(~null_key).n_unique().alias("distinct_child_keys"),
        pl.col(key).filter(orphan).n_unique().alias("distinct_orphan_keys"),
        pl.col(key).filter(matched).n_unique().alias("distinct_matched_keys"),
    ]
    if check_owner:
        owner_missing = (
            pl.col("SK_ID_CURR").is_null() | pl.col("_parent_owner").is_null()
        )
        owner_mismatch = (
            pl.col("SK_ID_CURR") != pl.col("_parent_owner")
        ).fill_null(False)
        exprs += [
            n.filter(matched & owner_missing).sum().alias("owner_missing_rows"),
            n.filter(matched & ~owner_missing & owner_mismatch)
            .sum()
            .alias("owner_mismatch_rows"),
            n.filter(matched & ~owner_missing & ~owner_mismatch)
            .sum()
            .alias("owner_consistent_rows"),
        ]
    result = joined.select(exprs).collect(engine="streaming").to_dicts()[0]
    rows = result["child_rows"]
    if rows != sum(result[k] for k in ("null_fk_rows", "orphan_rows", "matched_rows")):
        raise ValueError(f"Row reconciliation failed: {name}")
    if result["distinct_child_keys"] != (
        result["distinct_orphan_keys"] + result["distinct_matched_keys"]
    ):
        raise ValueError(f"Distinct-key reconciliation failed: {name}")
    if check_owner:
        total = sum(
            result[k]
            for k in ("owner_missing_rows", "owner_mismatch_rows", "owner_consistent_rows")
        )
        if total != result["matched_rows"]:
            raise ValueError(f"Owner reconciliation failed: {name}")
    if not check_owner:
        result.update(
            owner_missing_rows=None,
            owner_mismatch_rows=None,
            owner_consistent_rows=None,
        )
    return {
        "relation": name,
        "parent_keys": parent.height,
        **result,
        "parent_unreferenced_keys": parent.height - result["distinct_matched_keys"],
        "matched_row_pct": 100 * result["matched_rows"] / rows if rows else None,
        "matched_child_key_pct": (
            100 * result["distinct_matched_keys"] / result["distinct_child_keys"]
            if result["distinct_child_keys"]
            else None
        ),
        "parent_key_coverage_pct": (
            100 * result["distinct_matched_keys"] / parent.height if parent.height else None
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/original"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/audits/p1_2_foreign_key_audit.csv"),
    )
    args = parser.parse_args()
    root = args.data_dir

    application = checked_parent(
        pl.concat(
            [
                scan(root, f"application_{split}.csv").select("SK_ID_CURR")
                for split in ("train", "test")
            ]
        ),
        "SK_ID_CURR",
    )
    bureau = checked_parent(scan(root, "bureau.csv"), "SK_ID_BUREAU")
    previous = checked_parent(
        scan(root, "previous_application.csv"), "SK_ID_PREV", "SK_ID_CURR"
    )

    relations = [
        ("bureau.csv", "application", application, "SK_ID_CURR", False),
        ("bureau_balance.csv", "bureau", bureau, "SK_ID_BUREAU", False),
        ("previous_application.csv", "application", application, "SK_ID_CURR", False),
    ]
    for child in ("POS_CASH_balance.csv", "credit_card_balance.csv", "installments_payments.csv"):
        relations.extend(
            [
                (child, "previous_application", previous, "SK_ID_PREV", True),
                (child, "application", application, "SK_ID_CURR", False),
            ]
        )
    results = []
    for filename, parent_name, parent, key, owner in relations:
        name = f"{filename} -> {parent_name}.{key}"
        print(f"Auditing {name}", flush=True)
        result = audit_relation(
            name, scan(root, filename), parent, key, check_owner=owner
        )
        results.append(result)
        print(result, flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(results, infer_schema_length=None).write_csv(args.output)
    print(f"Aggregate report saved: {args.output}")
    print("Audit execution complete; findings require review, not automatic approval.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
