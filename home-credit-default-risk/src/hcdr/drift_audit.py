"""P1.5A: marginal train/test drift without outcome labels or identifiers."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np


def empirical_ks(a: np.ndarray, b: np.ndarray) -> float | None:
    """Exact two-sample empirical CDF distance on finite observations."""
    a = np.sort(a[np.isfinite(a)])
    b = np.sort(b[np.isfinite(b)])
    if not a.size or not b.size:
        return None
    support = np.union1d(a, b)
    fa = np.searchsorted(a, support, side="right") / a.size
    fb = np.searchsorted(b, support, side="right") / b.size
    return float(np.max(np.abs(fa - fb)))


def categorical_tv(a: list, b: list) -> dict:
    """Conditional-on-observed TV and exclusive-support mass; never export levels."""
    ac = Counter(x for x in a if x is not None)
    bc = Counter(x for x in b if x is not None)
    na, nb = sum(ac.values()), sum(bc.values())
    a_only = ac.keys() - bc.keys()
    b_only = bc.keys() - ac.keys()
    return {
        "train_observed_rows": na,
        "test_observed_rows": nb,
        "train_distinct": len(ac),
        "test_distinct": len(bc),
        "categorical_tv": (
            0.5 * sum(
                abs(ac[k] / na - bc[k] / nb) for k in ac.keys() | bc.keys()
            )
            if na and nb else None
        ),
        "train_only_levels": len(a_only),
        "test_only_levels": len(b_only),
        "train_only_mass_pct": 100 * sum(ac[k] for k in a_only) / na if na else None,
        "test_only_mass_pct": 100 * sum(bc[k] for k in b_only) / nb if nb else None,
    }


def numeric_profile(a: np.ndarray, b: np.ndarray) -> dict:
    aa, bb = a[np.isfinite(a)], b[np.isfinite(b)]
    return {
        "train_observed_rows": int(aa.size),
        "test_observed_rows": int(bb.size),
        "train_distinct": int(np.unique(aa).size),
        "test_distinct": int(np.unique(bb).size),
        "numeric_ks": empirical_ks(aa, bb),
        "train_min": float(aa.min()) if aa.size else None,
        "train_max": float(aa.max()) if aa.size else None,
        "test_min": float(bb.min()) if bb.size else None,
        "test_max": float(bb.max()) if bb.size else None,
    }


def main() -> int:
    import polars as pl

    from hcdr.relational_audit import scan

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/original"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/audits"))
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    train = scan(args.data_dir, "application_train.csv")
    test = scan(args.data_dir, "application_test.csv")
    ts, ss = train.collect_schema(), test.collect_schema()
    exclude = {"TARGET", "SK_ID_CURR"}
    columns = [name for name in ts.names() if name not in exclude]
    if set(columns) != set(ss.names()) - exclude:
        raise ValueError("Train/test feature names differ")
    records = []
    optional = (
        "numeric_ks", "categorical_tv", "train_min", "train_max", "test_min",
        "test_max", "train_only_levels", "test_only_levels", "train_only_mass_pct",
        "test_only_mass_pct",
    )
    for start in range(0, len(columns), args.batch_size):
        names = columns[start:start + args.batch_size]
        a = train.select(names).collect(engine="streaming")
        b = test.select(names).collect(engine="streaming")
        for name in names:
            if ts[name] != ss[name]:
                raise ValueError(f"Train/test dtype differs: {name}")
            numeric = ts[name].is_numeric()
            if numeric:
                result = numeric_profile(
                    a[name].cast(pl.Float64).to_numpy(),
                    b[name].cast(pl.Float64).to_numpy(),
                )
            else:
                result = categorical_tv(a[name].to_list(), b[name].to_list())
            na, nb = a.height, b.height
            ma = 100 * (na - result["train_observed_rows"]) / na
            mb = 100 * (nb - result["test_observed_rows"]) / nb
            row = {
                "column": name, "dtype": str(ts[name]),
                "kind": "numeric" if numeric else "categorical",
                "train_rows": na, "test_rows": nb,
                "train_excluded_pct": ma, "test_excluded_pct": mb,
                "excluded_delta_pp": mb - ma,
                **{key: None for key in optional},
                **result,
            }
            records.append(row)
        print(f"Compared {min(start + len(names), len(columns))}/{len(columns)} features")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "p1_5a_application_drift.csv"
    pl.DataFrame(records, infer_schema_length=None).write_csv(path)
    print(f"Aggregate report: {path}")
    print("No outcome labels, identifiers, category values or predictions exported.")
    print("Numeric raw finite values retain sentinels; excluded rates include null/nonfinite.")
    print("Observed-value distances are descriptive, not hypothesis tests.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
