"""Metadata-only audit of the downloaded Home Credit CSV files.

The script records file fingerprints, row/column counts, and inferred schema.
It does not write or modify source data and does not load full tables into
a user-managed in-memory DataFrame.
"""

from __future__ import annotations

import argparse
import hashlib
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
import yaml

EXPECTED_FILES = (
    "application_train.csv",
    "application_test.csv",
    "bureau.csv",
    "bureau_balance.csv",
    "previous_application.csv",
    "POS_CASH_balance.csv",
    "credit_card_balance.csv",
    "installments_payments.csv",
    "HomeCredit_columns_description.csv",
    "sample_submission.csv",
)

SOURCE_URL = "https://www.kaggle.com/competitions/home-credit-default-risk/data"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 digest of a file using bounded memory."""
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_csv(path: Path) -> dict[str, Any]:
    """Inspect a CSV lazily and return metadata only."""
    lazy_frame = pl.scan_csv(
        path,
        infer_schema_length=10_000,
        null_values=["", "NA", "NaN"],
        try_parse_dates=False,
    )
    schema = lazy_frame.collect_schema()
    row_count = (
        lazy_frame.select(pl.len().alias("row_count"))
        .collect(engine="streaming")
        .item()
    )
    return {
        "rows": int(row_count),
        "columns": len(schema),
        "schema": {name: str(dtype) for name, dtype in schema.items()},
    }


def build_file_record(path: Path, relative_path: str) -> dict[str, Any]:
    """Create a metadata record for one existing CSV file."""
    details = inspect_csv(path)
    return {
        "name": path.name,
        "relative_path": relative_path,
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "rows": details["rows"],
        "columns": details["columns"],
        "schema": details["schema"],
        "audit_status": "METADATA_AUDITED",
    }


def create_manifest(data_dir: Path) -> tuple[dict[str, Any], list[str]]:
    """Create a manifest for expected files; return manifest and missing names."""
    records: list[dict[str, Any]] = []
    missing: list[str] = []
    version_digest = hashlib.sha256()

    for filename in EXPECTED_FILES:
        path = data_dir / filename
        relative_path = path.as_posix()
        if not path.is_file():
            missing.append(filename)
            records.append(
                {
                    "name": filename,
                    "relative_path": relative_path,
                    "size_bytes": None,
                    "sha256": None,
                    "rows": None,
                    "columns": None,
                    "schema": None,
                    "audit_status": "MISSING",
                }
            )
            continue

        record = build_file_record(path, relative_path)
        records.append(record)
        version_digest.update(filename.encode("utf-8"))
        version_digest.update(record["sha256"].encode("ascii"))

    data_version = version_digest.hexdigest() if not missing else None
    manifest = {
        "project_id": "HCDR-01",
        "data_source": {
            "platform": "Kaggle",
            "competition": "home-credit-default-risk",
            "url": SOURCE_URL,
            "retrieved_at_utc": datetime.now(UTC).isoformat(),
            "retrieval_method": "local files supplied by project owner; verify manually",
            "terms_reviewed": False,
            "notes": "Metadata generated locally. Confirm source and terms before use.",
        },
        "environment": {
            "operating_system": platform.platform(),
            "python_version": sys.version.split()[0],
            "polars_version": pl.__version__,
        },
        "files": records,
        "data_version": data_version,
        "audit_report_path": None,
        "metadata_only": True,
    }
    return manifest, missing


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create a metadata-only manifest for Home Credit CSV files."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw/original"),
        help="Directory containing the original Kaggle CSV files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/manifest.local.yaml"),
        help="Output manifest path (ignored by Git).",
    )
    args = parser.parse_args()

    if not args.data_dir.is_dir():
        print(f"ERROR: data directory does not exist: {args.data_dir}", file=sys.stderr)
        return 2

    manifest, missing = create_manifest(args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    audited = sum(record["audit_status"] == "METADATA_AUDITED" for record in manifest["files"])
    print(f"Manifest written: {args.output}")
    print(f"Files metadata-audited: {audited}/{len(EXPECTED_FILES)}")
    if missing:
        print("Missing files:")
        for filename in missing:
            print(f"  - {filename}")
        print("This is an inventory result, not a P1 data-audit pass.", file=sys.stderr)
        return 1

    print(f"Data version: {manifest['data_version']}")
    print("Metadata scan complete. Review the manifest and run the full P1 audit.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
