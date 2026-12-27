from pathlib import Path

from hcdr.data_audit import EXPECTED_FILES, create_manifest, inspect_csv, sha256_file


def test_sha256_file_is_deterministic(tmp_path: Path) -> None:
    source = tmp_path / "sample.txt"
    source.write_text("home-credit", encoding="utf-8")

    first = sha256_file(source)
    second = sha256_file(source)

    assert first == second
    assert len(first) == 64


def test_inspect_csv_returns_metadata_without_changing_source(tmp_path: Path) -> None:
    source = tmp_path / "tiny.csv"
    original = "SK_ID_CURR,TARGET,value\n1,0,2.5\n2,1,3.5\n"
    source.write_text(original, encoding="utf-8")

    result = inspect_csv(source)

    assert result["rows"] == 2
    assert result["columns"] == 3
    assert set(result["schema"]) == {"SK_ID_CURR", "TARGET", "value"}
    assert source.read_text(encoding="utf-8") == original


def test_create_manifest_marks_missing_expected_files(tmp_path: Path) -> None:
    (tmp_path / "application_train.csv").write_text(
        "SK_ID_CURR,TARGET\n1,0\n", encoding="utf-8"
    )

    manifest, missing = create_manifest(tmp_path)

    assert len(manifest["files"]) == len(EXPECTED_FILES)
    assert manifest["files"][0]["audit_status"] == "METADATA_AUDITED"
    assert "application_test.csv" in missing
    assert manifest["data_version"] is None
