from pathlib import Path

import pytest

from hcdr import run_p4_final
from hcdr.data_audit import sha256_file
from hcdr.run_p4_final import REVIEWED_P4_1, select_p4_1_report


def test_select_reviewed_p4_1_report_even_when_newer_exists(tmp_path: Path, monkeypatch):
    reviewed = tmp_path / REVIEWED_P4_1
    reviewed.write_text("{}")
    monkeypatch.setattr(run_p4_final, "REVIEWED_P4_1_SHA256", sha256_file(reviewed))
    (tmp_path / "p4_1_paired_adjudication_20990101T000000Z.json").write_text("{}")
    assert select_p4_1_report(tmp_path) == reviewed
    reviewed.write_text('{"changed":true}')
    with pytest.raises(ValueError, match="reviewed"):
        select_p4_1_report(tmp_path)


def test_explicit_p4_1_report_is_respected(tmp_path: Path):
    explicit = tmp_path / "chosen.json"
    explicit.write_text("{}")
    assert select_p4_1_report(tmp_path, explicit) == explicit


def test_missing_p4_1_report_fails_closed(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        select_p4_1_report(tmp_path)
