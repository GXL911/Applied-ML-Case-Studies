import polars as pl

from hcdr.temporal_audit import chronology, dictionary_rows, time_profile


def test_time_partition_excludes_sentinel():
    frame = pl.DataFrame({"DAYS_X": [-5.0, 0.0, 3.0, 365243.0, None, float("inf")]}).lazy()
    result = time_profile(frame, "DAYS_X")
    assert result["rows"] == 6
    for field in (
        "negative_rows", "zero_rows", "positive_rows", "sentinel_rows",
        "null_rows", "nonfinite_rows",
    ):
        assert result[field] == 1
    assert result["ordinary_max"] == 3.0


def test_months_zero_not_future():
    frame = pl.DataFrame({"MONTHS_BALANCE": [-1, 0, 1]}).lazy()
    result = time_profile(frame, "MONTHS_BALANCE")
    assert result["zero_rows"] == 1
    assert result["positive_rows"] == 1
    assert result["sentinel_rows"] == 0


def test_chronology_excludes_null_and_sentinel():
    frame = pl.DataFrame({
        "DAYS_A": [-5, -3, -1, None, 365243],
        "DAYS_B": [-4, -3, -2, -2, -2],
    }).lazy()
    result = chronology(frame, "DAYS_A", "DAYS_B")
    assert result["comparable_rows"] == 3
    assert result["left_before_right"] == 1
    assert result["same_day"] == 1
    assert result["left_after_right"] == 1
    assert result["not_comparable"] == 2


def test_dictionary_keeps_table_context(tmp_path):
    path = tmp_path / "dictionary.csv"
    path.write_text(
        "Table,Row,Description,Special\nbureau,DAYS_X,Relative day,\n"
        "other,DAYS_X,Another definition,\n",
        encoding="utf-8",
    )
    encoding, rows = dictionary_rows(path, {"DAYS_X"})
    assert encoding == "utf-8-sig"
    assert len(rows) == 2
    assert rows[1]["dictionary_table"] == "other"
