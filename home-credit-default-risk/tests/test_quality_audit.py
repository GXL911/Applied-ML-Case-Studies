import polars as pl

from hcdr.quality_audit import profile_batch


def test_numeric_missing_and_nonfinite_are_separate():
    frame = pl.DataFrame(
        {"DAYS_X": [None, float("nan"), float("inf"), -1.0, 0.0, 365243.0]}
    ).lazy()
    row = profile_batch(frame, ["DAYS_X"], quantiles=True)[0]
    assert row["rows"] == 6
    assert row["null_rows"] == 1
    assert row["nan_rows"] == 1
    assert row["infinite_rows"] == 1
    assert row["missing_rows"] == 2
    assert row["distinct_nonmissing"] == 4
    assert row["zero_rows"] == 1
    assert row["negative_rows"] == 1
    assert row["positive_rows"] == 1
    assert row["sentinel_365243_rows"] == 1
    assert row["min_finite"] == -1.0
    assert row["median_finite"] == 0.0


def test_string_markers_are_not_automatic_missing():
    frame = pl.DataFrame({"status": [None, "", "XNA", " xap ", "Unknown", "OK"]}).lazy()
    row = profile_batch(frame, ["status"])[0]
    assert row["missing_rows"] == 1
    assert row["blank_string_rows"] == 1
    assert row["xna_rows"] == 1
    assert row["xap_rows"] == 1
    assert row["unknown_rows"] == 1


def test_identifiers_skip_numeric_value_diagnostics():
    row = profile_batch(pl.DataFrame({"SK_ID_CURR": [1, 2]}).lazy(), ["SK_ID_CURR"])[0]
    assert row["distinct_nonmissing"] == 2
    assert row["min_finite"] is None
    assert row["zero_rows"] is None
