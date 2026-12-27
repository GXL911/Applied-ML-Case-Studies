import polars as pl

from hcdr.temporal_followup import before, exception_counts


def test_exception_counts_distinguish_rows_entities_and_owners():
    frame = pl.DataFrame({
        "id": [1, 1, 2, 3],
        "SK_ID_CURR": [10, 10, None, 20],
        "flag": [True, True, True, False],
    }).lazy()
    assert exception_counts(frame, pl.col("flag"), "id") == {
        "affected_rows": 3,
        "affected_keys": 2,
        "affected_applications": 1,
        "unmapped_rows": 1,
    }


def test_empty_exception_counts():
    frame = pl.DataFrame({"id": [1], "SK_ID_CURR": [10]}).lazy()
    assert exception_counts(frame, pl.lit(False), "id") == {
        "affected_rows": 0,
        "affected_keys": 0,
        "affected_applications": 0,
        "unmapped_rows": 0,
    }


def test_before_excludes_sentinel_and_null():
    frame = pl.DataFrame({
        "DAYS_A": [-2, -2, None, -3],
        "DAYS_B": [-1, 365243, -1, -4],
        "id": [1, 2, 3, 4],
        "SK_ID_CURR": [10, 20, 30, 40],
    }).lazy()
    assert exception_counts(frame, before("DAYS_A", "DAYS_B"), "id")[
        "affected_rows"
    ] == 1
