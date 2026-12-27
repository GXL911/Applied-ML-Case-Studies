import math

import polars as pl
import pytest

from hcdr.run_previous_approval import (
    AGE,
    DIRECTION,
    KEY,
    MAGNITUDE,
    PRODUCT,
    USABLE,
    latest_approval,
)


def test_latest_approval_keeps_row_identity_cutoff_and_missingness(tmp_path):
    rows = [
        (1, -4, "Approved", "Consumer loans", 100, 90),
        (1, -10, "Approved", "Cash loans", 90, 120),
        (1, -2, "Refused", "Cash loans", 100, 80),
        (1, 0, "Approved", "Cash loans", 100, 80),
        (2, -3, "Approved", "Consumer loans", 0, 100),
        (2, -9, "Approved", "Cash loans", 100, 140),
        (3, -6, "Approved", "Consumer loans", 100, 80),
        (3, -6, "Approved", "Cash loans", 100, 100),
        (4, -6, "Refused", "Cash loans", 100, 100),
        (5, -2, "Approved", "Revolving loans", 100, 100),
        (6, -5, "Approved", "Cash loans", 100, 125),
    ]
    columns = [
        KEY,
        "DAYS_DECISION",
        "NAME_CONTRACT_STATUS",
        "NAME_CONTRACT_TYPE",
        "AMT_APPLICATION",
        "AMT_CREDIT",
    ]
    pl.DataFrame(rows, schema=columns, orient="row").write_csv(
        tmp_path / "previous_application.csv"
    )
    spine = pl.DataFrame({KEY: [3, 2, 1, 4, 6, 5]})
    result = latest_approval(tmp_path, spine)
    assert result[KEY].equals(spine[KEY])
    assert result[AGE].to_list() == [None, 3.0, 4.0, None, 5.0, 2.0]
    assert result[PRODUCT].to_list() == [
        None,
        "Consumer loans",
        "Consumer loans",
        None,
        "Cash loans",
        "Revolving loans",
    ]
    assert result[USABLE].to_list() == [None, 0.0, 1.0, None, 1.0, 1.0]
    assert result[DIRECTION].to_list() == [None, None, -1.0, None, 1.0, 0.0]
    assert result[MAGNITUDE].to_list() == [
        None,
        None,
        pytest.approx(abs(math.log(0.9))),
        None,
        pytest.approx(math.log(1.25)),
        0.0,
    ]
