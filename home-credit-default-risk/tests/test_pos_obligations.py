import polars as pl

from hcdr.run_pos_obligations import FIELDS, ID, pos_features


def test_latest_pos_features_follow_schedule_and_status_on_same_loan(tmp_path):
    rows = [
        (1, 10, -2, "Active", 6, 3),
        (1, 10, -1, "Completed", 0, 0),
        (2, 20, -3, "Active", 9, 0),
        (2, 20, -2, "Active", 8, 0),
        (2, 20, 0, "Completed", 0, 0),
        (2, 21, -1, "Active", 5, 2),
        (2, 22, -1, "Active", 4, 0),
        (2, 22, -1, "Active", 4, 9),
        (3, 30, -2, "Active", 10, 0),
        (3, 30, -1, "Active", None, 0),
        (4, 40, -4, "Active", 5, 0),
        (5, 50, -1, "Active", 3, None),
        (6, 60, -3, "Active", 1, 0),
    ]
    columns = [
        ID,
        "SK_ID_PREV",
        "MONTHS_BALANCE",
        "NAME_CONTRACT_STATUS",
        "CNT_INSTALMENT_FUTURE",
        "SK_DPD",
    ]
    pl.DataFrame(rows, schema=columns, orient="row").write_csv(tmp_path / "POS_CASH_balance.csv")
    spine = pl.DataFrame({ID: [3, 2, 4, 1, 6, 5]})
    features = pos_features(tmp_path, spine)
    assert features[ID].equals(spine[ID])
    absent = (0.0, None, None, None, None)
    assert features.select(FIELDS).rows() == [
        absent,
        (2.0, 1.0, 13.0, 8.0, 1.0),
        absent,
        absent,
        (1.0, 3.0, 1.0, 1.0, 0.0),
        absent,
    ]
