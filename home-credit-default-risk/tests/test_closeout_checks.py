import polars as pl

from hcdr.run_closeout_checks import COVERAGE, ID, LOAN, MONTH, PEAKS, REMAINING, snapshot_summary


def test_same_month_peak_keeps_snapshot_time_and_excludes_ambiguous_card_rows(tmp_path):
    pl.DataFrame({
        ID: [1] * 7 + [2] * 4 + [3],
        LOAN: [10, 10, 11, 11, 12, 12, 13, 20, 20, 21, 21, 30],
        MONTH: [-2, -1, -2, -1, -1, -1, 0, -2, -1, -2, -1, -1],
        "AMT_BALANCE": [800, 0, 800, 0, 9000, 9000, 9000, 800, 0, 0, 800, -50],
    }).write_csv(tmp_path / "credit_card_balance.csv")

    summary = snapshot_summary(tmp_path, pl.DataFrame({ID: [2, 1, 3, 4]}), pos=False)

    assert summary[ID].to_list() == [2, 1, 3, 4]
    assert summary[PEAKS[0]].to_list() == [800, 800, None, None]
    assert summary[PEAKS[1]].to_list() == [800, 1600, None, None]
    assert summary[COVERAGE[0]].to_list() == [2, 2, 0, 0]
    assert summary[COVERAGE[2]].to_list() == [4, 4, 0, 0]


def test_pos_keeps_each_earlier_month_as_a_snapshot_without_reusing_duplicate_rows(tmp_path):
    pl.DataFrame({
        ID: [1] * 8,
        LOAN: [10, 10, 11, 11, 12, 12, 13, 14],
        MONTH: [-3, -1, -3, -2, -1, -1, -4, -1],
        "NAME_CONTRACT_STATUS": [
            "Active", "Completed", "Active", "Active", "Active", "Completed", "Active", "Active"
        ],
        REMAINING: [8, 0, 7, 3, 90, 0, 100, 80],
        "SK_DPD": [0, 0, 2, 0, 1, 1, 0, -1],
    }).write_csv(tmp_path / "POS_CASH_balance.csv")

    summary = snapshot_summary(tmp_path, pl.DataFrame({ID: [1]}), pos=True)

    assert summary.select(*COVERAGE, *PEAKS).row(0) == (2, 2, 3, 1, 8, 15)
