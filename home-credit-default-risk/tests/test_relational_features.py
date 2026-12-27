import polars as pl

from hcdr.relational_features import (
    balance_block,
    bureau_eligible,
    finish,
    installment_block,
    rate,
    stats,
)


def test_bureau_filters_before_aggregation():
    data = pl.DataFrame({
        "DAYS_CREDIT": [-1, -1, 0, -2, None, -1],
        "DAYS_CREDIT_UPDATE": [-1, 1, -1, 0, -1, None],
    })
    assert bureau_eligible(data.lazy()).collect().height == 1


def test_no_history_counts_zero_but_measurements_missing():
    spine = pl.DataFrame({"SK_ID_CURR": [2, 1, 3]})
    history = pl.DataFrame({
        "SK_ID_CURR": [1, 1, 2], "loan": [5, 5, 6], "x": [2.0, 4.0, None],
    })
    result, profile = finish(history.lazy(), spine, "T", "loan", stats("T", ("x",)))
    assert result["SK_ID_CURR"].to_list() == [2, 1, 3]
    assert result["T_ROWS"].to_list() == [1, 2, 0]
    assert result["T_ENTITIES"].to_list() == [1, 1, 0]
    assert result["T_x_N"].to_list() == [0, 2, 0]
    assert result["T_x_MEAN"].to_list() == [None, 3.0, None]
    assert result["T_AVAILABLE"].to_list() == [1, 1, 0]
    assert profile["eligible_rows"] == 3


def test_status_rate_uses_observed_denominator():
    data = pl.DataFrame({"s": ["0", "1", "X", "C", None]})
    s = pl.col("s")
    expr = rate("T", "LATE", s == "1", s.is_in(["0", "1"]))
    assert data.select(expr).item() == 0.5


def test_bureau_balance_excludes_unmapped_unsafe_and_current_month(tmp_path):
    pl.DataFrame({
        "SK_ID_CURR": [1, 1], "SK_ID_BUREAU": [10, 11],
        "DAYS_CREDIT": [-50, -50], "DAYS_CREDIT_UPDATE": [-1, 1],
    }).write_csv(tmp_path / "bureau.csv")
    pl.DataFrame({
        "SK_ID_BUREAU": [10, 10, 11, 12],
        "MONTHS_BALANCE": [-1, 0, -1, -1], "STATUS": ["1", "0", "5", "C"],
    }).write_csv(tmp_path / "bureau_balance.csv")
    result, profile = balance_block(tmp_path, pl.DataFrame({"SK_ID_CURR": [1, 2]}))
    assert result["BB_ROWS"].to_list() == [1, 0]
    assert result["BB_DELINQUENT_NUMERIC_STATUS_RATE"].to_list() == [1.0, None]
    assert profile["eligible_rows"] == 1


def test_installments_retain_orphan_records_without_monetary_sums(tmp_path):
    pl.DataFrame({
        "SK_ID_CURR": [1, 1, 1, 1], "SK_ID_PREV": [10, 10, 11, 12],
        "DAYS_INSTALMENT": [-10, -10, -10, -10],
        "DAYS_ENTRY_PAYMENT": [-12, -8, None, 1],
    }).write_csv(tmp_path / "installments_payments.csv")
    result, profile = installment_block(tmp_path, pl.DataFrame({"SK_ID_CURR": [1, 2]}))
    assert result["INST_ROWS"].to_list() == [2, 0]
    assert result["INST_ENTITIES"].to_list() == [1, 0]
    assert result["INST_LATE_RECORD_RATE"].to_list() == [0.5, None]
    assert result["INST_PAYMENT_LAG_MEAN"].to_list() == [0.0, None]
    assert not any("AMT" in name for name in profile["features"])
