import polars as pl

from hcdr.relational_features import balance_block
from hcdr.run_p3c import HIERARCHY, SPECS, WINDOWS
from hcdr.temporal_features import hierarchy, recent


def test_hierarchy_weights_loans_equally_not_records():
    history = pl.DataFrame({
        "SK_ID_CURR": [1, 1, 1, 1],
        "loan": [10, 10, 10, 11],
        "SIGNAL": [0.0, 0.0, 0.0, 6.0],
    })
    out, profile = hierarchy(history.lazy(), pl.DataFrame({"SK_ID_CURR": [1, 2]}),
                             "H", "loan")
    assert out["H_LOAN_MEAN_MEAN"].to_list() == [3.0, None]
    assert out["H_LOAN_POS_RATE_MEAN"].to_list() == [0.5, None]
    assert out["H_ROWS"].to_list() == [2, 0]
    assert profile["eligible_rows"] == 2


def test_recent_window_excludes_zero_and_old_records():
    data = pl.DataFrame({
        "SK_ID_CURR": [1] * 5, "loan": [1] * 5,
        "month": [-4, -3, -1, 0, 1],
        "SIGNAL": [99.0, 2.0, 4.0, 99.0, 99.0],
    })
    out, _ = recent(data.lazy(), pl.DataFrame({"SK_ID_CURR": [1, 2]}),
                    "W", "loan", "month", 3)
    assert out["W_ROWS"].to_list() == [2, 0]
    assert out["W_SIGNAL_MEAN"].to_list() == [3.0, None]


def test_relaxed_balance_keeps_mapping_constraint(tmp_path):
    pl.DataFrame({
        "SK_ID_CURR": [1, 1], "SK_ID_BUREAU": [10, 11],
        "DAYS_CREDIT": [-50, -50], "DAYS_CREDIT_UPDATE": [-1, 1],
    }).write_csv(tmp_path / "bureau.csv")
    pl.DataFrame({
        "SK_ID_BUREAU": [10, 10, 11, 12],
        "MONTHS_BALANCE": [-1, 0, -1, -1], "STATUS": ["1", "0", "5", "C"],
    }).write_csv(tmp_path / "bureau_balance.csv")
    spine = pl.DataFrame({"SK_ID_CURR": [1, 2]})
    safe, _ = balance_block(tmp_path, spine)
    relaxed, _ = balance_block(tmp_path, spine, conservative=False)
    assert safe.columns == relaxed.columns
    assert safe["BB_ROWS"].to_list() == [1, 0]
    assert relaxed["BB_ROWS"].to_list() == [3, 0]


def test_experiment_registry_is_bounded():
    assert len(SPECS) == 6
    assert len(HIERARCHY) == 4 and len(WINDOWS) == 8
    assert "BB" not in SPECS["E012_no_bb"]
    assert "CARD" not in SPECS["E013_core_four"]
    assert SPECS["E017_relaxed_bureau"][:2] == ("R_BUR", "R_BB")
