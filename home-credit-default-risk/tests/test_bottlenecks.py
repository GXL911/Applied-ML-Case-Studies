import polars as pl
import pytest

from hcdr.run_bottlenecks import ACTIVE_FIELDS, KEY, active_loan_features, arm_configs


def test_active_loans_use_paired_amounts_and_the_frozen_time_filter(tmp_path):
    pl.DataFrame(
        {
            KEY: [1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 9],
            'DAYS_CREDIT': [-30, -30, -30, 0, -30, -30, -30, -30, -30, -30, -30],
            'DAYS_CREDIT_UPDATE': [-1, -1, -1, -1, 0, -1, -1, -1, -1, -1, -1],
            'CREDIT_ACTIVE': ['Active'] * 2 + ['Closed'] + ['Active'] * 8,
            'AMT_CREDIT_SUM_DEBT': [100, 100, 99, 99, 99, -1, 4, None, 99, 0, 100],
            'AMT_CREDIT_SUM': [200, 100, 100, 100, 100, 100, 0, 100, None, 200, 100],
        }
    ).write_csv(tmp_path / 'bureau.csv')
    spine = pl.DataFrame({KEY: [4, 2, 1, 3]})
    result = active_loan_features(tmp_path, spine)
    assert result[KEY].equals(spine[KEY])
    weighted, largest = ACTIVE_FIELDS
    assert result[weighted].to_list() == [None, None, pytest.approx(2 / 3), 0.0]
    assert result[largest].to_list() == [None, None, 1.0, 0.0]


def test_bureau_balance_ablation_keeps_only_the_global_flag_in_the_flag_arm():
    fields = [f'APP_{i}' for i in range(265)] + ['BB_AVAILABLE']
    fields += [f'BB_{i}' for i in range(9)] + [f'W_BB_{i}' for i in range(14)]
    control = {'num_leaves': 31, 'n_estimators': 1200, 'random_state': 2026}
    specs = arm_configs(fields, control)
    assert set(specs['E024_without_bb']['drop']) == set(fields[265:])
    assert set(specs['E025_bb_flag_only']['drop']) == set(fields[266:])
    assert specs['E021_active']['config'] == control
    assert specs['E022_leaves63']['config'] == {**control, 'num_leaves': 63}
    assert specs['E023_active_leaves63']['add'] == list(ACTIVE_FIELDS)
