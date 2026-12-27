import polars as pl

from hcdr.ownership_audit import owner_conflicts, owner_pairs


def test_multiple_owners_and_duplicate_pairs():
    raw = pl.DataFrame(
        {"SK_ID_PREV": [1, 1, 1, 2, 3], "SK_ID_CURR": [10, 10, 11, 20, None]}
    )
    pairs = owner_pairs(raw.lazy())
    assert pairs.height == 4
    result = owner_conflicts(pairs)
    assert result["distinct_prev_ids"] == 2
    assert result["conflicting_prev_ids"] == 1
    assert result["max_owners"] == 2
    assert result["incomplete_pairs"] == 1


def test_cross_source_conflict():
    first = pl.DataFrame({"SK_ID_PREV": [1], "SK_ID_CURR": [10]})
    second = pl.DataFrame({"SK_ID_PREV": [1], "SK_ID_CURR": [20]})
    assert owner_conflicts(first)["conflicting_prev_ids"] == 0
    assert owner_conflicts(second)["conflicting_prev_ids"] == 0
    assert owner_conflicts(pl.concat([first, second]))["conflicting_prev_ids"] == 1
