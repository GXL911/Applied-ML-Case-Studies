import polars as pl
import pytest

from hcdr.relational_audit import audit_relation, checked_parent


def test_fk_counts_and_owner_consistency():
    parent = checked_parent(
        pl.DataFrame({"SK_ID_PREV": [1, 2, 3], "SK_ID_CURR": [10, 20, 30]}).lazy(),
        "SK_ID_PREV",
        "SK_ID_CURR",
    )
    child = pl.DataFrame(
        {
            "SK_ID_PREV": [1, 1, 2, 2, 9, None],
            "SK_ID_CURR": [10, 10, 99, None, 90, 50],
        }
    ).lazy()
    r = audit_relation("synthetic", child, parent, "SK_ID_PREV", check_owner=True)
    assert r["child_rows"] == 6
    assert r["matched_rows"] == 4
    assert r["orphan_rows"] == 1
    assert r["null_fk_rows"] == 1
    assert r["owner_consistent_rows"] == 2
    assert r["owner_missing_rows"] == 1
    assert r["owner_mismatch_rows"] == 1
    assert r["distinct_child_keys"] == 3
    assert r["distinct_matched_keys"] == 2
    assert r["parent_unreferenced_keys"] == 1


def test_parent_rejects_duplicate_keys():
    with pytest.raises(ValueError):
        checked_parent(pl.DataFrame({"id": [1, 1]}).lazy(), "id")


def test_fk_without_owner_check():
    parent = checked_parent(pl.DataFrame({"id": [1, 2]}).lazy(), "id")
    child = pl.DataFrame({"id": [1, 1, 9]}).lazy()
    r = audit_relation("simple", child, parent, "id")
    assert r["matched_rows"] == 2
    assert r["orphan_rows"] == 1
    assert r["distinct_matched_keys"] == 1
    assert r["owner_mismatch_rows"] is None
