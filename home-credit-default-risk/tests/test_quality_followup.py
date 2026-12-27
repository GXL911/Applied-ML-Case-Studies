import polars as pl

from hcdr.quality_followup import conditional_counts, joint_masks, null_mask, tail_profile


def test_equal_marginal_missing_counts_can_disagree():
    frame = pl.DataFrame({"a": [None, 1, 2], "b": [1, None, 2]}).lazy()
    result = joint_masks(frame, [null_mask("a"), null_mask("b")])
    assert result == {
        "rows": 3, "all_true": 0, "any_true": 2, "mixed_rows": 2, "all_false": 1
    }


def test_conditional_counts_keep_group_denominators():
    frame = pl.DataFrame({"g": ["a", "a", "b"], "x": [None, 1, None]}).lazy()
    rows = conditional_counts(frame, "g", {"x_null": null_mask("x")})
    assert rows == [
        {"g": "a", "rows": 2, "x_null": 1},
        {"g": "b", "rows": 1, "x_null": 1},
    ]


def test_tail_profile_excludes_nonfinite_values():
    frame = pl.DataFrame({"x": [None, float("nan"), float("inf"), 1.0, 3.0]}).lazy()
    result = tail_profile(frame, "x")
    assert result["rows"] == 5
    assert result["finite_rows"] == 2
    assert result["p50"] == 2.0
    assert result["max"] == 3.0
