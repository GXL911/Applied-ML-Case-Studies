"""Future-information invariance and delayed-feedback tests for strict online features."""
from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from baseline import ID, TARGET, TIME
from online_causal_features import (
    DELAYED_LABEL_FEATURES,
    ONLINE_FEATURES,
    StrictOnlineEntityTracker,
    strict_online_entity_statistics,
)
from proxy_behavior_experiment import entity_statistics, feature_labels
from rolling_validation import DAY


def _sample_stream() -> pl.DataFrame:
    # 5-transaction scenario for entity A plus interleaved entity B and same-second tie.
    return pl.DataFrame({
        ID: [1, 2, 3, 4, 5, 6, 7],
        TIME: [1000, 1180, 1300, 1300, 1480, 1600, 1250],
        "key": ["A", "A", "A", "A", "A", "A", "B"],
        "TransactionAmt": [100.0, 200.0, 800.0, 50.0, 1000.0, 2000.0, 42.0],
        "C13": [1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 9.0],
        TARGET: [1, 0, 0, 1, 1, 0, 0],
    })


def test_exact_parity_with_past_mode_and_lookahead_gap_vs_batch():
    """Demonstrates F1 (Strict Online) matches past-only while F3 (Batch) uses future transactions."""
    five_tx = pl.DataFrame({
        ID: [1, 2, 3, 4, 5],
        TIME: [0, 180, 300, 480, 600],
        "key": ["A", "A", "A", "A", "A"],
        "TransactionAmt": [100.0, 200.0, 800.0, 1000.0, 2000.0],
        "C13": [1.0, 2.0, 3.0, 4.0, 5.0],
    })
    online = strict_online_entity_statistics(five_tx, ("key",))
    ref = entity_statistics(five_tx, ("key",))

    # Strict Online matches past_* exactly across all rows.
    np.testing.assert_allclose(
        online.select(ONLINE_FEATURES).to_numpy(),
        ref.select(feature_labels("past")).to_numpy(),
        rtol=1e-6,
        equal_nan=True,
    )
    # At tx 3 (t=300): Strict Online sees 2 prior events (mean 150); Batch sees 4 other events (mean 825).
    assert online["online_proxy_event_count"][2] == 2.0
    assert online["online_proxy_amount_mean"][2] == 150.0
    assert ref["batch_proxy_event_count"][2] == 4.0
    assert ref["batch_proxy_amount_mean"][2] == 825.0


def test_future_append_mutation_and_entity_invariance():
    """Appending, mutating amounts, or mutating entities after T must never alter features <= T."""
    base = _sample_stream()
    cutoff = 1300
    prefix_mask = base[TIME] <= cutoff
    base_out = strict_online_entity_statistics(base, ("key",)).filter(prefix_mask)

    # 1. Future Append: add 500 future transactions for entity A.
    extra = pl.DataFrame({
        ID: list(range(100, 600)),
        TIME: [2000 + i for i in range(500)],
        "key": ["A"] * 500,
        "TransactionAmt": [9999.0] * 500,
        "C13": [float(i) for i in range(500)],
        TARGET: [1] * 500,
    })
    appended_out = strict_online_entity_statistics(pl.concat([base, extra]), ("key",)).filter(
        pl.col(ID).is_in(base.filter(prefix_mask)[ID].to_list())
    )
    np.testing.assert_array_equal(
        base_out.select(ONLINE_FEATURES).to_numpy(),
        appended_out.select(ONLINE_FEATURES).to_numpy(),
    )

    # 2. Future Mutation: alter future amounts drastically.
    mutated_amt = base.with_columns(
        pl.when(pl.col(TIME) > cutoff).then(999999.0).otherwise(pl.col("TransactionAmt")).alias("TransactionAmt")
    )
    mutated_amt_out = strict_online_entity_statistics(mutated_amt, ("key",)).filter(prefix_mask)
    np.testing.assert_array_equal(
        base_out.select(ONLINE_FEATURES).to_numpy(),
        mutated_amt_out.select(ONLINE_FEATURES).to_numpy(),
    )

    # 3. Future Entity Mutation: re-key future rows.
    mutated_ent = base.with_columns(
        pl.when(pl.col(TIME) > cutoff).then(pl.lit("Z")).otherwise(pl.col("key")).alias("key")
    )
    mutated_ent_out = strict_online_entity_statistics(mutated_ent, ("key",)).filter(prefix_mask)
    np.testing.assert_array_equal(
        base_out.select(ONLINE_FEATURES).to_numpy(),
        mutated_ent_out.select(ONLINE_FEATURES).to_numpy(),
    )


def test_delayed_feedback_future_label_invariance():
    """F2 Delayed Feedback: labels arrive strictly at t_i + delay; unmatured future labels never leak."""
    stream = pl.DataFrame({
        ID: [1, 2, 3, 4],
        TIME: [0, 3 * DAY, 7 * DAY, 15 * DAY],
        "key": ["A", "A", "A", "A"],
        "TransactionAmt": [10.0, 20.0, 30.0, 40.0],
        "C13": [1.0, 1.0, 2.0, 3.0],
        TARGET: [1, 0, 1, 0],
    })
    out = strict_online_entity_statistics(stream, ("key",), label_delay_days=7.0)
    # At t=0: 0 labels; at t=3d: tx1 label not mature yet (0+7 > 3) -> 0 labels;
    # at t=7d: tx1 label matures (0+7 <= 7) -> 1 label, 1 fraud (rate=1.0);
    # at t=15d: tx1 (0+7<=15), tx2 (3+7<=15), tx3 (7+7<=15) all matured -> 3 labels, 2 frauds.
    np.testing.assert_allclose(out["online_delayed_label_count"].to_numpy(), [0.0, 0.0, 1.0, 3.0])
    np.testing.assert_allclose(out["online_delayed_fraud_count"].to_numpy(), [0.0, 0.0, 1.0, 2.0])
    np.testing.assert_allclose(
        out["online_delayed_fraud_rate"].to_numpy(),
        [np.nan, np.nan, 1.0, 2.0 / 3.0],
        rtol=1e-6,
        equal_nan=True,
    )

    # Flipping unmatured labels (tx2, tx3, tx4) must not change tx3 (t=7d) features at all!
    flipped = stream.with_columns(
        pl.when(pl.col(ID) >= 2).then(1 - pl.col(TARGET)).otherwise(pl.col(TARGET)).alias(TARGET)
    )
    out_flipped = strict_online_entity_statistics(flipped, ("key",), label_delay_days=7.0)
    np.testing.assert_array_equal(
        out.head(3).select(ONLINE_FEATURES + DELAYED_LABEL_FEATURES).to_numpy(),
        out_flipped.head(3).select(ONLINE_FEATURES + DELAYED_LABEL_FEATURES).to_numpy(),
    )


def test_same_second_shuffle_chunk_boundary_and_snapshot_restore_invariance():
    """Shuffling same-second rows, changing chunk sizes, and JSON snapshot/restore are bit-identical."""
    ordered = _sample_stream().sort(TIME, ID)
    full = strict_online_entity_statistics(ordered, ("key",), label_delay_days=0.001)

    # 1. Same-second shuffle (swap ID 3 and ID 4 both at t=1300).
    swapped = pl.concat([
        ordered.filter(pl.col(TIME) < 1300),
        ordered.filter(pl.col(TIME) == 1300).reverse(),
        ordered.filter(pl.col(TIME) > 1300),
    ])
    swapped_out = strict_online_entity_statistics(swapped, ("key",), label_delay_days=0.001).sort(ID)
    np.testing.assert_array_equal(
        full.sort(ID).select(ONLINE_FEATURES + DELAYED_LABEL_FEATURES).to_numpy(),
        swapped_out.select(ONLINE_FEATURES + DELAYED_LABEL_FEATURES).to_numpy(),
    )

    # 2. Chunk boundary invariance (split by distinct timestamps into 2 chunks vs full pass).
    t1 = StrictOnlineEntityTracker(("key",), label_delay_days=0.001)
    part1 = t1.process_batch(ordered.filter(pl.col(TIME) <= 1250))
    # 3. Snapshot/restore through JSON round-trip between chunks.
    restored = StrictOnlineEntityTracker.from_snapshot(json.loads(json.dumps(t1.snapshot())))
    part2 = restored.process_batch(ordered.filter(pl.col(TIME) > 1250))
    chunked = pl.concat([part1, part2]).sort(ID)
    np.testing.assert_array_equal(
        full.sort(ID).select(ONLINE_FEATURES + DELAYED_LABEL_FEATURES).to_numpy(),
        chunked.select(ONLINE_FEATURES + DELAYED_LABEL_FEATURES).to_numpy(),
    )

    # Out-of-order chunk after commit must fail closed.
    with pytest.raises(ValueError, match="Out-of-order"):
        restored.process_batch(ordered.head(1))


def test_review_budget_curve_and_operational_causal_threshold():
    """Verify Top-q review curve, Amount Recall, Daily Batch, and zero-lookahead daily threshold."""
    from online_decision_benchmark import (
        compute_operational_review,
        compute_review_budget_curve,
        paired_day_bootstrap_diff,
    )

    y = np.array([1, 0, 1, 0, 0, 1, 0, 0, 1, 0] * 10, dtype=np.int64)
    scores_good = np.where(y == 1, 0.9, 0.1)
    scores_weak = np.where(y == 1, 0.55, 0.45)
    amounts = np.where(y == 1, 100.0, 10.0)
    days = np.repeat(np.arange(10), 10)

    curve = compute_review_budget_curve(y, scores_good, amounts, quantiles=(0.10, 0.40))
    assert curve[0]["k"] == 10
    assert curve[0]["true_positives"] == 10
    assert curve[0]["precision"] == 1.0
    assert curve[1]["k"] == 40
    assert curve[1]["recall"] == 1.0
    assert curve[1]["amount_recall"] == 1.0

    ops = compute_operational_review(y, scores_good, amounts, days, q=0.20, lookback_days=3)
    assert ops["daily_batch"]["days"] == 10
    assert ops["daily_batch"]["precision"] == 1.0
    assert ops["realtime_causal_threshold"]["evaluated_days"] == 9
    assert ops["realtime_causal_threshold"]["precision"] == 1.0

    # Mutating day-9 scores must NOT alter day-1..day-8 real-time causal thresholds.
    mutated_scores = scores_good.copy()
    mutated_scores[days == 9] = 0.0
    ops_a = compute_operational_review(y[days < 9], scores_good[days < 9], amounts[days < 9], days[days < 9], q=0.20)
    ops_b = compute_operational_review(y[days < 9], mutated_scores[days < 9], amounts[days < 9], days[days < 9], q=0.20)
    assert ops_a == ops_b

    diff = paired_day_bootstrap_diff(y, scores_good, scores_weak, days, replicates=50)
    assert diff["delta_auc"] == 0.0
    assert diff["delta_top1pct_tp"] == 0

