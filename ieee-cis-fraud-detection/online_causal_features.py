"""Strictly causal online entity feature engine with delayed-feedback support.

Implements F1 (Strict Online: X_{1:t}) and F2 (Delayed Feedback: X_{1:t}, Y_{i: t_i + d <= t})
semantics so streaming transaction features satisfy future-information invariance:
modifying, appending, or mutating any row strictly after time `t` never alters
predictions or features computed at or before time `t`.

Same-second transactions split across consecutive streaming chunks are held in a
pending timestamp buffer and committed ONLY once a strictly later timestamp arrives
(or ``flush()`` is called explicitly), ensuring chunk-boundary invariance even when
a chunk boundary falls inside a same-second tie.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Any

import numpy as np
import polars as pl

from baseline import ID, TARGET, TIME
from rolling_validation import DAY

ONLINE_FEATURES = (
    "online_proxy_event_count",
    "online_proxy_previous_days",
    "online_proxy_amount_mean",
    "online_proxy_amount_std",
    "online_proxy_c13_distinct",
)
DELAYED_LABEL_FEATURES = (
    "online_delayed_label_count",
    "online_delayed_fraud_count",
    "online_delayed_fraud_rate",
)


@dataclass
class _EntityBucket:
    events: int = 0
    amount_n: int = 0
    amount_sum: float = 0.0
    amount_sq: float = 0.0
    last_time: float | None = None
    c13_seen: set[float] | None = None
    delayed_labels: int = 0
    delayed_frauds: int = 0

    def __post_init__(self) -> None:
        if self.c13_seen is None:
            self.c13_seen = set()


class StrictOnlineEntityTracker:
    """Single-pass, strictly causal entity aggregator with snapshot/restore.

    Invariants enforced by construction:
      1. Strict temporal causality: features at timestamp `t` depend ONLY on
         events with strictly earlier timestamps `t' < t` (same-second ties
         never leak into one another—even when split across consecutive chunks).
      2. Delayed-feedback safety (optional): labels `Y_i` emitted at `t_i` enter
         entity state ONLY when `t_i + label_delay_seconds <= t`. If
         ``freeze_labels_after_time`` is set, labels with ``t_i > cutoff`` are
         never enqueued (enabling controlled History-Only vs. Live-Feedback ablations).
      3. Chunk & snapshot invariance: processing a sorted stream 1-by-1, in
         arbitrary chunks (including mid-second splits), or across JSON
         snapshot/restore produces bit-identical outputs.
    """

    def __init__(
        self,
        keys: tuple[str, ...],
        *,
        label_delay_days: float | None = None,
        freeze_labels_after_time: float | None = None,
    ) -> None:
        if not keys:
            raise ValueError("keys must be a non-empty tuple of column names")
        if label_delay_days is not None and label_delay_days < 0:
            raise ValueError("label_delay_days must be non-negative")
        self.keys = tuple(keys)
        self.label_delay_seconds = None if label_delay_days is None else float(label_delay_days) * DAY
        self.freeze_labels_after_time = (
            None if freeze_labels_after_time is None else float(freeze_labels_after_time)
        )
        self._state: dict[tuple[Any, ...], _EntityBucket] = {}
        self._pending_labels: list[tuple[float, tuple[Any, ...], int]] = []
        self._last_seen_time: float | None = None
        self._pending_time: float | None = None
        self._pending_updates: list[tuple[tuple[Any, ...], float | None, float | None, int | None]] = []

    def _commit_pending_second(self) -> None:
        """Commit buffered updates for ``self._pending_time`` into strictly-past state."""
        if self._pending_time is None:
            return
        t_float = self._pending_time
        include_labels = self.label_delay_seconds is not None
        for key_tuple, amt, c13, lbl in self._pending_updates:
            bucket = self._state.setdefault(key_tuple, _EntityBucket())
            bucket.events += 1
            bucket.last_time = t_float
            if amt is not None:
                bucket.amount_n += 1
                bucket.amount_sum += amt
                bucket.amount_sq += amt * amt
            if c13 is not None:
                bucket.c13_seen.add(c13)
            if include_labels and lbl is not None:
                if self.freeze_labels_after_time is None or t_float <= self.freeze_labels_after_time:
                    assert self.label_delay_seconds is not None
                    heapq.heappush(
                        self._pending_labels,
                        (t_float + self.label_delay_seconds, key_tuple, lbl),
                    )
        self._pending_updates.clear()
        self._pending_time = None

    def flush(self) -> None:
        """Explicitly commit the final buffered timestamp (call only after stream end)."""
        self._commit_pending_second()

    def _release_mature_labels(self, current_time: float) -> None:
        while self._pending_labels and self._pending_labels[0][0] <= current_time:
            _, entity_key, label = heapq.heappop(self._pending_labels)
            bucket = self._state.setdefault(entity_key, _EntityBucket())
            bucket.delayed_labels += 1
            bucket.delayed_frauds += int(label)

    def _query_entity(self, entity_key: tuple[Any, ...], current_time: float) -> tuple[float, ...]:
        bucket = self._state.get(entity_key)
        if bucket is None or bucket.events == 0:
            base = (0.0, math.nan, math.nan, math.nan, math.nan)
        else:
            prev_days = (
                (current_time - bucket.last_time) / DAY
                if bucket.last_time is not None
                else math.nan
            )
            if bucket.amount_n >= 1:
                mean = bucket.amount_sum / bucket.amount_n
                if bucket.amount_n >= 2:
                    var = max(bucket.amount_sq / bucket.amount_n - mean * mean, 0.0)
                    std = math.sqrt(var)
                else:
                    std = math.nan
            else:
                mean = math.nan
                std = math.nan
            distinct = float(len(bucket.c13_seen)) if bucket.c13_seen else math.nan
            base = (float(bucket.events), prev_days, mean, std, distinct)

        if self.label_delay_seconds is None:
            return base
        if bucket is None or bucket.delayed_labels == 0:
            return (*base, 0.0, 0.0, math.nan)
        return (
            *base,
            float(bucket.delayed_labels),
            float(bucket.delayed_frauds),
            float(bucket.delayed_frauds) / float(bucket.delayed_labels),
        )

    def process_batch(self, chunk: pl.DataFrame) -> pl.DataFrame:
        """Compute strictly causal features for `chunk` (non-decreasing TransactionDT across calls)."""
        include_labels = self.label_delay_seconds is not None
        feature_names = ONLINE_FEATURES + (DELAYED_LABEL_FEATURES if include_labels else ())
        if chunk.height == 0:
            return pl.DataFrame(
                {ID: pl.Series([], dtype=chunk.schema[ID]),
                 **{name: pl.Series([], dtype=pl.Float32) for name in feature_names}}
            )

        has_target = include_labels and TARGET in chunk.columns
        cols = [ID, TIME, *self.keys, "TransactionAmt", "C13"]
        if has_target:
            cols.append(TARGET)
        indexed = chunk.select(cols).with_row_index("_orig_pos")
        ordered = indexed.sort(TIME, "_orig_pos")

        min_time = ordered[TIME].drop_nulls().min()
        if (
            min_time is not None
            and self._last_seen_time is not None
            and float(min_time) < self._last_seen_time
        ):
            raise ValueError(
                f"Out-of-order batch timestamp {min_time} < last seen {self._last_seen_time}"
            )

        rows = ordered.to_dicts()
        out_matrix = np.full((chunk.height, len(feature_names)), np.nan, dtype=np.float32)

        idx = 0
        n_rows = len(rows)
        while idx < n_rows:
            t_val = rows[idx][TIME]
            end = idx + 1
            while end < n_rows and rows[end][TIME] == t_val:
                end += 1

            if t_val is not None:
                t_float = float(t_val)
                # Commit any earlier buffered timestamp strictly before querying t_float.
                if self._pending_time is not None and t_float > self._pending_time:
                    self._commit_pending_second()

                if include_labels:
                    self._release_mature_labels(t_float)

                # Phase 1: Query strictly-past state (t' < t_float) for every row at t_float.
                for pos in range(idx, end):
                    row = rows[pos]
                    key_tuple = tuple(row[k] for k in self.keys)
                    if any(v is None for v in key_tuple):
                        continue
                    feats = self._query_entity(key_tuple, t_float)
                    out_matrix[int(row["_orig_pos"])] = np.asarray(feats, dtype=np.float32)

                    amt_raw = row["TransactionAmt"]
                    amt = (
                        float(amt_raw)
                        if amt_raw is not None and math.isfinite(float(amt_raw)) and float(amt_raw) >= 0
                        else None
                    )
                    c13_raw = row["C13"]
                    c13 = float(c13_raw) if c13_raw is not None and math.isfinite(float(c13_raw)) else None
                    lbl = int(row[TARGET]) if has_target and row[TARGET] is not None else None
                    # Phase 2: Buffer updates for t_float; committed only once t' > t_float arrives.
                    self._pending_updates.append((key_tuple, amt, c13, lbl))

                self._pending_time = t_float
                self._last_seen_time = t_float

            idx = end

        return pl.DataFrame({
            ID: chunk[ID],
            **{name: pl.Series(name, out_matrix[:, col_i], dtype=pl.Float32)
               for col_i, name in enumerate(feature_names)},
        })

    def snapshot(self) -> dict[str, Any]:
        """Serialize tracker state (including pending same-second buffer) for exact restore."""
        return {
            "keys": list(self.keys),
            "label_delay_seconds": self.label_delay_seconds,
            "freeze_labels_after_time": self.freeze_labels_after_time,
            "last_seen_time": self._last_seen_time,
            "pending_time": self._pending_time,
            "pending_updates": [
                [list(k), amt, c13, lbl]
                for k, amt, c13, lbl in self._pending_updates
            ],
            "state": [
                {
                    "key": list(k),
                    "events": b.events,
                    "amount_n": b.amount_n,
                    "amount_sum": b.amount_sum,
                    "amount_sq": b.amount_sq,
                    "last_time": b.last_time,
                    "c13_seen": sorted(b.c13_seen) if b.c13_seen else [],
                    "delayed_labels": b.delayed_labels,
                    "delayed_frauds": b.delayed_frauds,
                }
                for k, b in sorted(self._state.items(), key=lambda kv: str(kv[0]))
            ],
            "pending_labels": [
                [avail_t, list(k), int(lbl)]
                for avail_t, k, lbl in sorted(self._pending_labels, key=lambda x: (x[0], str(x[1]), x[2]))
            ],
        }

    @classmethod
    def from_snapshot(cls, data: dict[str, Any]) -> StrictOnlineEntityTracker:
        delay_sec = data["label_delay_seconds"]
        tracker = cls(
            tuple(data["keys"]),
            label_delay_days=None if delay_sec is None else float(delay_sec) / DAY,
            freeze_labels_after_time=data.get("freeze_labels_after_time"),
        )
        tracker._last_seen_time = data.get("last_seen_time", data.get("last_committed_time"))
        tracker._pending_time = data.get("pending_time")
        tracker._pending_updates = [
            (tuple(k), amt, c13, lbl)
            for k, amt, c13, lbl in data.get("pending_updates", [])
        ]
        for item in data["state"]:
            key_tuple = tuple(item["key"])
            tracker._state[key_tuple] = _EntityBucket(
                events=int(item["events"]),
                amount_n=int(item["amount_n"]),
                amount_sum=float(item["amount_sum"]),
                amount_sq=float(item["amount_sq"]),
                last_time=item["last_time"],
                c13_seen=set(float(x) for x in item["c13_seen"]),
                delayed_labels=int(item["delayed_labels"]),
                delayed_frauds=int(item["delayed_frauds"]),
            )
        tracker._pending_labels = [
            (float(avail_t), tuple(k), int(lbl))
            for avail_t, k, lbl in data["pending_labels"]
        ]
        heapq.heapify(tracker._pending_labels)
        return tracker


def strict_online_entity_statistics(
    stream: pl.DataFrame,
    keys: tuple[str, ...],
    *,
    label_delay_days: float | None = None,
    freeze_labels_after_time: float | None = None,
) -> pl.DataFrame:
    """Compute strictly causal F1 (online) / F2 (delayed-feedback) features for a full stream."""
    tracker = StrictOnlineEntityTracker(
        keys,
        label_delay_days=label_delay_days,
        freeze_labels_after_time=freeze_labels_after_time,
    )
    return tracker.process_batch(stream)
