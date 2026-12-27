"""Use past same-event sales to prevent large forecasts on near-closure days."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

import run_experiment as base
import run_history_extension as history
import run_incumbent_store_timing as volume_trial
import run_independent_store_volume as upper
import run_store_day_mix as mix
from run_store_day_profiles import aggregates
from run_store_weekday_change import fitting_view
from run_tweedie_trial import save_predictions


ROOT = Path(__file__).resolve().parent
DISCOVERY = 1787
HOLDOUTS = {1423: ["2014-12-22", "2015-01-18"], 1815: ["2016-01-18", "2016-02-14"]}
RULES = {"discovery_origin": DISCOVERY, "holdouts": {str(k): v for k, v in HOLDOUTS.items()},
         "minimum_same_event_days": 2, "maximum_past_network_fraction": 0.05,
         "minimum_gain": 0.005, "aggregate_blend_share": upper.Q["blend_share"]}


def closure_targets(data, origin):
    assert origin == len(data.history)
    totals = aggregates(data.history, data.stores)
    events = data.calendar[["event_name_1", "event_name_2"]].fillna("").to_numpy(dtype=str)
    weekday_offsets = 7 * np.arange(1, 5)
    corrections = {}
    for day in range(origin, origin + base.HORIZON):
        for event in np.unique(events[day]):
            if not event:
                continue
            previous = np.flatnonzero((events[:origin] == event).any(axis=1))
            previous = previous[previous >= weekday_offsets[-1]]
            if len(previous) < RULES["minimum_same_event_days"]:
                continue
            ordinary = np.median(totals[previous[:, None] - weekday_offsets], axis=1)
            observed = totals[previous]
            network_ratio = observed.sum(axis=1) / ordinary.sum(axis=1)
            if network_ratio.max() > RULES["maximum_past_network_fraction"]:
                continue
            assert np.isfinite(network_ratio).all()
            share = np.divide(observed, ordinary, out=np.zeros_like(ordinary), where=ordinary > 0)
            recent_day = origin - 1 - (origin - 1 - day) % 7
            typical = np.median(totals[recent_day - weekday_offsets + 7], axis=0)
            correction = np.median(share, axis=0) * typical
            record = {"date": data.calendar.date.iloc[day], "event": event, "history_days": (previous + 1).tolist(),
                      "history_network_ratios": network_ratio.tolist(), "store_targets": correction.tolist()}
            if day - origin not in corrections or sum(corrections[day - origin]["store_targets"]) > correction.sum():
                corrections[day - origin] = record
    return corrections


def apply_guard(point, stores, targets):
    adjusted = point.copy()
    for lead, entry in targets.items():
        for indexes, target in zip(stores, entry["store_targets"], strict=True):
            current = adjusted[lead, indexes].sum()
            assert current > 0 or target == 0
            if current > 0:
                adjusted[lead, indexes] *= target / current
    return adjusted


def forecasts(visible, origin, incumbent, blended):
    targets = closure_targets(visible, origin)
    return {"A": incumbent, "blend": blended, "guard": apply_guard(incumbent, visible.stores, targets),
            "blend_guard": apply_guard(blended, visible.stores, targets)}, list(targets.values())


def score(archive, data, origin, point):
    row = history.assess(archive, data, origin, point)
    scores = row["scores"]
    row["incremental_blend_gain"] = scores["guard"]["wrmsse"] - scores["blend_guard"]["wrmsse"]
    return row


def discover(archive, outputs, run, signed):
    result = outputs / "M5-store-closure-guard-development.json"
    if result.exists():
        raise ValueError("Development already fixed")
    source = ROOT / "incumbent-store-timing"
    receipt = outputs / "M5-incumbent-store-timing-confirmation.json"
    expected = base.read_json(receipt)
    lock = source / "confirmation_lock.json"
    sealed = base.read_json(lock)
    path = source / "confirmation_predictions.npz"
    assert expected["origin"] == DISCOVERY and sealed["arm"] == "volume_and_timing"
    assert expected["lock_sha256"] == base.digest(lock) and sealed["predictions_sha256"] == base.digest(path)
    with np.load(path) as batch:
        a, b = batch["A"], batch[sealed["arm"]]
    data = base.Data(archive)
    point, targets = forecasts(fitting_view(data, DISCOVERY), DISCOVERY, a, b)
    row = score(archive, data, DISCOVERY, point)
    assert row["scores"]["A"] == expected["scores"]["A"]
    assert row["scores"]["blend"] == expected["scores"][sealed["arm"]]
    base.write_json(result, {**row, "rules": RULES, "stamps": signed, "closure_days": targets,
        "source_receipt_sha256": base.digest(receipt), "guard_advance": row["gain"]["guard"] >= RULES["minimum_gain"],
        "blend_advance": row["incremental_blend_gain"] >= RULES["minimum_gain"],
        "predictions_sha256": save_predictions(run / "discovery_predictions.npz", point)})


def holdout(archive, outputs, run, signed, origin):
    selection = outputs / "M5-store-closure-guard-development.json"
    frozen = base.read_json(selection)
    assert frozen["stamps"] == signed and frozen["guard_advance"]
    assert frozen["predictions_sha256"] == base.digest(run / "discovery_predictions.npz")
    result = run / f"d_{origin}.json"
    if result.exists():
        raise ValueError("Holdout already scored")
    data = base.Data(archive)
    assert list(data.dates(origin)) == HOLDOUTS[origin]
    visible = fitting_view(data, origin)
    checkpoint, timing = history.fit_span(visible, origin, 13)
    a = mix.daily_mix(checkpoint, data.stores)
    totals, aggregate_time = upper.fit_upper(visible, origin)
    b = upper.blend(a, totals, data.stores)
    point, targets = forecasts(visible, origin, a, b)
    checksum = save_predictions(run / f"d_{origin}_predictions.npz", point)
    lock = run / f"d_{origin}_lock.json"
    base.write_json(lock, {"selection_sha256": base.digest(selection), "predictions_sha256": checksum})
    row = score(archive, data, origin, point)
    base.write_json(result, {**row, "lock_sha256": base.digest(lock), "closure_days": targets,
                             "baseline_timing": timing, "aggregate_timing": aggregate_time})


def summarize(outputs, run, signed):
    selection = outputs / "M5-store-closure-guard-development.json"
    frozen = base.read_json(selection)
    assert frozen["stamps"] == signed
    rows = []
    for origin in HOLDOUTS:
        row = base.read_json(run / f"d_{origin}.json")
        lock = run / f"d_{origin}_lock.json"
        sealed = base.read_json(lock)
        assert row["lock_sha256"] == base.digest(lock) and sealed["selection_sha256"] == base.digest(selection)
        assert sealed["predictions_sha256"] == base.digest(run / f"d_{origin}_predictions.npz")
        rows.append(row)
    closure_rows = [r for r in rows if r["closure_days"]]
    guard_promote = frozen["guard_advance"] and bool(closure_rows) and all(
        r["gain"]["guard"] >= RULES["minimum_gain"] for r in closure_rows)
    gains = [r["incremental_blend_gain"] for r in rows]
    blend_promote = guard_promote and frozen["blend_advance"] and min(gains) > 0 and mean(gains) >= RULES["minimum_gain"]
    base.write_json(outputs / "M5-store-closure-guard-results.json", {"rules": RULES, "holdouts": rows,
        "selection_sha256": base.digest(selection), "guard_promote": guard_promote, "blend_promote": blend_promote})
    print(f"Closure guard {guard_promote}; independent blending {blend_promote}; gains {gains}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("discover", "holdout", "summarize"))
    parser.add_argument("--origin", type=int, choices=HOLDOUTS)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--outputs", type=Path, required=True)
    args = parser.parse_args()
    run = ROOT / "store-closure-guard"
    run.mkdir(exist_ok=True, parents=True)
    signed = {"baseline": volume_trial.signature(args.archive, args.outputs), "model_sha256": base.digest(Path(__file__))}
    if args.phase == "discover":
        discover(args.archive, args.outputs, run, signed)
    elif args.phase == "holdout":
        holdout(args.archive, args.outputs, run, signed, args.origin)
    else:
        summarize(args.outputs, run, signed)


if __name__ == "__main__":
    main()
