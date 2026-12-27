"""Compare whole-window, weekly and daily store-volume corrections after scoring."""

import argparse
from pathlib import Path

import numpy as np

import run_experiment as base
from run_bottleneck_audit import ROOT, HORIZON, score_context


def adjust_store_totals(predicted, observed, store_indices, width):
    """Match observed volume in a time block, preserving its forecast day/item shares."""
    adjusted = predicted.copy()
    for positions in store_indices:
        original = predicted[:, positions]
        old = original.sum(axis=1).reshape(-1, width).sum(axis=1)
        target = observed[:, positions].sum(axis=1).reshape(-1, width).sum(axis=1)
        if np.any((old == 0) & (target > 0)):
            raise ValueError("A zero forecast block cannot supply shares for a positive actual total")
        scales = np.divide(target, old, out=np.ones_like(old), where=old > 0)
        corrected = original * np.repeat(scales, width)[:, None]
        np.testing.assert_allclose(corrected.sum(axis=1).reshape(-1, width).sum(axis=1),
                                   target, rtol=1e-12, atol=1e-9)
        adjusted[:, positions] = corrected
    return adjusted


def run(archive, primary, predictions_path, output):
    audited = base.read_json(primary)
    assert audited["archive_sha256"] == base.digest(archive)
    assert audited["baseline_development_predictions_sha256"] == base.digest(predictions_path)
    assert audited["supported_main_scoring_gap"] == "store_total"
    data = base.Data(archive)
    windows = []
    with np.load(predictions_path) as forecasts:
        for case in audited["development_windows"]:
            origin = case["origin"]
            original = forecasts[f"d_{origin}_seasonal"]
            target = data.history[origin:origin + HORIZON]
            prepared, _ = score_context(archive, data, origin)
            baseline_score = case["scores"]["000"]["wrmsse"]
            corrections = {}
            for label, width in (("entire_28_days", HORIZON), ("each_7_day_week", 7), ("each_day", 1)):
                predicted = adjust_store_totals(original, target, data.stores, width)
                num = data.metrics.evaluate(prepared, target, predicted)
                corrections[label] = {"scores": num, "gain": baseline_score - num["wrmsse"]}
            assert abs(corrections["each_day"]["scores"]["wrmsse"] - case["scores"]["100"]["wrmsse"]) < 1e-10
            windows.append({"origin": origin, "dates": data.dates(origin), "corrections": corrections})
            print(origin, {label: row["gain"] for label, row in corrections.items()}, flush=True)
    means = {name: float(np.mean([w["corrections"][name]["gain"] for w in windows]))
             for name in windows[0]["corrections"]}
    base.write_json(output, {
        "method": "Post-hoc magnitude adjustments use observed store totals for each indicated block and retain the existing predicted proportions within the block. All scores use the same four previously observed development windows.",
        "analysis_sha256": base.digest(Path(__file__)), "primary_audit_sha256": base.digest(primary),
        "baseline_development_predictions_sha256": base.digest(predictions_path), "windows": windows,
        "mean_gain": means,
    })
    print(means, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--primary", type=Path, default=ROOT / "volume-gap/audit.json")
    parser.add_argument("--baseline", type=Path, default=ROOT / "round04/development_predictions.npz")
    parser.add_argument("--out", type=Path, default=ROOT / "volume-gap/store_timing.json")
    args = parser.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    if args.out.exists():
        raise ValueError("Use a new output file")
    run(args.archive, args.primary, args.baseline, args.out)


if __name__ == "__main__":
    main()
