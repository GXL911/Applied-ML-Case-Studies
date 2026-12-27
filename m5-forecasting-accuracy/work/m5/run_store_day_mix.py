"""Confirm a fixed store-day volume with item shares from the longer Poisson fit."""

import argparse
from pathlib import Path

import numpy as np

import run_boosting_rounds as curve
import run_experiment as base
import run_store_weekday_change as weekday
from run_store_timing_diagnostic import adjust_store_totals
from run_tweedie_trial import save_predictions


ROOT = Path(__file__).resolve().parent
QUESTION_FILE = ROOT / "store_day_mix_question.json"
QUESTION = base.read_json(QUESTION_FILE)


def daily_mix(points, stores):
    return adjust_store_totals(points["200"], points["100"], stores, width=1)


def stamps(archive, workspace, outputs):
    audit_file = outputs / "M5-boosting-reversal-audit.json"
    source = workspace / "boosting-rounds/decision.json"
    audit = base.read_json(audit_file)
    assert audit["source_sha256"] == base.digest(source)
    assert audit["code_sha256"] == base.digest(ROOT / "audit_boosting_reversal.py")
    interval = curve.stamp(archive, workspace, outputs)
    assert base.read_json(source)["stamps"] == interval
    return {"initial_curve_stamps": interval, "audit_sha256": base.digest(audit_file),
            "mix_code_sha256": base.digest(Path(__file__)), "mix_question_sha256": base.digest(QUESTION_FILE),
            "mix_implementation_sha256": base.digest(ROOT / "run_store_timing_diagnostic.py")}


def freeze(outputs, run, signed):
    decision = run / "decision.json"
    if decision.exists():
        raise ValueError("The mixture is already frozen")
    evidence = base.read_json(outputs / "M5-boosting-reversal-audit.json")
    case = QUESTION["selected_case_from_retrospective_audit"]
    gains = {row["origin"]: row["gain_vs_100"][case] for row in evidence["windows"]}
    assert min(gains.values()) > 0
    assert min(base.training_origins(min(gains))) >= QUESTION["confirmation_origin"] + base.HORIZON
    base.write_json(decision, {"stamps": signed, "question": QUESTION, "retrospective_gains": gains})
    print("Frozen 100-tree store-day totals and 200-tree item shares", flush=True)


def confirm(archive, run, signed):
    decision = run / "decision.json"
    assert base.read_json(decision)["stamps"] == signed
    report = run / "confirmation.json"
    lock_file = run / "confirmation_lock.json"
    prediction_file = run / "confirmation_predictions.npz"
    if report.exists():
        raise ValueError("Confirmation already scored")
    origin = QUESTION["confirmation_origin"]
    data = base.Data(archive)
    assert list(data.dates(origin)) == QUESTION["confirmation_dates"]
    if lock_file.exists():
        lock = base.read_json(lock_file)
        assert lock["stamps"] == signed and lock["selection_sha256"] == base.digest(decision)
        assert lock["predictions_sha256"] == base.digest(prediction_file)
        with np.load(prediction_file) as saved:
            points = {arm: saved[arm] for arm in ("A", "mix")}
        timing = lock["timing"]
    else:
        prediction, timing = curve.forecast_checkpoints(weekday.fitting_view(data, origin), origin, [100, 200], 200)
        points = {"A": prediction["100"], "mix": daily_mix(prediction, data.stores)}
        checksum = save_predictions(prediction_file, points)
        base.write_json(lock_file, {"stamps": signed, "selection_sha256": base.digest(decision),
                                   "predictions_sha256": checksum, "timing": timing})
    scores, exclusions, _ = weekday.score(archive, data, origin, points)
    gain = scores["A"]["wrmsse"] - scores["mix"]["wrmsse"]
    out = {"origin": origin, "dates": data.dates(origin), "scores": scores, "gain": gain,
           "gain_by_level": {name: value - scores["mix"]["by_level"][name]
                             for name, value in scores["A"]["by_level"].items()},
           "promote": gain >= QUESTION["minimum_confirmation_gain"], "timing": timing,
           "excluded_undefined_scale": exclusions, "lock_sha256": base.digest(lock_file)}
    base.write_json(report, out)
    print(f"d{origin}: {scores['A']['wrmsse']:.8f} to {scores['mix']['wrmsse']:.8f}, gain {gain:+.8f}, "
          f"promote {out['promote']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "confirm"))
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "store-day-mix")
    parser.add_argument("--outputs", type=Path, required=True)
    args = parser.parse_args()
    run = args.out_dir
    run.mkdir(exist_ok=True, parents=True)
    signed = stamps(args.archive, args.workspace, args.outputs)
    if args.phase == "freeze":
        freeze(args.outputs, run, signed)
    else:
        confirm(args.archive, run, signed)


if __name__ == "__main__":
    main()
