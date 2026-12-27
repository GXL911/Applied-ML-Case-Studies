"""Use long-history shares and limit the long-history contribution to daily totals."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

import run_experiment as base
import run_history_extension as extension
import run_store_day_mix as mix
import run_store_weekday_change as historical
from run_store_timing_diagnostic import adjust_store_totals
from run_tweedie_trial import save_predictions


ROOT = Path(__file__).resolve().parent
QUESTION_FILE = ROOT / "guarded_history_question.json"
Q = base.read_json(QUESTION_FILE)
ORIGINS = [*Q["primary_origins"], Q["stress_origin"], Q["reversal_origin"]]


def stamp(archive, workspace, outputs):
    earlier = workspace / "history-extension"
    holdout = base.read_json(earlier / "confirmation.json")
    lock = earlier / "confirmation_lock.json"
    inside = extension.stamp(archive, workspace, outputs)
    assert base.read_json(lock)["stamps"] == inside and holdout["lock_sha256"] == base.digest(lock)
    assert not holdout["promote"]
    return {"prior": inside, "prior_confirmation_sha256": base.digest(earlier / "confirmation.json"),
            "code_sha256": base.digest(Path(__file__)), "question_sha256": base.digest(QUESTION_FILE)}


def guarded(old, new, stores):
    weight = Q["new_day_volume_weight"]
    return adjust_store_totals(new, (1-weight)*old+weight*new, stores, width=1)


def evaluate(archive, data, origin, old, new):
    predictions = {"A": old, "B": guarded(old, new, data.stores)}
    return extension.assess(archive, data, origin, predictions), predictions


def develop(archive, workspace, run, signed):
    file = run / "decision.json"
    if file.exists():
        raise ValueError("Development already frozen")
    previous = workspace / "history-extension"
    data = base.Data(archive)
    rows = []
    for origin in ORIGINS:
        if origin == Q["reversal_origin"]:
            evidence = base.read_json(previous / "confirmation_lock.json")
            forecast = previous / "confirmation_predictions.npz"
        else:
            evidence = base.read_json(previous / f"d_{origin}.json")
            forecast = previous / f"d_{origin}_predictions.npz"
        assert evidence["stamps"] == signed["prior"] and evidence["predictions_sha256"] == base.digest(forecast)
        with np.load(forecast) as saved:
            row, point = evaluate(archive, data, origin, saved["A"], saved["B"])
        row["predictions_sha256"] = save_predictions(run / f"d_{origin}_predictions.npz", point)
        rows.append(row)
    gains = {row["origin"]: row["gain"]["B"] for row in rows}
    primary = [gains[origin] for origin in Q["primary_origins"]]
    qualifies = (min(primary) > 0 and mean(primary) >= Q["minimum_primary_mean_gain"]
                 and gains[Q["stress_origin"]] >= -Q["maximum_stress_loss"]
                 and gains[Q["reversal_origin"]] >= Q["minimum_reversal_gain"])
    base.write_json(file, {"question": Q, "stamps": signed, "windows": rows,
                           "primary_mean_gain": mean(primary), "advance": qualifies})
    print(f"Primary {mean(primary):+.8f}; next {qualifies}", flush=True)


def confirm(archive, run, signed):
    decision_file = run / "decision.json"
    rule = base.read_json(decision_file)
    assert rule["advance"] and rule["stamps"] == signed
    for row in rule["windows"]:
        assert row["predictions_sha256"] == base.digest(run / f"d_{row['origin']}_predictions.npz")
    origin = Q["confirmation_origin"]
    assert max(ORIGINS) + base.HORIZON <= origin
    report = run / "confirmation.json"
    if report.exists():
        raise ValueError("Confirmation already scored")
    data = base.Data(archive)
    assert list(data.dates(origin)) == Q["confirmation_dates"]
    visible = historical.fitting_view(data, origin)
    old, old_timing = extension.fit_span(visible, origin, 6)
    new, new_timing = extension.fit_span(visible, origin, 13)
    a, b = mix.daily_mix(old, data.stores), mix.daily_mix(new, data.stores)
    point = {"A": a, "B": guarded(a, b, data.stores)}
    path = run / "confirmation_predictions.npz"
    lock_file = run / "confirmation_lock.json"
    base.write_json(lock_file, {"stamps": signed, "selection_sha256": base.digest(decision_file),
        "predictions_sha256": save_predictions(path, point), "timing": {"6": old_timing, "13": new_timing}})
    row = extension.assess(archive, data, origin, point)
    promote = row["gain"]["B"] >= Q["minimum_confirmation_gain"]
    base.write_json(report, {**row, "promote": promote, "lock_sha256": base.digest(lock_file)})
    print(f"Promote {promote}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("develop", "confirm"))
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "guarded-history")
    parser.add_argument("--outputs", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    signed = stamp(args.archive, args.workspace, args.outputs)
    if args.phase == "develop":
        develop(args.archive, args.workspace, args.out_dir, signed)
    else:
        confirm(args.archive, args.out_dir, signed)


if __name__ == "__main__":
    main()
