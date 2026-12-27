"""Cache fixed-origin 100-tree forecasts as ten daily store totals."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

import run_boosting_rounds as curve
import run_experiment as base
from run_store_day_profiles import aggregates
from run_store_weekday_change import fitting_view
from run_tweedie_trial import save_predictions


ROOT = Path(__file__).resolve().parent
QUESTION_FILE = ROOT / "network_residual_question.json"
QUESTION = base.read_json(QUESTION_FILE)
HORIZON = base.HORIZON
DEVELOPMENT = [*QUESTION["primary_origins"], QUESTION["stress_origin"]]


def anchors(origin):
    return list(range(origin - QUESTION["calibration_windows"] * HORIZON, origin, HORIZON))


def signature(archive, workspace, outputs):
    return {"round_one": curve.stamp(archive, workspace, outputs), "code_sha256": base.digest(Path(__file__)),
            "question_sha256": base.digest(QUESTION_FILE)}


def stored_forecast(workspace, origin, signed):
    if origin in (1549, 1577):
        values, _, checksum = curve.reference(workspace, origin, signed["round_one"])
        return values, checksum
    if origin in (1185, 1521):
        directory = workspace / "tweedie"
        row = base.read_json(directory / f"d_{origin}.json")
        assert row["stamps"]["environment"] == signed["round_one"]["upstream"]["round_one_environment"]
        assert row["assessment"]["origin"] == origin
        file = directory / f"d_{origin}_predictions.npz"
        assert row["predictions_sha256"] == base.digest(file)
        with np.load(file) as saved:
            return saved["A"], row["predictions_sha256"]
    return None, None


def load_totals(run, origin, signed):
    report = base.read_json(run / f"anchor_{origin}.json")
    path = run / f"anchor_{origin}_store_totals.npz"
    assert report["stamps"] == signed and report["store_totals_sha256"] == base.digest(path)
    with np.load(path) as saved:
        totals = saved["totals"]
    assert totals.shape == (HORIZON, 10) and np.isfinite(totals).all() and (totals > 0).all()
    return totals, report


def generate(archive, workspace, run, opens, signed):
    data = base.Data(archive)
    for origin in opens:
        path = run / f"anchor_{origin}.json"
        if path.exists():
            load_totals(run, origin, signed)
            continue
        start = perf_counter()
        values, checksum = stored_forecast(workspace, origin, signed)
        timing = None
        if values is None:
            visible = fitting_view(data, origin)
            values, timing = base.fit_arm(*base.get_features(visible, origin), [slice(None)])
        assert values.shape == (HORIZON, len(data.panel))
        totals = aggregates(values, data.stores)
        assert np.isfinite(totals).all() and (totals > 0).all()
        totals_sha = save_predictions(run / f"anchor_{origin}_store_totals.npz", {"totals": totals})
        base.write_json(path, {"origin": origin, "training_origins": base.training_origins(origin),
            "stamps": signed, "timing": timing, "prior_forecast_sha256": checksum,
            "store_totals_sha256": totals_sha})
        print(f"Anchor d{origin}: {'verified cached' if checksum else 'trained 100 trees'}, "
              f"{perf_counter() - start:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("origins", type=int, nargs="+")
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "network-residual")
    parser.add_argument("--outputs", type=Path, required=True)
    args = parser.parse_args()
    run = args.out_dir
    run.mkdir(exist_ok=True, parents=True)
    dev = set().union(*(anchors(origin) for origin in DEVELOPMENT))
    requested = set(args.origins)
    if requested - dev:
        decision = base.read_json(run / "development.json")
        assert decision["advance"] and decision["question"] == QUESTION
        dev.update(anchors(QUESTION["confirmation_origin"]))
    assert requested <= dev and len(requested) == len(args.origins)
    generate(args.archive, args.workspace, run, args.origins, signature(args.archive, args.workspace, args.outputs))


if __name__ == "__main__":
    main()
