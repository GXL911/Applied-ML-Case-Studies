"""Directly predict the seven department shares at fixed forecast store-day volume."""

import argparse
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

import run_boosting_rounds as curve
import run_experiment as base
import run_store_day_mix as mix
from audit_store_day_shape import cached_windows
from run_bottleneck_audit import StoreDecomposition, score_context
from run_store_weekday_change import fitting_view
from run_tweedie_trial import save_predictions
from score_round02_confirmation import scoring_support


ROOT = Path(__file__).resolve().parent
QUESTION_FILE = ROOT / "department_share_question.json"
QUESTION = base.read_json(QUESTION_FILE)
HORIZON = base.HORIZON
DEV = QUESTION["primary_origins"] + QUESTION["stress_origins"]
DEPARTMENTS = 7
ARMS = ("baseline", "simple", "ridge")


def stamps(archive, workspace, outputs):
    receipt = outputs / "M5-store-day-mix-kaggle-result.json"
    official = base.read_json(receipt)
    assert official["submission"]["privateScore"] == "0.62908"
    assert base.digest(outputs / official["submission"]["fileName"]) == official["submission_sha256"]
    signed = mix.stamps(archive, workspace, outputs)
    assert base.read_json(workspace / "store-day-mix/decision.json")["stamps"] == signed
    audit = outputs / "M5-incumbent-signal-audit.json"
    assert base.read_json(audit)["receipt_sha256"] == base.digest(receipt)
    return {"baseline": signed, "receipt_sha256": base.digest(receipt), "audit_sha256": base.digest(audit),
            "code_sha256": base.digest(Path(__file__)), "protocol_sha256": base.digest(QUESTION_FILE),
            "methods_sha256": {name: base.digest(ROOT / name) for name in (
                "run_bottleneck_audit.py", "audit_store_day_shape.py", "score_round02_confirmation.py",
            )}}


def clr(quantities):
    logged = np.log(quantities + QUESTION["composition_pseudocount"])
    return logged - logged.mean(axis=-1, keepdims=True)


def trailing_features(observed, weekdays, anchor):
    blocks = observed[anchor-HORIZON:anchor].reshape(4, 7, observed.shape[1], DEPARTMENTS)
    recent = blocks.sum(axis=0)
    change = clr(blocks[2:].sum(axis=0)) - clr(blocks[:2].sum(axis=0))
    dow = weekdays[anchor:anchor + HORIZON]
    # A 28-day window uses each weekday four times in its own calendar order.
    slot = np.arange(HORIZON) % 7
    np.testing.assert_array_equal(weekdays[anchor-HORIZON:anchor], dow)
    categories = (dow[:, None] == np.arange(1, 8)).astype(np.float64)
    repeated = np.broadcast_to(categories[:, None, :], (HORIZON, observed.shape[1], 7))
    design = np.concatenate((repeated, clr(recent)[slot], change[slot]), axis=-1)
    raw_share = recent / recent.sum(axis=-1, keepdims=True)
    return design, raw_share[slot]


def fit_shares(observed, weekdays, origin):
    assert observed.shape[0] == origin and observed.shape[2] == DEPARTMENTS
    start = perf_counter()
    anchors = list(range(origin - QUESTION["historical_windows"]*HORIZON, origin, HORIZON))
    designs, responses, omitted = [], [], 0
    for anchor in anchors:
        assert anchor >= HORIZON and anchor + HORIZON <= origin
        design, _ = trailing_features(observed, weekdays, anchor)
        target = observed[anchor:anchor+HORIZON]
        valid = target.sum(axis=-1) > 0
        designs.append(design[valid])
        responses.append(clr(target[valid]))
        omitted += int((~valid).sum())
    x, y = np.concatenate(designs), np.concatenate(responses)
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-12] = 1
    standardized = (x-center)/scale
    intercept = y.mean(axis=0)
    penalty = QUESTION["ridge_penalty"] * np.eye(x.shape[1])
    coefficients = np.linalg.solve(standardized.T @ standardized + penalty, standardized.T @ (y-intercept))
    future, recent = trailing_features(observed, weekdays, origin)
    logit = (future-center)/scale @ coefficients + intercept
    positive = np.exp(logit - logit.max(axis=-1, keepdims=True))
    share = positive / positive.sum(axis=-1, keepdims=True)
    return share, recent, {"anchors": anchors, "training_store_days": len(y),
        "excluded_zero_store_days": omitted, "input_columns": x.shape[1], "fit_seconds": perf_counter() - start}


def candidates(data, origin, baseline):
    assert len(data.history) == origin
    hierarchy = StoreDecomposition(data.panel)
    _, keys, _ = data.metrics.levels[8]
    stores = len(data.stores)
    departments = sorted(set(keys.get_level_values(1)))
    assert len(departments) == DEPARTMENTS
    assert list(keys.get_level_values(1)) == departments * stores
    np.testing.assert_array_equal(hierarchy.department_store, np.repeat(np.arange(stores), DEPARTMENTS))
    observed = (hierarchy.by_store_department @ data.history.T).T.reshape(origin, stores, DEPARTMENTS)
    learned, recent, details = fit_shares(observed, data.calendar.wday.to_numpy(), origin)
    volume, original, item = hierarchy.components(baseline)
    weight = QUESTION["simple_share"]
    shares = {"simple": (1-weight)*original + weight*recent.reshape(HORIZON, -1),
              "ridge": learned.reshape(HORIZON, -1)}
    result = {"baseline": baseline}
    checks = {}
    for arm, shape in shares.items():
        np.testing.assert_allclose(shape.reshape(HORIZON, stores, DEPARTMENTS).sum(axis=2), 1,
                                   rtol=0, atol=1e-12)
        point = hierarchy.combine((volume, shape, item))
        mapped, _, proportions = hierarchy.components(point)
        np.testing.assert_allclose(mapped, volume, rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(proportions, item, rtol=1e-12, atol=1e-12)
        checks[arm] = float(np.max(np.abs(mapped-volume)))
        result[arm] = point
    details.update(max_store_day_total_change=checks)
    return result, details


def evaluate(archive, data, origin, points):
    if origin == 1913:
        prepared, error = score_context(archive, data, origin)
        exclusions = []
    else:
        prepared, exclusions, _, _ = scoring_support(data, origin)
        error = None
    truth = data.history[origin:origin+HORIZON]
    scores = {arm: data.metrics.evaluate(prepared, truth, points[arm]) for arm in ARMS}
    flat = {arm: row["wrmsse"] for arm, row in scores.items()}
    print(f"d{origin} {flat}", flush=True)
    return {"origin": origin, "dates": data.dates(origin), "scores": scores,
            "gain_vs_baseline": {arm: flat["baseline"] - flat[arm] for arm in ARMS[1:]},
            "ridge_gain_vs_simple": flat["simple"] - flat["ridge"], "excluded_undefined_scale": exclusions,
            "archived_weights_max_error": error}


def develop(archive, workspace, outputs, run, signed):
    destination = run / "development.json"
    if destination.exists():
        raise ValueError("Development already frozen")
    archive_data = base.Data(archive)
    control = base.read_json(outputs / "M5-incumbent-signal-audit.json")
    references = {row["origin"]: row["fixed_store_day_25_percent_recent_department_share_probe"]["scores"]["wrmsse"]
                  for row in control["windows"]}
    rows = []
    for origin, a, expected in cached_windows(workspace, outputs, archive_data):
        if origin not in DEV:
            continue
        points, details = candidates(fitting_view(archive_data, origin), origin, a)
        row = evaluate(archive, archive_data, origin, points)
        assert abs(row["scores"]["baseline"]["wrmsse"] - expected) < 1e-12
        assert abs(row["scores"]["simple"]["wrmsse"] - references[origin]) < 1e-12
        checksum = save_predictions(run / f"d_{origin}_predictions.npz", points)
        row.update(fit=details, predictions_sha256=checksum)
        rows.append(row)
    assert sorted(row["origin"] for row in rows) == sorted(DEV)
    primary = [row for row in rows if row["origin"] in QUESTION["primary_origins"]]
    stress = [row["gain_vs_baseline"]["ridge"] for row in rows if row["origin"] in QUESTION["stress_origins"]]
    gains = [row["gain_vs_baseline"]["ridge"] for row in primary]
    against_simple = mean(row["ridge_gain_vs_simple"] for row in primary)
    advance = (min(gains) > 0 and mean(gains) >= QUESTION["minimum_primary_mean_gain"]
               and against_simple > 0 and min(stress) >= -QUESTION["maximum_stress_loss"])
    base.write_json(destination, {"question": QUESTION, "stamps": signed, "windows": rows,
        "primary_mean_ridge_gain": mean(gains), "primary_mean_ridge_gain_vs_simple": against_simple,
        "worst_stress_gain": min(stress), "advance": advance})
    print(f"Primary average {mean(gains):+.8f}; versus simple {against_simple:+.8f}; advance {advance}", flush=True)


def confirm(archive, run, signed):
    selection_file = run / "development.json"
    selection = base.read_json(selection_file)
    assert selection["stamps"] == signed and selection["advance"]
    for row in selection["windows"]:
        assert row["predictions_sha256"] == base.digest(run / f"d_{row['origin']}_predictions.npz")
    report = run / "confirmation.json"
    if report.exists():
        raise ValueError("Confirmation already scored")
    origin = QUESTION["confirmation_origin"]
    data = base.Data(archive)
    assert list(data.dates(origin)) == QUESTION["confirmation_dates"]
    lock = run / "confirmation_lock.json"
    forecasts = run / "confirmation_predictions.npz"
    if lock.exists():
        locked = base.read_json(lock)
        assert locked["stamps"] == signed and locked["selection_sha256"] == base.digest(selection_file)
        assert locked["prediction_sha256"] == base.digest(forecasts)
        with np.load(forecasts) as saved:
            points = {arm: saved[arm] for arm in ARMS}
    else:
        visible = fitting_view(data, origin)
        checkpoints, timing = curve.forecast_checkpoints(visible, origin, [100, 200], 200)
        a = mix.daily_mix(checkpoints, visible.stores)
        points, fit = candidates(visible, origin, a)
        checksum = save_predictions(forecasts, points)
        locked = {"stamps": signed, "selection_sha256": base.digest(selection_file),
                  "prediction_sha256": checksum, "fit": fit, "baseline_timing": timing}
        base.write_json(lock, locked)
    result = evaluate(archive, data, origin, points)
    promote = (result["gain_vs_baseline"]["ridge"] >= QUESTION["minimum_confirmation_gain"]
               and result["ridge_gain_vs_simple"] > 0)
    result.update(promote=promote, lock_sha256=base.digest(lock), fit=locked["fit"])
    base.write_json(report, result)
    print(f"Promote {promote}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("develop", "confirm"))
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "department-share")
    parser.add_argument("--outputs", type=Path, required=True)
    args = parser.parse_args()
    run = args.out_dir
    run.mkdir(exist_ok=True, parents=True)
    signature = stamps(args.archive, args.workspace, args.outputs)
    if args.phase == "develop":
        develop(args.archive, args.workspace, args.outputs, run, signature)
    else:
        confirm(args.archive, run, signature)


if __name__ == "__main__":
    main()
