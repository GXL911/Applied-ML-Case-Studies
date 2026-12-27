"""Assess the incremental value of recursive item shares at fixed store totals."""

import argparse
from pathlib import Path

import numpy as np

import run_experiment as base
import run_round03 as recursive
import run_round04 as seasonal
from score_round02_confirmation import scoring_support


ROOT = Path(__file__).resolve().parent
QUESTION_FILE = ROOT / "store_allocation_question.json"
QUESTION = base.read_json(QUESTION_FILE)
HORIZON = base.HORIZON


def store_blend(a, b, stores):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Forecast arrays must be finite and aligned")
    if (a < 0).any() or (b < 0).any():
        raise ValueError("Forecast quantities must be non-negative")
    fraction = QUESTION["recursive_share"]
    blended = a.copy()
    maximum_delta, empty_store_days = 0.0, 0
    for columns in stores:
        original, alternate = a[:, columns], b[:, columns]
        original_totals = original.sum(axis=1, keepdims=True)
        alternate_totals = alternate.sum(axis=1, keepdims=True)
        # When R supplies no positive total, keep the baseline item quantities.
        normalized = np.divide(alternate * original_totals, alternate_totals,
                               out=original.copy(), where=alternate_totals > 0)
        blended[:, columns] = (1 - fraction) * original + fraction * normalized
        observed = blended[:, columns].sum(axis=1, keepdims=True)
        np.testing.assert_allclose(observed, original_totals, rtol=1e-12, atol=1e-9)
        maximum_delta = max(maximum_delta, float(np.abs(observed - original_totals).max()))
        empty_store_days += int((alternate_totals == 0).sum())
    return blended, {"max_absolute_store_day_total_change": maximum_delta,
                     "store_days_with_zero_recursive_total": empty_store_days}


def inspect_sources(archive, workspace, baseline):
    r3 = workspace / "round03"
    r4 = workspace / "round04"
    direct = base.read_json(r4 / "development.json")
    recursion = base.read_json(r3 / "development.json")
    r3_confirm = base.read_json(r3 / "confirmation.json")
    r3_prediction_lock = base.read_json(r3 / "confirmation_prediction_lock.json")
    submission = base.read_json(baseline / "manifest.json")
    assert base.digest(baseline / "submission.csv") == submission["submission_sha256"]
    assert submission["program_sha256"]["run_round04.py"] == base.digest(ROOT / "run_round04.py")
    assert r3_confirm["prediction_lock_sha256"] == base.digest(r3 / "confirmation_prediction_lock.json")
    assert r3_prediction_lock["development_sha256"] == base.digest(r3 / "development.json")
    assert r3_confirm["result"]["origin"] == QUESTION["stress_origin"]
    assert r3_confirm["selected"] == "A+R" and recursive.PROTOCOL["recipes"]["A+R"] == (
        "Equal arithmetic mean of A and R point predictions."
    )
    model = base.environment(archive)
    assert direct["source_signature"]["round01_environment"] == recursion["source_hashes"]["round01_environment"] == model
    assert direct["source_signature"]["round04_code_sha256"] == base.digest(ROOT / "run_round04.py")
    assert recursion["source_hashes"]["round03_code_sha256"] == base.digest(ROOT / "run_round03.py")
    assert base.read_json(r4 / "confirmation.json")["promote"] and direct["selected"] == "seasonal"
    hashes = {
        "r4_development_predictions": base.digest(r4 / "development_predictions.npz"),
        "r3_development_predictions": base.digest(r3 / "development_predictions.npz"),
        "r3_confirmation_predictions": base.digest(r3 / "confirmation_predictions.npz"),
    }
    assert hashes["r4_development_predictions"] == direct["predictions_sha256"]
    assert hashes["r3_development_predictions"] == recursion["development_prediction_sha256"]
    assert hashes["r3_confirmation_predictions"] == r3_prediction_lock["prediction_sha256"]
    return direct, {
        "round01_environment": model, "question_sha256": base.digest(QUESTION_FILE),
        "code_sha256": base.digest(Path(__file__)), "submission_sha256": submission["submission_sha256"],
        "round04_development_sha256": base.digest(r4 / "development.json"),
        "scoring_code_sha256": base.digest(ROOT / "score_round02_confirmation.py"),
        "prediction_sources": hashes,
    }


def paired_gain(scores):
    return scores["A"]["wrmsse"] - scores["fixed_total"]["wrmsse"]


def develop(archive, workspace, baseline, output):
    report = output / "development.json"
    if report.exists():
        raise ValueError("Use a fresh result directory")
    direct, sources = inspect_sources(archive, workspace, baseline)
    data = base.Data(archive)
    assert data.dates(QUESTION["confirmation_origin"]) == tuple(QUESTION["confirmation_dates"])
    results, all_predictions = [], {}
    with (np.load(workspace / "round04/development_predictions.npz") as a_dev,
          np.load(workspace / "round03/development_predictions.npz") as r_dev,
          np.load(workspace / "round03/confirmation_predictions.npz") as r_stress):
        for origin, reference in zip(QUESTION["development_origins"], direct["windows"], strict=True):
            assert origin == reference["origin"]
            a = a_dev[f"d_{origin}_seasonal"]
            if origin == QUESTION["stress_origin"]:
                r = 2 * r_stress["A+R"] - r_stress["A"]
                source = "Reconstructed from the round-three frozen equal blend and its direct component."
            else:
                r = r_dev[f"d_{origin}_R"]
                source = "Saved round-three recursive prediction."
            result, structural = store_blend(a, r, data.stores)
            window = seasonal.score(archive, data, origin, {"A": a, "fixed_total": result})
            w = window["scores"]
            assert abs(w["A"]["wrmsse"] - reference["scores"]["seasonal"]["wrmsse"]) < 1e-10
            for level in ("Total", "State", "Store"):
                assert abs(w["A"]["by_level"][level] - w["fixed_total"]["by_level"][level]) < 1e-10
            window.update({"gain": paired_gain(w), "structural_checks": structural, "recursive_source": source})
            results.append(window)
            all_predictions[f"d_{origin}_fixed_total"] = result
            print(f"d_{origin}: {w['A']['wrmsse']:.8f} baseline, {w['fixed_total']['wrmsse']:.8f} blend; "
                  f"bottom gain {w['A']['by_level'][QUESTION['target_layer']] - w['fixed_total']['by_level'][QUESTION['target_layer']]:+.8f}",
                  flush=True)
    gains = [window["gain"] for window in results]
    mean, wins = float(np.mean(gains)), sum(gain > 0 for gain in gains)
    stress_gain = next(w["gain"] for w in results if w["origin"] == QUESTION["stress_origin"])
    selected = (mean >= QUESTION["minimum_mean_gain"] and wins >= QUESTION["minimum_window_wins"]
                and stress_gain >= -QUESTION["maximum_stress_loss"])
    saved = output / "development_predictions.npz"
    np.savez_compressed(saved, **all_predictions)
    base.write_json(report, {
        "sources": sources, "windows": results, "development_predictions_sha256": base.digest(saved),
        "mean_gain": mean, "winning_windows": wins, "stress_gain": stress_gain, "eligible": selected,
    })
    print(f"Mean paired gain: {mean:+.8f}; {wins}/4 wins; eligible: {selected}", flush=True)


def confirm(archive, workspace, baseline, output):
    result_path = output / "confirmation.json"
    if result_path.exists():
        raise ValueError("Confirmation already recorded")
    _, sources = inspect_sources(archive, workspace, baseline)
    dev_path = output / "development.json"
    dev = base.read_json(dev_path)
    assert dev["sources"] == sources
    assert dev["development_predictions_sha256"] == base.digest(output / "development_predictions.npz")
    if not dev["eligible"]:
        base.write_json(result_path, {"status": "no_eligible_candidate", "promote": False,
                                     "development_sha256": base.digest(dev_path)})
        return
    data = base.Data(archive)
    origin = QUESTION["confirmation_origin"]
    a, _ = seasonal.fit_seasonal(data, origin)
    x, y, fixed = base.get_features(data, origin)
    r, _, _, _ = recursive.fit_recursive(data, origin, x, y, fixed)
    del x, y, fixed
    prediction, checks = store_blend(a, r, data.stores)
    saved = output / "confirmation_predictions.npz"
    np.savez_compressed(saved, A=a, fixed_total=prediction)
    lock = output / "confirmation_lock.json"
    base.write_json(lock, {"development_sha256": base.digest(dev_path), "predictions_sha256": base.digest(saved)})
    prepared, exclusions, _, _ = scoring_support(data, origin)
    truth = data.history[origin:origin + HORIZON]
    scores = {name: data.metrics.evaluate(prepared, truth, p) for name, p in (("A", a), ("fixed_total", prediction))}
    gain = paired_gain(scores)
    base.write_json(result_path, {
        "status": "scored", "origin": origin, "dates": data.dates(origin), "scores": scores,
        "gain": gain, "promote": gain > QUESTION["minimum_confirmation_gain_exclusive"],
        "prediction_lock_sha256": base.digest(lock), "scoring_exclusions": exclusions, "structural_checks": checks,
    })
    print(f"Confirmation gain: {gain:+.8f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("develop", "confirm"))
    parser.add_argument("--archive", type=Path, default=ROOT / "data/m5.zip")
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--baseline", type=Path, default=ROOT / "submission-a")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "store-allocation")
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    phases = {"develop": develop, "confirm": confirm}
    phases[args.phase](args.archive, args.workspace, args.baseline, args.out_dir)


if __name__ == "__main__":
    main()
