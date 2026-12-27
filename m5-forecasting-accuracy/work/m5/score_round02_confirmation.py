"""Score frozen confirmation predictions when historical RMSSE is undefined."""

import argparse
from copy import copy
from pathlib import Path

import numpy as np

import run_experiment as first
import run_round02 as second


def scoring_support(data, origin):
    history = data.history[:origin]
    prices = data.prices(slice(origin - 28, origin))
    revenue = (history[-28:] * np.nan_to_num(prices)).sum(axis=0)
    metrics = copy(data.metrics)
    metrics.levels = []
    exceptions, retained_weights = [], []
    excluded_bottom = np.zeros(history.shape[1], dtype=bool)
    for index, (label, keys, aggregation) in enumerate(data.metrics.levels):
        sales = (aggregation @ history.T).T
        first_positive = (sales > 0).argmax(axis=0)
        transitions = np.count_nonzero(sales[1:] != sales[:-1], axis=0) - (first_positive > 0)
        active_revenue = aggregation @ revenue
        invalid = (active_revenue > 0) & (transitions == 0)
        retained = 1.0 - float(active_revenue[invalid].sum() / revenue.sum())
        retained_weights.append(retained)
        metrics.levels.append((label, keys[~invalid], aggregation[~invalid]))
        if index == len(data.metrics.levels) - 1:
            excluded_bottom = np.asarray(aggregation[invalid].sum(axis=0)).ravel() > 0
        for row in np.flatnonzero(invalid):
            exceptions.append({
                "level": label, "key": list(keys[row]), "first_positive_day": int(first_positive[row] + 1),
                "prior_28_revenue_weight": float(active_revenue[row] / revenue.sum()),
            })
    prepared, _ = metrics.prepare(history, prices)
    adjusted = [(label, aggregation, multiplier / retained)
                for (label, aggregation, multiplier), retained in zip(prepared, retained_weights, strict=True)]
    return adjusted, exceptions, excluded_bottom, retained_weights


def frozen_predictions(run, data, origin, candidate, development, fit_if_missing):
    forecast_path = run / "confirmation_predictions.npz"
    lock_path = run / "confirmation_lock.json"
    if not lock_path.exists() and not forecast_path.exists() and fit_if_missing:
        x, y, future = first.get_features(data, origin)
        baseline, _ = first.fit_arm(x, y, future, [slice(None)])
        del x, y, future
        changed, _ = second.fit_candidate(data, origin, candidate)
        np.savez_compressed(forecast_path, A=baseline, B=changed)
        first.write_json(lock_path, {
            "development_sha256": first.digest(development),
            "prediction_sha256": first.digest(forecast_path),
        })
    freeze = first.read_json(lock_path)
    assert freeze["development_sha256"] == first.digest(development)
    assert freeze["prediction_sha256"] == first.digest(forecast_path)
    with np.load(forecast_path) as predictions:
        return {arm: predictions[arm] for arm in ("A", "B")}


def score(run, archive, fit_if_missing):
    output = run / "ab_confirmation.json"
    if output.exists():
        raise ValueError("Confirmation already scored")
    candidate, _ = second.verify_candidate(run, archive)
    development = run / "ab_development.json"
    decision = first.read_json(development)
    assert decision["candidate_lock_sha256"] == first.digest(run / "candidate_lock.json")
    assert decision["prediction_sha256"] == first.digest(run / "candidate_predictions.npz")
    origin = second.PROTOCOL["confirmation_origin"]
    assert origin + second.HORIZON < min(second.PROTOCOL["development_origins"])
    data = first.Data(archive)
    predictions = frozen_predictions(run, data, origin, candidate["name"], development, fit_if_missing)
    prepared, exceptions, excluded, retained = scoring_support(data, origin)
    truth = data.history[origin:origin + second.HORIZON]
    frequency, weight, _ = second.group_state(data, origin)
    weight[excluded] = 0
    weight /= weight.sum()
    scores, groups = {}, {}
    for arm, prediction in predictions.items():
        scores[arm] = data.metrics.evaluate(prepared, truth, prediction)
        terms = second.bottom_contribution(prepared, truth, prediction)
        assert np.isclose(terms.sum(), scores[arm]["by_level"]["Store × item"])
        groups[arm] = {group: second.group_record(frequency == index, weight, terms, truth, prediction)
                       for index, group in enumerate(second.GROUPS)}
    gain = scores["A"]["wrmsse"] - scores["B"]["wrmsse"]
    passes = gain > second.PROTOCOL["selection"]["confirmation_requires_gain_above"]
    first.write_json(output, {
        "confirmation_lock_sha256": first.digest(run / "confirmation_lock.json"),
        "scoring_code_sha256": first.digest(Path(__file__)),
        "method": "Exclude positive-weight series with no post-activation history transitions only at their affected level. Divide retained level weights by their sum. Use the same support for both arms.",
        "excluded": exceptions,
        "retained_weight_by_level_before_renormalizing": dict(zip(scores["A"]["by_level"], retained, strict=True)),
        "result": {"origin": origin, "date": data.dates(origin), "scores": scores, "gain": gain, "groups": groups},
        "confirmation_gate_passed": passes,
        "promote_B": bool(passes and decision["development_gate_passed"]),
    })
    print(f"d_{origin}: {scores['A']['wrmsse']:.8f} A / {scores['B']['wrmsse']:.8f} B; gain {gain:+.8f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=second.HERE / "round02")
    parser.add_argument("--archive", type=Path, default=second.HERE / "data" / "m5.zip")
    parser.add_argument("--fit-if-missing", action="store_true")
    args = parser.parse_args()
    score(args.run_dir, args.archive, args.fit_if_missing)


if __name__ == "__main__":
    main()
