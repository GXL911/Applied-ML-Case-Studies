"""Apply the confirmed department allocation to the frozen local submission."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import run_department_volume_shares as trial
import run_experiment as base
import run_store_closure_guard as closure
import run_submission as kaggle
from run_bottleneck_audit import StoreDecomposition
from run_winner_gap import load_prediction


ROOT = Path(__file__).resolve().parent
NAME = "M5-department-volume-shares-submission"


def build(archive, outputs):
    decision = outputs / "M5-department-volume-shares-results.json"
    confirmation = outputs / "M5-department-volume-shares-confirmation.json"
    selected = base.read_json(decision)
    confirmed = base.read_json(confirmation)
    run = ROOT / "department-volume-shares"
    lock_path = run / "confirmation_lock.json"
    lock = base.read_json(lock_path)
    arm = selected["selected"]
    assert selected["stamps"] == trial.stamp(ROOT / "data/m5.zip", outputs)
    assert confirmed["promote"] and confirmed["arm"] == arm and arm in trial.WEIGHTS
    assert confirmed["lock_sha256"] == base.digest(lock_path) and lock["selection_sha256"] == base.digest(decision)
    assert lock["predictions_sha256"] == base.digest(run / "confirmation_predictions.npz")

    previous = base.read_json(outputs / "M5-store-closure-guard-submission-manifest.json")
    archive_hash = base.digest(archive)
    assert previous["archive_sha256"] == archive_hash
    blocks, template, hashes = kaggle.load_inputs(archive)
    assert hashes == previous["archive_member_sha256"]
    source = outputs / previous["file_name"]
    assert base.digest(source) == previous["submission_sha256"]
    frozen = pd.read_csv(source)
    csv, manifest = outputs / f"{NAME}.csv", outputs / f"{NAME}-manifest.json"
    if csv.exists() or manifest.exists():
        raise ValueError("Candidate already built")

    frames, checks = [], []
    for (name, origin), (block, data, ids) in zip(kaggle.BLOCKS, blocks, strict=True):
        assert block == name and data.history.shape == (origin, len(ids)) and not data.history.flags.writeable
        hierarchy = StoreDecomposition(data.panel)
        incumbent = load_prediction(frozen, ids)
        department = trial.fit_department_volumes(data, origin, hierarchy)
        leads = list(closure.closure_targets(data, origin))
        candidate = trial.allocate(incumbent, department, hierarchy, trial.WEIGHTS[arm], leads)
        assert not np.array_equal(candidate, incumbent)
        frames.append(pd.DataFrame(candidate.T, index=ids, columns=kaggle.FORECAST_COLUMNS))
        checks.append((name, origin, data.dates(origin), ids, hierarchy.by_store, (hierarchy.by_store @ incumbent.T).T))
    combined = pd.concat(frames, verify_integrity=True)
    assert set(combined.index) == set(template)
    ordered = combined.reindex(template)
    ordered.index.name = "id"
    temporary = csv.with_suffix(".tmp")
    ordered.to_csv(temporary, float_format="%.10f", lineterminator="\n", encoding="utf-8")
    checked = pd.read_csv(temporary)
    assert checked.shape == (60_980, 29) and checked.columns.tolist() == ["id", *kaggle.FORECAST_COLUMNS]
    assert checked["id"].tolist() == template.tolist()
    values = checked[kaggle.FORECAST_COLUMNS].to_numpy()
    assert np.isfinite(values).all() and (values >= 0).all()
    np.testing.assert_allclose(values, ordered.to_numpy(), rtol=0, atol=5.1e-11)
    details = {}
    for name, origin, dates, ids, by_store, original_totals in checks:
        after = (by_store @ load_prediction(checked, ids).T).T
        error = float(np.max(np.abs(after - original_totals)))
        assert error <= 2e-7
        details[name] = {"sales_cutoff": f"d_{origin}", "forecast_dates": dates,
                         "max_store_day_total_rounding_error": error}
    temporary.replace(csv)
    base.write_json(manifest, {"file_name": csv.name, "shape": list(checked.shape), "archive_sha256": archive_hash,
        "archive_member_sha256": hashes, "baseline_csv_sha256": previous["submission_sha256"],
        "rule": arm, "weight": trial.WEIGHTS[arm], "template_order_match": True, "blocks": details,
        "decision_sha256": base.digest(decision), "confirmation_sha256": base.digest(confirmation),
        "builder_sha256": base.digest(Path(__file__)), "submission_sha256": base.digest(csv)})
    print(f"Saved {csv}; SHA-256 {base.digest(csv)}; {details}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "official/m5-forecasting-accuracy.zip")
    parser.add_argument("--outputs", type=Path, required=True)
    args = parser.parse_args()
    build(args.archive, args.outputs)


if __name__ == "__main__":
    main()
