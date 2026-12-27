import sys
from pathlib import Path
from statistics import mean
import numpy as np

sys.path.insert(0, str(Path("work/m5").resolve()))
import run_department_volume_shares as model
import run_experiment as base
import run_independent_store_volume as upper
import run_store_closure_guard as closure
import run_target_relative_lags as reference
from run_bottleneck_audit import StoreDecomposition
from run_store_timing_diagnostic import adjust_store_totals
from run_store_weekday_change import fitting_view

outputs = Path("outputs")
archive = model.ROOT / "data/m5.zip"
signed = model.stamp(archive, outputs)
selection = base.read_json(outputs / "M5-department-volume-shares-results.json")
assert selection["stamps"] == signed and selection["selected"] == "share_50"
origins = (1213, 1577, 1605, 1675)
before_snapshots = upper.Q["training_snapshots"]
candidate_snapshots = 26
data = base.Data(archive)
hierarchy = StoreDecomposition(data.panel)
rows = []
for origin in origins:
    visible = fitting_view(data, origin)
    old_department = model.fit_department_volumes(visible, origin, hierarchy)
    volume_baseline, _ = model.baseline_for_window(visible, origin, old_department, hierarchy, signed, outputs)
    targets = closure.closure_targets(visible, origin)
    assert not targets
    current = model.allocate(volume_baseline, old_department, hierarchy, model.WEIGHTS["share_50"], [])
    bottom, _, _ = reference.archived_baseline(origin, signed["upstream"]["incumbent"])
    try:
        upper.Q["training_snapshots"] = candidate_snapshots
        new_department = model.fit_department_volumes(visible, origin, hierarchy)
    finally:
        upper.Q["training_snapshots"] = before_snapshots
    new_totals = model.upper_store_totals(new_department, hierarchy, data.stores)
    day_candidate = upper.blend(bottom, new_totals, data.stores)
    day_shape = adjust_store_totals(day_candidate, current, data.stores, width=7)
    changed = adjust_store_totals(current, day_shape, data.stores, width=1)
    current_week = (hierarchy.by_store @ current.T).T.reshape(4, 7, -1).sum(axis=1)
    changed_week = (hierarchy.by_store @ changed.T).T.reshape(4, 7, -1).sum(axis=1)
    np.testing.assert_allclose(current_week, changed_week, rtol=1e-12, atol=1e-9)
    case = model.history.assess(archive, data, origin, {"A": current, "B": changed})
    expected = next(row["scores"]["share_50"]["wrmsse"] for row in selection["windows"] if row["origin"] == origin)
    assert abs(expected - case["scores"]["A"]["wrmsse"]) < 1e-12
    rows.append(case)
base.write_json(outputs / "M5-two-year-upper-timing-probe.json", {
    "scope": "Exploratory historical screen. Stores' seven-day totals and within-day product shares are fixed.",
    "upper_model_training_snapshots": {"A": before_snapshots, "B": candidate_snapshots},
    "baseline_decision_sha256": base.digest(outputs / "M5-department-volume-shares-results.json"),
    "windows": rows, "mean_gain": mean(row["gain"]["B"] for row in rows),
})
