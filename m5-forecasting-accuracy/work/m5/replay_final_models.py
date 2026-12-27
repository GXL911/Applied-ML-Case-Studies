"""Replay the submitted M5 model and its history/volume comparisons from Kaggle data."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

import run_bottom_history_ab as history_ab
import run_department_volume_shares as allocation
import run_experiment as base
import run_history_extension as history
import run_independent_store_volume as upper
import run_store_closure_guard as closure
import run_store_day_mix as mix
import run_submission as kaggle
from run_bottleneck_audit import StoreDecomposition
from run_store_timing_diagnostic import adjust_store_totals
from run_winner_gap import load_prediction


FILENAMES = {"incumbent": "M5-department-volume-shares-submission.csv",
             "volume_25": "M5-store-closure-guard-submission.csv",
             "history_728_full": "M5-bottom-history-728-full-submission.csv",
             "history_728_totals": "M5-bottom-history-728-totals-submission.csv"}


def csv_precision(point):
    buffer = StringIO()
    pd.DataFrame(point.T).to_csv(buffer, index=False, float_format="%.10f")
    buffer.seek(0)
    return pd.read_csv(buffer).to_numpy(dtype=np.float64).T


def forecast_block(archive, index, variants, incumbent_csv):
    blocks, _, members = kaggle.load_inputs(archive)
    block, data, ids = blocks[index]
    name, origin = kaggle.BLOCKS[index]
    assert block == name and data.history.shape == (origin, len(ids)) and not data.history.flags.writeable
    hierarchy = StoreDecomposition(data.panel)
    department = allocation.fit_department_volumes(data, origin, hierarchy)
    totals = allocation.upper_store_totals(department, hierarchy, data.stores)
    targets = closure.closure_targets(data, origin)
    details = {"sales_cutoff": f"d_{origin}", "forecast_dates": data.dates(origin), "closure_leads": list(targets)}
    point = {}
    if incumbent_csv is not None:
        incumbent = load_prediction(pd.read_csv(incumbent_csv), ids)
    else:
        old, details["history_364"] = history.fit_span(data, origin, 13)
        raw = csv_precision(mix.daily_mix(old, data.stores))
        volume = closure.apply_guard(upper.blend(raw, totals, data.stores), data.stores, targets)
        point["volume_25"] = csv_precision(volume)
        incumbent = allocation.allocate(point["volume_25"], department, hierarchy, 0.50, list(targets))
    point["incumbent"] = incumbent
    if any(arm.startswith("history_728") for arm in variants):
        new, details["history_728"] = history_ab.fit_extended(data, origin)
        full = history_ab.apply_incumbent_upper(data, origin, mix.daily_mix(new, data.stores), hierarchy, department, targets)
        point["history_728_full"] = full
        point["history_728_totals"] = adjust_store_totals(incumbent, full, data.stores, width=1)
    frames = {}
    for arm in variants:
        values = point[arm]
        assert values.shape == (28, len(ids)) and np.isfinite(values).all() and (values >= 0).all()
        frames[arm] = pd.DataFrame(values.T, index=ids, columns=kaggle.FORECAST_COLUMNS)
    print(f"{block} through d{origin}: completed {', '.join(variants)}", flush=True)
    return block, frames, details, members


def build(archive, outputs, variants, incumbent_csv=None, incumbent_sha256=None, workers=2):
    if incumbent_csv is not None:
        if "volume_25" in variants or not incumbent_sha256 or base.digest(incumbent_csv) != incumbent_sha256:
            raise ValueError("A frozen incumbent requires its SHA-256 and cannot replay the volume-only stage")
    outputs.mkdir(parents=True, exist_ok=True)
    for arm in variants:
        if (outputs / FILENAMES[arm]).exists():
            raise ValueError(f"Output already exists: {FILENAMES[arm]}")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(forecast_block, archive, i, variants, incumbent_csv) for i in range(len(kaggle.BLOCKS))]
        blocks = [job.result() for job in jobs]
    with ZipFile(archive) as bundle, bundle.open("sample_submission.csv") as source:
        template = pd.read_csv(source, usecols=["id"])["id"]
    assert blocks[0][3] == blocks[1][3]
    pointers = {}
    for arm in variants:
        csv = outputs / FILENAMES[arm]
        frame = pd.concat([product[arm] for _, product, _, _ in blocks], verify_integrity=True)
        assert set(frame.index) == set(template)
        ordered = frame.reindex(template)
        ordered.index.name = "id"
        temporary = csv.with_suffix(".tmp")
        ordered.to_csv(temporary, float_format="%.10f", lineterminator="\n", encoding="utf-8")
        checked = pd.read_csv(temporary)
        assert checked.shape == (60_980, 29) and checked["id"].tolist() == template.tolist()
        assert checked.columns.tolist() == ["id", *kaggle.FORECAST_COLUMNS]
        np.testing.assert_allclose(checked.iloc[:, 1:].to_numpy(), ordered.to_numpy(), rtol=0, atol=5.1e-11)
        temporary.replace(csv)
        pointers[arm] = {"file_name": csv.name, "sha256": base.digest(csv), "shape": list(checked.shape)}
        print(f"{csv.name} {pointers[arm]['sha256']}", flush=True)
    base.write_json(outputs / "final-model-replay-manifest.json", {
        "archive_sha256": base.digest(archive), "members": blocks[0][3], "incumbent_csv_sha256": incumbent_sha256,
        "builder_sha256": base.digest(Path(__file__)), "variants": pointers,
        "blocks": {block: details for block, _, details, _ in blocks}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=FILENAMES, default=["incumbent"])
    parser.add_argument("--incumbent-csv", type=Path)
    parser.add_argument("--incumbent-sha256")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    build(args.archive, args.outputs, tuple(dict.fromkeys(args.variants)),
          args.incumbent_csv, args.incumbent_sha256, args.workers)


if __name__ == "__main__":
    main()
