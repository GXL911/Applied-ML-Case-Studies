"""Build a two-block M5 submission from the original Kaggle download."""

import argparse
import hashlib
import platform
from copy import copy
from pathlib import Path
from zipfile import ZipFile

import lightgbm
import numpy as np
import pandas as pd
import scipy

import run_experiment as base
from run_round04 import fit_seasonal


ROOT = Path(__file__).resolve().parent
MEMBERS = (
    "calendar.csv",
    "sell_prices.csv",
    "sales_train_validation.csv",
    "sales_train_evaluation.csv",
    "sample_submission.csv",
)
BLOCKS = (("validation", 1913), ("evaluation", 1941))
FORECAST_COLUMNS = [f"F{step}" for step in range(1, 29)]


def assert_ids(panel, identifiers, block):
    expected = panel["item_id"] + "_" + panel["store_id"] + "_" + block
    if identifiers.tolist() != expected.tolist() or not identifiers.is_unique:
        raise ValueError(f"Unexpected training IDs for {block}")
    return expected


def load_inputs(archive):
    with ZipFile(archive) as bundle:
        if sorted(bundle.namelist()) != sorted(MEMBERS):
            raise ValueError("Expected the five files in the original Kaggle competition download")
        with bundle.open("calendar.csv") as source:
            calendar_days = pd.read_csv(source, usecols=["d"])["d"].tolist()
        assert calendar_days == [f"d_{d}" for d in range(1, 1970)]
        digests = {}
        for name in MEMBERS:
            with bundle.open(name) as source:
                digests[name] = hashlib.file_digest(source, "sha256").hexdigest()
        with bundle.open("sample_submission.csv") as source:
            sample = pd.read_csv(source)
        with bundle.open("sales_train_evaluation.csv") as source:
            eval_ids = pd.read_csv(source, usecols=["id"])["id"]
        with bundle.open("sales_train_validation.csv") as source:
            days = [f"d_{day}" for day in range(1, 1914)]
            public = pd.read_csv(source, dtype=dict.fromkeys(days, np.int32))
        assert [column for column in public.columns if column.startswith("d_")] == days
    evaluation_data = base.Data(archive)
    assert evaluation_data.history.shape == (1941, 30_490)
    pd.testing.assert_frame_equal(public[base.ITEM_KEYS], evaluation_data.panel)
    validation_ids = assert_ids(public, public["id"], "validation")
    evaluation_ids = assert_ids(evaluation_data.panel, eval_ids, "evaluation")
    validation_data = copy(evaluation_data)
    validation_data.history = np.ascontiguousarray(public[days].to_numpy().T)
    assert validation_data.history.shape == (1913, 30_490)
    validation_data.history.setflags(write=False)
    evaluation_data.history.setflags(write=False)
    if (sample.columns.tolist() != ["id", *FORECAST_COLUMNS] or len(sample) != 60_980
            or not sample["id"].is_unique):
        raise ValueError("Unexpected original submission template")
    return (("validation", validation_data, validation_ids),
            ("evaluation", evaluation_data, evaluation_ids)), sample["id"], digests


def build(archive, output):
    destination = output / "submission.csv"
    manifest = output / "manifest.json"
    if destination.exists() or manifest.exists():
        raise ValueError("Choose a fresh output location")
    block_data, template_ids, digests = load_inputs(archive)
    predicted = []
    blocks = {}
    for ((block, origin), (name, data, ids)) in zip(BLOCKS, block_data, strict=True):
        assert block == name and data.history.shape == (origin, len(ids))
        point, training = fit_seasonal(data, origin)
        assert point.shape == (28, len(ids)) and np.isfinite(point).all() and (point >= 0).all()
        predicted.append(pd.DataFrame(point.T, index=ids, columns=FORECAST_COLUMNS))
        blocks[block] = {
            "source": f"sales_train_{block}.csv",
            "last_observed_sales_day": f"d_{origin}",
            "forecast_day_range": [f"d_{origin + 1}", f"d_{origin + 28}"],
            "forecast_dates": data.dates(origin),
            "training_origins": training["origins"],
            "training_rows": training["training_rows"],
            "training_times": training["timing"],
            "rows": len(ids),
        }
        print(f"{block}: {len(ids):,} rows from d_{origin}, trained in "
              f"{training['timing']['fit_seconds']:.1f}s", flush=True)
    combined = pd.concat(predicted, verify_integrity=True)
    if set(combined.index) != set(template_ids):
        raise ValueError("Forecast IDs do not match the Kaggle submission template")
    predicted_in_order = combined.reindex(template_ids)
    predicted_in_order.index.name = "id"
    temporary = output / "submission.csv.tmp"
    predicted_in_order.to_csv(temporary, float_format="%.10f", lineterminator="\n", encoding="utf-8")
    back = pd.read_csv(temporary)
    assert back.columns.tolist() == ["id", *FORECAST_COLUMNS]
    assert back["id"].tolist() == template_ids.tolist()
    np.testing.assert_allclose(back[FORECAST_COLUMNS].to_numpy(),
                               predicted_in_order.to_numpy(), rtol=0, atol=5.1e-11)
    temporary.replace(destination)
    base.write_json(manifest, {
        "archive_sha256": base.digest(archive), "archive_member_sha256": digests,
        "members": list(MEMBERS),
        "program_sha256": {name: base.digest(ROOT / name) for name in (
            "run_submission.py", "run_round04.py", "run_experiment.py", "m5_metrics.py",
            "protocol.json", "round04_protocol.json",
        )},
        "versions": {
            "python": platform.python_version(), "lightgbm": lightgbm.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
        },
        "blocks": blocks, "submission_sha256": base.digest(destination),
        "shape": list(back.shape), "template_order_match": True,
        "template_columns_match": True, "all_forecasts_finite_nonnegative": True,
    })
    print(f"Wrote {destination} with SHA-256 {base.digest(destination)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    build(args.archive, args.out_dir)


if __name__ == "__main__":
    main()
