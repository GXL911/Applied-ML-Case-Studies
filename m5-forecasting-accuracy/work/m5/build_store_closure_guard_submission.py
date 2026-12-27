"""Build the qualified store-volume blend with the near-closure guard."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import run_experiment as base
import run_independent_store_volume as upper
import run_store_closure_guard as trial
import run_submission as kaggle
from run_winner_gap import load_prediction


ROOT = Path(__file__).resolve().parent
FILENAME = "M5-store-closure-guard-submission.csv"


def build(archive, outputs):
    selection_path = outputs / "M5-store-closure-guard-development.json"
    results_path = outputs / "M5-store-closure-guard-results.json"
    selected = base.read_json(selection_path)
    results = base.read_json(results_path)
    assert results["guard_promote"] and results["blend_promote"]
    assert results["selection_sha256"] == base.digest(selection_path) and results["rules"] == trial.RULES
    assert selected["stamps"]["model_sha256"] == base.digest(Path(trial.__file__))
    assert selected["stamps"]["baseline"] == trial.volume_trial.signature(ROOT / "data/m5.zip", outputs)

    csv = outputs / FILENAME
    manifest = outputs / "M5-store-closure-guard-submission-manifest.json"
    if csv.exists() or manifest.exists():
        raise ValueError("Submission has already been built")
    receipt = base.read_json(outputs / "M5-model-repair-kaggle-results.json")["candidates"]["history-extension"]
    incumbent_path = outputs / receipt["receipt"]["fileName"]
    incumbent_sha = base.digest(incumbent_path)
    assert incumbent_sha == receipt["submission_sha256"]
    prior = base.read_json(ROOT / "submission-a/manifest.json")
    archive_sha = base.digest(archive)
    assert archive_sha == prior["archive_sha256"]
    blocks, template, digests = kaggle.load_inputs(archive)
    assert digests == prior["archive_member_sha256"]
    incumbent = pd.read_csv(incumbent_path)

    frames, details = [], {}
    for (name, origin), (block, data, ids) in zip(kaggle.BLOCKS, blocks, strict=True):
        assert block == name and data.history.shape == (origin, len(ids)) and not data.history.flags.writeable
        a = load_prediction(incumbent, ids)
        totals, timing = upper.fit_upper(data, origin)
        b = upper.blend(a, totals, data.stores)
        targets = trial.closure_targets(data, origin)
        prediction = trial.apply_guard(b, data.stores, targets)
        assert np.isfinite(prediction).all() and (prediction >= 0).all()
        frames.append(pd.DataFrame(prediction.T, index=ids, columns=kaggle.FORECAST_COLUMNS))
        details[block] = {"sales_cutoff": f"d_{origin}", "forecast_dates": data.dates(origin),
                          "closure_days": list(targets.values()), "aggregate_timing": timing}
    joined = pd.concat(frames, verify_integrity=True)
    assert set(joined.index) == set(template)
    ordered = joined.reindex(template)
    ordered.index.name = "id"
    temporary = csv.with_suffix(".tmp")
    ordered.to_csv(temporary, float_format="%.10f", lineterminator="\n", encoding="utf-8")
    checked = pd.read_csv(temporary)
    assert checked.shape == (60_980, 29) and checked.columns.tolist() == ["id", *kaggle.FORECAST_COLUMNS]
    assert checked["id"].tolist() == template.tolist()
    values = checked[kaggle.FORECAST_COLUMNS].to_numpy()
    assert np.isfinite(values).all() and (values >= 0).all()
    np.testing.assert_allclose(values, ordered.to_numpy(), rtol=0, atol=5.1e-11)
    temporary.replace(csv)
    base.write_json(manifest, {"file_name": FILENAME, "shape": list(checked.shape), "archive_sha256": archive_sha,
        "archive_member_sha256": digests, "incumbent_sha256": incumbent_sha, "submission_sha256": base.digest(csv),
        "selection_sha256": base.digest(selection_path), "results_sha256": base.digest(results_path),
        "builder_sha256": base.digest(Path(__file__)), "blocks": details, "template_order_match": True})
    print(f"Saved {csv}; SHA-256 {base.digest(csv)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "official/m5-forecasting-accuracy.zip")
    parser.add_argument("--outputs", type=Path, required=True)
    args = parser.parse_args()
    build(args.archive, args.outputs)


if __name__ == "__main__":
    main()
