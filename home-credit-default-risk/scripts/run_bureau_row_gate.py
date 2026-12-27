"""Test the nested bureau mean only on applicants with multiple eligible loans."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from hcdr.adversarial_validation import fold_encode
from hcdr.data_audit import sha256_file
from hcdr.relational_audit import scan
from hcdr.run_artifacts import publish_once
from hcdr.run_bottlenecks import ACTIVE_FIELDS, BB_FLAG
from hcdr.run_bureau_row import (
    ARMS,
    AUDIT,
    CONTROL,
    DATA,
    ID,
    NEW_FIELDS,
    RUNS,
    TARGET,
    fold_scores,
)
from hcdr.run_domain_sensitivity import (
    EXT,
    FULL,
    FULL_MANIFEST_SHA,
    PRODUCT,
    assign_cells,
    evaluate,
)
from hcdr.run_installment_recency import FREEZE, MANIFEST, publish_parquet
from hcdr.run_p3a import verify_reference
from hcdr.run_p4 import E015Design, fit_predict, reference
from hcdr.run_p4_1 import delong_auc_difference
from hcdr.run_p6 import read_json
from hcdr.run_p6_approval import DEVELOPMENT, DEVELOPMENT_SHA
from hcdr.run_previous_approval import PRODUCT as PREVIOUS_PRODUCT

PRIOR = AUDIT / "bureau_row_20261128T192442579792Z.json"
PRIOR_SHA = "57914280f9d03735ea5ccfbd9d14bceea4605e7036813869430a0abfc651a41a"
ARM = "E037_bureau_mean_multi_only"
PROTOCOL = Path("docs/BUREAU_ROW_GATING_PROTOCOL.md")


def predict_fold(k: int, *, previous: dict, directory: Path, output: Path, y: np.ndarray) -> None:
    manifest = previous["inputs"]
    paths = manifest["paths"]
    fields = manifest["base_fields"]
    end, cat_end = manifest["numeric_end"], manifest["categorical_end"]
    data = pl.read_parquet(paths["base"], columns=[ID, "fold", *fields])
    active = pl.read_parquet(paths["active"])
    approval = pl.read_parquet(paths["approval"], columns=[ID, *NEW_FIELDS])
    if any(not x[ID].equals(data[ID]) for x in (active, approval)):
        raise ValueError("E030 input IDs changed")
    fold = data["fold"].to_numpy()
    tr, va = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
    internal, checksums = fold_scores(directory, previous["inputs_sha256"], data[ID], fold, k)
    if any(row["partition_sha256"] != checksums for row in previous["fits"] if row["fold"] == k):
        raise ValueError("Original nested bureau inputs changed")
    use = data["BUR_ROWS"].to_numpy() >= 2
    field = np.where(use, internal[:, 0], np.nan).astype(np.float32)
    if not np.array_equal(np.isfinite(field), use):
        raise ValueError("Gated coverage differs from eligible loan counts")
    design = E015Design(
        base=data.select(fields[:end]).to_numpy(),
        raw_categories=[data[c].to_list() for c in fields[end:cat_end]],
        text_categories=[],
        additional=data.select(fields[cat_end:]).to_numpy(),
        fields=fields,
        profiles=[],
        eligible_history={},
        build_seconds=0.0,
    )
    xt, xv = design.encode(tr, va)
    cat = [*design.category_indices, len(fields) + len(ACTIVE_FIELDS) + 1]
    p_tr, p_va = fold_encode(approval[PREVIOUS_PRODUCT].to_list(), tr, va)
    p_tr[p_tr < 0], p_va[p_va < 0] = np.nan, np.nan
    e = (
        active.select(ACTIVE_FIELDS)
        .hstack(approval.select(NEW_FIELDS[0], NEW_FIELDS[2]))
        .to_numpy()
    )
    xt = np.column_stack((xt, e[tr, :3], p_tr, e[tr, 3], field[tr]))
    xv = np.column_stack((xv, e[va, :3], p_va, e[va, 3], field[va]))
    ids = data[ID].gather(va)
    del data, active, approval, design
    predicted, _ = fit_predict("lightgbm", manifest["model_config"], xt, xv, y[tr], cat, [], [])
    publish_parquet(output / f"fold-{k + 1}.parquet", pl.DataFrame({ID: ids, ARM: predicted}))
    print(f"Fold {k + 1}/5 gated AUC {roc_auc_score(y[va], predicted):.6f}", flush=True)


def main() -> None:
    previous = reference(PRIOR, PRIOR_SHA)
    p2 = verify_reference(DATA, MANIFEST, AUDIT / "p2_baseline_summary.json", FREEZE)
    if previous["inputs"]["freeze"] != p2["freeze"]:
        raise ValueError("Frozen population changed")
    base = reference(DEVELOPMENT, DEVELOPMENT_SHA)["inputs"]
    for name, path in previous["inputs"]["paths"].items():
        if sha256_file(Path(path)) != base[f"{name}_sha256"]:
            raise ValueError(f"E030 {name} feature snapshot changed")
    old_path = Path(previous["oof_path"])
    directory = old_path.parent
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    out = RUNS / f"bureau-row-gated-{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    print(f"Gated bureau run: {out}", flush=True)
    d = pl.read_parquet(
        previous["inputs"]["paths"]["base"], columns=[ID, "fold", "BUR_ROWS", BB_FLAG, EXT]
    )
    old = pl.read_parquet(old_path, columns=[ID, "fold", CONTROL, ARMS[0]])
    frozen = pl.read_parquet(FREEZE / "fold_assignments.parquet").sort(ID)
    if any(not x.select(ID, "fold").equals(frozen) for x in (d, old)):
        raise ValueError("IDs or folds differ from the original study")
    a = scan(DATA, "application_train.csv").select(ID, TARGET, PRODUCT).collect()
    d = d.join(a, on=ID, how="left", maintain_order="left")
    y, folds = d[TARGET].to_numpy(), d["fold"].to_numpy()
    task = partial(predict_fold, previous=previous, directory=directory, output=out, y=y)
    with ProcessPoolExecutor(max_workers=5) as pool:
        list(pool.map(task, range(5)))
    output = np.empty(len(y))
    hashes = []
    for k in range(5):
        mask = folds == k
        path = out / f"fold-{k + 1}.parquet"
        frame = pl.read_parquet(path)
        if not frame[ID].equals(d[ID].filter(mask)):
            raise ValueError("Gated OOF ID order changed")
        output[mask] = frame[ARM].to_numpy()
        hashes.append(sha256_file(path))
    oof = out / "oof.parquet"
    publish_parquet(oof, old.with_columns(pl.Series(ARM, output)))
    p = {name: old[name].to_numpy() for name in (CONTROL, ARMS[0])}
    p[ARM] = output
    count = d["BUR_ROWS"].to_numpy()
    groups = {
        "all": np.ones(len(y), bool),
        "covered": count > 0,
        "one_loan": count == 1,
        "multiple_loans": count > 1,
    }
    paired = {
        group: {
            "rows": int(use.sum()),
            "positives": int(y[use].sum()),
            **{
                name: delong_auc_difference(y[use], p[name][use], output[use])
                for name in (CONTROL, ARMS[0])
            },
        }
        for group, use in groups.items()
    }
    if sha256_file(FULL / "prepared.json") != FULL_MANIFEST_SHA:
        raise ValueError("E030 test manifest changed")
    m = read_json(FULL / "prepared.json")
    for name, digest in m["inference_artifact_sha256"].items():
        if sha256_file(FULL / name) != digest:
            raise ValueError("Test inputs changed")
    test = scan(DATA, "application_test.csv").select(ID, PRODUCT).sort(ID).collect()
    if not test[ID].equals(pl.read_parquet(FULL / "ids.parquet")["test_id"]):
        raise ValueError("Test IDs changed")
    t = np.load(FULL / "test_inputs.npy", mmap_mode="r")
    dev = assign_cells(d[BB_FLAG].to_numpy(), d[EXT].to_numpy(), d[PRODUCT].to_numpy())
    tc = assign_cells(
        t[:, m["fields"].index(BB_FLAG)], t[:, m["fields"].index(EXT)], test[PRODUCT].to_numpy()
    )
    s = evaluate(y, folds, p, dev, tc)
    summary = {
        key: {
            name: {k: v for k, v in metrics.items() if k != "pair_breakdown"}
            for name, metrics in group["models"].items()
        }
        for key, group in s.items()
    }
    record = {
        "scope": "exploratory on frozen development folds",
        "prior_report_sha256": PRIOR_SHA,
        "protocol_sha256": sha256_file(PROTOCOL),
        "implementation_sha256": sha256_file(Path(__file__)),
        "oof_path": str(oof),
        "oof_sha256": sha256_file(oof),
        "checkpoint_sha256": hashes,
        "cohorts": paired,
        "stress": summary,
    }
    report = AUDIT / f"bureau_row_gated_{stamp}.json"
    publish_once(report, json.dumps(record, indent=2, allow_nan=False))
    print(report, flush=True)


if __name__ == "__main__":
    main()
