"""Cross-verify headline README claims against archived JSON experiment receipts."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def _load_json(rel_path: str) -> dict:
    return json.loads((ROOT / rel_path).read_text(encoding="utf-8"))


def test_ieee_cis_card1_attribution_matches_archived_json():
    data = _load_json("ieee-cis-fraud-detection/reports/e031_bottleneck_results.json")
    by_case = {entry["case"]["name"]: entry for entry in data["results"]}

    long84 = by_case["long84"]["metrics"]
    drop_card1_gain = long84["e033"]["all"]["roc_auc"] - long84["e014"]["all"]["roc_auc"]
    add_freq_gain = long84["e031"]["all"]["roc_auc"] - long84["e033"]["all"]["roc_auc"]
    total_gain = long84["e031"]["all"]["roc_auc"] - long84["e014"]["all"]["roc_auc"]

    assert math.isclose(drop_card1_gain, 0.018715, abs_tol=1e-6)
    assert math.isclose(add_freq_gain, 0.001245, abs_tol=1e-6)
    assert math.isclose(total_gain, 0.019960, abs_tol=1e-6)
    assert math.isclose(drop_card1_gain / total_gain, 0.9376, abs_tol=1e-3)

    # Confirm paired 95% day-block CI for adding frequency on top of E033 crosses zero in all 4 windows.
    for entry in data["results"]:
        ci = entry["paired_day_ci_95_vs_e031"]["e033"]["overall_auc"]
        assert ci[0] <= 0.0 <= ci[1], f"Expected zero-crossing CI in {entry['case']['name']}, got {ci}"


def test_ieee_cis_auc_vs_review_budget_conflict_matches_archived_json():
    data = _load_json("ieee-cis-fraud-detection/reports/e040_residual_results.json")
    by_case = {entry["case"]["name"]: entry for entry in data["results"]}

    w3 = by_case["w3"]
    e039_auc = w3["metrics"]["e039"]["all"]["roc_auc"]
    e040_auc = w3["metrics"]["e040"]["all"]["roc_auc"]
    assert math.isclose(e040_auc - e039_auc, 0.001310, abs_tol=1e-6)

    tp_w3 = {
        model: sum(groups.values())
        for model, groups in w3["head"]["true_positives"].items()
    }
    assert tp_w3 == {"e031": 244, "e039": 264, "e040": 235, "rank_blend": 248}
    assert tp_w3["e040"] - tp_w3["e039"] == -29

    # rank_blend (E042) leads overall AUC in 4/4 archived windows yet wins W Top-1% hits in 0/4.
    for entry in data["results"]:
        aucs = {m: entry["metrics"][m]["all"]["roc_auc"] for m in ("e031", "e039", "e040", "rank_blend")}
        hits = {m: sum(entry["head"]["true_positives"][m].values()) for m in ("e031", "e039", "e040", "rank_blend")}
        assert max(aucs, key=aucs.get) == "rank_blend"
        assert max(hits, key=hits.get) != "rank_blend"


def test_home_credit_locked_holdout_lineage_matches_archived_json():
    holdout = _load_json(
        "home-credit-default-risk/reports/audits/p5_holdout_summary_20261128T063559827247Z.json"
    )
    assert holdout["selected"] == "E015_recent"
    assert math.isclose(holdout["delta_vs_baseline"]["roc_auc"], 0.000905, abs_tol=1e-6)
    assert math.isclose(holdout["delong"]["p_value_two_sided"], 0.083871, abs_tol=1e-6)


def test_m5_frozen_dev_selection_conflict_matches_archived_json():
    m5 = _load_json(
        "m5-forecasting-accuracy/evidence/results/M5-bottom-history-ab-development.json"
    )
    assert m5["advance"] is False
    assert math.isclose(m5["primary_mean_gain"], 0.002651, abs_tol=1e-6)
    assert m5["primary_mean_gain"] < m5["rules"]["minimum_primary_mean_gain"]


def test_readme_contains_verified_figures_and_zero_broken_local_links():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for token in (
        "93.76%",
        "+0.018715",
        "235",
        "264",
        "0.788632",
        "0.79164",
        "0.083871",
        "0.002651",
        "0.59519",
        "0.58589",
    ):
        assert token in readme, f"Expected verified figure {token!r} in README.md"

    broken = []
    for match in re.finditer(r"\[[^\]]+\]\(([^)#]+)", readme):
        href = match.group(1).strip()
        if href.startswith(("http://", "https://", "mailto:")):
            continue
        if not (ROOT / href).exists():
            broken.append(href)
    assert broken == [], f"Broken local links in README.md: {broken}"
