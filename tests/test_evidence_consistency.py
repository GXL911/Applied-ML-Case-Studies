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


def test_ieee_cis_clean_room_online_decision_benchmark_matches_archived_controls():
    bench = _load_json("ieee-cis-fraud-detection/reports/online_decision_benchmark.json")
    assert bench["status"] == "ONLINE_DECISION_BENCHMARK_V2_COMPLETE"
    assert len(bench["data_root_files"]["train_transaction.csv"]["sha256"]) == 64

    # 1. Clean-room F3 matches all 8 archived controls (incl. E042 75/25 avg-rank) to 6 decimal places.
    long84_f3 = bench["windows"]["long84"]["results"]["F3_competition_batch"]
    assert math.isclose(long84_f3["e031"]["all"]["roc_auc"], 0.879725, abs_tol=1e-6)
    assert math.isclose(long84_f3["e039"]["all"]["roc_auc"], 0.885111, abs_tol=1e-6)
    assert math.isclose(long84_f3["e040"]["all"]["roc_auc"], 0.889960, abs_tol=1e-6)
    assert math.isclose(long84_f3["e042_original_batch"]["all"]["roc_auc"], 0.892696, abs_tol=1e-6)

    w3_f3 = bench["windows"]["w3"]["results"]["F3_competition_batch"]
    assert math.isclose(w3_f3["e031"]["all"]["roc_auc"], 0.905214, abs_tol=1e-6)
    assert math.isclose(w3_f3["e039"]["all"]["roc_auc"], 0.909297, abs_tol=1e-6)
    assert math.isclose(w3_f3["e040"]["all"]["roc_auc"], 0.910607, abs_tol=1e-6)
    assert math.isclose(w3_f3["e042_original_batch"]["all"]["roc_auc"], 0.913259, abs_tol=1e-6)

    # 2. A6: 4-way batch-dependence interaction I on w3 is strictly positive under 1-day AND 3-day CIs.
    w3_inter = bench["windows"]["w3"]["four_way_interactions"]
    assert math.isclose(w3_inter["I_e040_vs_e031_F3_vs_F1_1day"]["interaction_auc"], 0.006573, abs_tol=1e-5)
    assert w3_inter["I_e040_vs_e031_F3_vs_F1_1day"]["interaction_auc_ci95"][0] > 0.0
    assert w3_inter["I_e040_vs_e031_F3_vs_F1_3day"]["interaction_auc_ci95"][0] > 0.0

    # 3. B1: Mathematical negative control on w3 (28d < 30d delay): F2-H30 == F2-L30 bit-for-bit!
    w3_b1_30 = bench["windows"]["w3"]["b1_history_vs_live_feedback"]["F2_delayed_30d"]["e040"]
    assert w3_b1_30["max_abs_pred_diff_live_vs_history"] == 0.0
    assert w3_b1_30["delta_live_vs_history"]["delta_auc"] == 0.0

    # And on long84 F2_delayed_7d, both delta_history and delta_live are strictly positive.
    l84_b1_7 = bench["windows"]["long84"]["b1_history_vs_live_feedback"]["F2_delayed_7d"]["e040"]
    assert l84_b1_7["delta_history_vs_f1"]["delta_auc_ci95"][0] > 0.0
    assert l84_b1_7["delta_live_vs_history"]["delta_auc_ci95"][0] > 0.0

    # 4. B4: All 5 single-feature online updates individually degrade AUC vs U0 on long84.
    b4 = bench["windows"]["long84"]["b4_streaming_state_ablation"]["e040_trained_on_F1_strict_online"]
    for u_key in (
        "U1_only_event_count",
        "U2_only_previous_days",
        "U3_only_amount_mean",
        "U4_only_amount_std",
        "U5_only_c13_distinct",
    ):
        assert b4[u_key]["delta_vs_U0_auc"] < 0.0

    # 5. Daily 1% (2,432 total over 84 days) on long84: F2-7d reduces false positives 392 -> 96 (-75.5%).
    l84_res = bench["windows"]["long84"]["results"]
    f1_db = l84_res["F1_strict_online"]["e040"]["all"]["operational_review_1pct"]["daily_batch"]
    f2_db = l84_res["F2_delayed_7d"]["e040"]["all"]["operational_review_1pct"]["daily_batch"]
    assert f1_db["total_reviewed"] == f2_db["total_reviewed"] == 2432
    assert f1_db["false_positives"] == 392 and f2_db["false_positives"] == 96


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
        "0.943711",
        "0.902922",
        "+0.006573",
        "+0.031753",
        "+0.029176",
        "2,432",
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


def test_review_claims_match_scope_and_budget():
    windows = _load_json(
        "ieee-cis-fraud-detection/reports/online_decision_benchmark.json"
    )["windows"]
    page = (ROOT / "README.md").read_text(encoding="utf-8")
    totals = []
    recalls = []
    for mode in ("F1_strict_online", "F2_delayed_7d"):
        data = windows["long84"]["results"][mode]["e040"]["all"]
        daily = data["operational_review_1pct"]["daily_batch"]
        recalls.append(daily["amount_recall"])
        totals.append((daily["total_reviewed"], daily["days"]))
        assert daily["true_positives"] + daily["false_positives"] == daily["total_reviewed"]
    assert f"{recalls[0]:.2%} to {recalls[1]:.2%}" in page
    assert totals == [(2432, 84), (2432, 84)]
    assert "`2,432` total across 84 days" in page
    assert "`2,432` daily reviews" not in page
    assert "separate **AUC** decomposition" in page
    low = []
    amounts = []
    for model in ("e039", "e040"):
        w = windows["w3"]["results"]["F3_competition_batch"][model]["product_w"]
        curve = {r["k"]: r for r in w["review_budget_curve"]}
        row = curve[610]
        assert row["q"] == 0.01
        amounts.append(row["fraud_amount_caught"])
        expected = (
            f"| {model.upper()} | {w['roc_auc']:.6f} | 610 | "
            f"{row['true_positives']} | {row['fraud_amount_caught']:,.2f} |"
        )
        assert expected in page
        low.append(curve[61])
    assert f"{amounts[1] - amounts[0]:,.2f} more" in page
    for metric in ("true_positives", "fraud_amount_caught"):
        assert low[1][metric] < low[0][metric]
