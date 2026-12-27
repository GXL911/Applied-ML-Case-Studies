"""Test whether the same-season snapshot placement beats one age-matched control."""

import argparse
from pathlib import Path

import numpy as np

import run_experiment as base
import run_round04 as previous


ROOT = Path(__file__).resolve().parent
QUESTION_PATH = ROOT / "season_alignment_question.json"
QUESTION = base.read_json(QUESTION_PATH)
HORIZON = base.HORIZON


def fit_placebo(data, origin):
    old = [origin - offset for offset in QUESTION["placebo_old_offsets"]]
    anchors = [*old, *base.training_origins(origin)[2:]]
    series = len(data.panel)
    features = np.empty((len(anchors), HORIZON, series, len(base.FEATURES)), dtype=np.float32)
    target = np.empty((len(anchors), HORIZON, series), dtype=np.int32)
    for index, anchor in enumerate(anchors):
        assert anchor + HORIZON <= origin
        data.features(anchor, features[index])
        target[index] = data.history[anchor:anchor + HORIZON]
    future = np.empty(features.shape[1:], dtype=np.float32)
    data.features(origin, future)
    point, timing = base.fit_arm(features.reshape(-1, series, len(base.FEATURES)),
                                 target.reshape(-1, series), future, [slice(None)])
    return point, anchors, int(target.size), timing


def run(archive, prior, submission, output):
    result = output / "alignment.json"
    if result.exists():
        raise ValueError("Use a fresh directory for this comparison")
    baseline_manifest = base.read_json(submission / "manifest.json")
    assert base.digest(submission / "submission.csv") == baseline_manifest["submission_sha256"]
    assert baseline_manifest["template_order_match"] is True
    assert baseline_manifest["program_sha256"]["run_round04.py"] == base.digest(ROOT / "run_round04.py")
    older_results = base.read_json(prior / "development.json")
    assert older_results["selected"] == "seasonal"
    assert older_results["source_signature"]["round01_environment"] == base.environment(archive)
    assert older_results["source_signature"]["round04_code_sha256"] == base.digest(ROOT / "run_round04.py")
    assert older_results["predictions_sha256"] == base.digest(prior / "development_predictions.npz")
    assert sum(QUESTION["control_old_offsets"]) == sum(QUESTION["placebo_old_offsets"])
    data = base.Data(archive)
    rows, to_save = [], {}
    with np.load(prior / "development_predictions.npz") as predictions:
        for origin, control in zip(QUESTION["development_origins"], older_results["windows"], strict=True):
            assert control["origin"] == origin
            cached = predictions[f"d_{origin}_seasonal"]
            target, anchors, training_rows, timing = fit_placebo(data, origin)
            assert training_rows == control["training"]["seasonal"]["training_rows"]
            assert previous.seasonal_origins(origin) == control["training"]["seasonal"]["origins"]
            paired = previous.score(archive, data, origin, {"aligned": cached, "shifted": target})
            assert abs(paired["scores"]["aligned"]["wrmsse"] - control["scores"]["seasonal"]["wrmsse"]) < 1e-10
            advantage = paired["scores"]["shifted"]["wrmsse"] - paired["scores"]["aligned"]["wrmsse"]
            paired.update({"aligned_advantage": advantage, "shifted_origins": anchors,
                           "aligned_origins": previous.seasonal_origins(origin), "timing": timing})
            print(f"d_{origin}: aligned {paired['scores']['aligned']['wrmsse']:.6f}, "
                  f"shifted {paired['scores']['shifted']['wrmsse']:.6f}", flush=True)
            rows.append(paired)
            to_save[f"d_{origin}_shifted"] = target
    gains = [row["aligned_advantage"] for row in rows]
    mean = float(np.mean(gains))
    aligned_wins = sum(gain > 0 for gain in gains)
    shifted_wins = sum(gain < 0 for gain in gains)
    threshold = QUESTION["minimum_average_advantage"]
    wins = QUESTION["minimum_window_wins"]
    if mean >= threshold and aligned_wins >= wins:
        decision = "supports_aligned_placement_over_this_control"
    elif -mean >= threshold and shifted_wins >= wins:
        decision = "supports_shifted_control_over_aligned_placement"
    else:
        decision = "inconclusive"
    saved = output / "shifted_predictions.npz"
    np.savez_compressed(saved, **to_save)
    base.write_json(result, {
        "question": QUESTION, "question_sha256": base.digest(QUESTION_PATH),
        "code_sha256": base.digest(Path(__file__)), "reference_development_sha256": base.digest(prior / "development.json"),
        "submission_sha256": baseline_manifest["submission_sha256"], "windows": rows,
        "predictions_sha256": base.digest(saved), "mean_aligned_advantage": mean,
        "aligned_wins": aligned_wins, "shifted_wins": shifted_wins, "decision": decision,
    })
    print(f"Mean aligned advantage {mean:+.6f}; {decision}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data" / "m5.zip")
    parser.add_argument("--prior", type=Path, default=ROOT / "round04")
    parser.add_argument("--submission", type=Path, default=ROOT / "submission-a")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "alignment")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run(args.archive, args.prior, args.submission, args.out_dir)


if __name__ == "__main__":
    main()
