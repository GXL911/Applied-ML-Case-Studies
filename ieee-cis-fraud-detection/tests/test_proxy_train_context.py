import numpy as np

from proxy_train_context import PREFIX, training_contexts


def test_prefix_context_contains_only_eligible_training_and_early_scoring_events():
    start = 100
    time = np.array([1, 99, start, start + PREFIX - 1, start + PREFIX, start + PREFIX + 1])
    eligible = np.array([True, False, False, False, False, False])
    scored = np.array([False, False, True, True, True, True])
    groups = training_contexts(time, eligible, scored, start)
    np.testing.assert_array_equal(groups["train"], eligible)
    np.testing.assert_array_equal(groups["prefix84"], [True, False, True, True, False, False])
