import numpy as np
import pytest

from truyen_reco.evaluation import beyond, metrics


def test_stratified_recall_beta_zero_is_recall():
    got = beyond.stratified_recall([1, 2, 3], {1, 4}, {1: 100, 4: 1}, k=3, beta=0)
    assert got == metrics.recall_at_k([1, 2, 3], {1, 4}, 3)


def test_stratified_recall_rewards_rare_hit():
    counts = {1: 100, 4: 4}
    popular = beyond.stratified_recall([1], {1, 4}, counts, k=1, beta=0.5)
    rare = beyond.stratified_recall([4], {1, 4}, counts, k=1, beta=0.5)
    assert rare == pytest.approx(0.5 / 0.6)
    assert popular == pytest.approx(0.1 / 0.6)


def test_stratified_recall_without_answers_is_nan():
    assert np.isnan(beyond.stratified_recall([1], set(), {}, k=1))


def test_serendipity_ignores_obvious_hits():
    assert beyond.serendipity([1, 2, 3, 4], {1, 2}, expected=[1], k=4) == 0.25
    assert beyond.serendipity([], {1}, expected=[], k=4) == 0.0


def test_gini_extremes():
    assert beyond.gini([5, 5, 5, 5]) == pytest.approx(0.0)
    assert beyond.gini([0, 0, 0, 8]) == pytest.approx(0.75)
    assert np.isnan(beyond.gini([0, 0]))


def test_share_in_uses_k_as_denominator():
    assert beyond.share_in([1, 2], {2, 9}, k=10) == 0.1
