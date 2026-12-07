import numpy as np
import pandas as pd
import pytest

from truyen_reco.evaluation import bootstrap, metrics


def test_paired_bootstrap_detects_a_consistent_gap():
    rng = np.random.default_rng(1)
    base = rng.random(500)
    row = bootstrap.paired_bootstrap(base + 0.05, base, n_resamples=500)
    assert row["diff"] == pytest.approx(0.05)
    assert row["ci_low"] > 0
    assert row["p"] < 0.01


def test_paired_bootstrap_identical_models():
    base = np.linspace(0, 1, 50)
    row = bootstrap.paired_bootstrap(base, base, n_resamples=200)
    assert row["diff"] == 0 and row["ci_low"] == 0 == row["ci_high"]
    assert row["p"] == 1.0
    row["p_holm"] = row["p"]
    assert bootstrap.verdict(row) == "chưa khác biệt"


def test_paired_bootstrap_needs_the_same_users():
    with pytest.raises(ValueError):
        bootstrap.paired_bootstrap([0.1, 0.2], [0.1])


def test_holm_matches_hand_computation():
    # sắp: 0.01*3, 0.02*2, 0.5*1
    assert bootstrap.holm([0.5, 0.01, 0.02]) == pytest.approx([0.5, 0.03, 0.04])
    # đơn điệu: không được nhỏ hơn giá trị đứng trước
    assert bootstrap.holm([0.04, 0.041]) == pytest.approx([0.08, 0.08])


def test_per_user_keeps_users_with_empty_lists():
    test = pd.DataFrame({"user": ["a", "b"], "media_id": [1, 2]})
    out = metrics.evaluate(lambda u, h: [1] if u == "a" else [], test, {},
                           return_per_user=True)
    assert out["per_user"] == {"a": (1.0, 1.0, 1.0), "b": (0.0, 0.0, 0.0)}
    assert "per_user" not in metrics.evaluate(lambda u, h: [1], test, {})
