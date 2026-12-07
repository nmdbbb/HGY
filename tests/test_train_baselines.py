"""Baseline truyện mới: rổ ứng viên, mục đã đọc và tín hiệu của từng baseline."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from baseline_new_item import build_recommenders, make_scorers


def tiny_data(tmp_path):
    """8 truyện: 0-3 có trong train, 4-7 là truyện mới."""
    media = pd.DataFrame({
        "media_id": range(100, 108),
        "staff_story_ids": [[1], [2], [3], [4], [9], [1], [9], [9]],
        "staff_art_ids": [[], [], [], [], [], [], [], []],
        "tag_names": [["a"], ["a"], ["b"], ["b"], ["c"], ["c"], ["a"], ["c"]],
        "tag_ranks": [[90]] * 8,
        "genres": [[]] * 8,
        "start_year": [2000, 2001, 2002, 2003, 2010, 2011, 2012, 2025],
    })
    rng = np.random.default_rng(0)
    return {
        "out_dir": tmp_path,
        "reverse": dict(enumerate(range(100, 108))),
        "media": media,
        "counts": np.array([3, 2, 2, 1, 0, 0, 0, 0]),
        "facets": {name: rng.standard_normal((8, 3)).astype(np.float32)
                   for name in ("theme", "creator", "art", "pace")},
        "als_user": rng.standard_normal((1, 4)).astype(np.float32),
        "als_item": rng.standard_normal((8, 4)).astype(np.float32),
        "als_user_index": {"u": 0},
    }


def test_new_basket_only_returns_unread_new_items(tmp_path):
    data = tiny_data(tmp_path)
    for name, recommend in build_recommenders(data, "new", k=8, blob=None).items():
        got = recommend("u", [0, 4])
        assert set(got) == {105, 106, 107}, name


def test_each_content_baseline_follows_its_signal(tmp_path):
    data = tiny_data(tmp_path)
    recommend = build_recommenders(data, "new", k=1, blob=None)
    assert recommend["cùng người sáng tác"]("u", [0]) == [105]
    assert recommend["tag TF-IDF"]("u", [1]) == [106]
    assert recommend["mới ra trước"]("u", [0]) == [107]


def test_reader_without_history_still_gets_a_list(tmp_path):
    """Bộ đo bỏ qua người nhận danh sách rỗng, nên không được trả rỗng."""
    data = tiny_data(tmp_path)
    for name, recommend in build_recommenders(data, "new", k=3, blob=None).items():
        assert len(recommend("la", [])) == 3, name


def test_full_basket_falls_back_to_train_popularity(tmp_path):
    data = tiny_data(tmp_path)
    recommend = build_recommenders(data, "all", k=1, blob=None)
    assert recommend["tag TF-IDF"]("la", []) == [100]


def test_random_is_reproducible_and_changes_with_seed(tmp_path):
    data = tiny_data(tmp_path)
    scorers = make_scorers(data, blob=None)

    def draw(seed):
        recommend = build_recommenders(data, "all", k=8, seed=seed,
                                       scorers=scorers)["ngẫu nhiên"]
        return recommend("u", [])

    assert draw(0) == draw(0)
    assert draw(0) != draw(1)


def test_unknown_basket_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        build_recommenders(tiny_data(tmp_path), "moi", blob=None)
