"""Hệ xếp hạng nhiều nguồn: bộ chấm cây và bộ lọc ứng viên."""

import numpy as np
from scipy import sparse

from truyen_reco.models.rerank import (
    FEATURES,
    History,
    MultiSource,
    TreeEnsemble,
    discovery_scores,
    ease_weights,
    rp3_weights,
)


def leaf(value):
    return {"leaf_value": value}


def split(feature, threshold, left, right):
    return {"split_feature": feature, "threshold": threshold,
            "decision_type": "<=", "left_child": left, "right_child": right}


def test_tree_ensemble_sums_the_reached_leaves():
    dump = {"tree_info": [
        {"tree_structure": split(0, 0.5, leaf(1.0), split(1, 2.0, leaf(2.0),
                                                          leaf(3.0)))},
        {"tree_structure": leaf(10.0)},
    ]}
    table = np.array([[0.5, 9.0], [0.9, 2.0], [0.9, 2.1]])
    assert TreeEnsemble(dump).predict(table).tolist() == [11.0, 12.0, 13.0]


def toy_matrix():
    rng = np.random.default_rng(0)
    return sparse.csr_matrix((rng.random((40, 30)) < 0.2).astype(np.float32))


def test_item_weights_never_recommend_an_item_from_itself():
    matrix = toy_matrix()
    assert np.allclose(np.diag(ease_weights(matrix, np.arange(30), 10.0)), 0)
    assert np.allclose(rp3_weights(matrix, top=5).diagonal(), 0)


def test_candidates_respect_history_and_allowed_mask():
    import pandas as pd

    rng = np.random.default_rng(1)
    frame = pd.DataFrame({
        "user": rng.integers(0, 40, 600).astype(str),
        "media_id": rng.integers(0, 60, 600),
        "confidence": 1.0,
        "event_time": pd.Timestamp("2026-01-01"),
    }).drop_duplicates(["user", "media_id"])
    content = {name: rng.random((60, 4)).astype(np.float32)
               for name in ("theme", "creator", "art")}
    content["country"] = np.zeros(60, int)
    content["age"] = np.zeros(60, np.float32)
    model = MultiSource(ease_items=50, per_source=10)
    index = {i: i for i in range(60)}
    # RP3 giữ tối đa `top` láng giềng nên danh mục thử phải lớn hơn mức đó
    import truyen_reco.models.rerank as rerank
    original = rerank.rp3_weights
    rerank.rp3_weights = lambda m, a, b: original(m, a, b, top=20)
    try:
        model.fit(frame, index, pd.Timestamp("2026-02-01"), content,
                  log=lambda *_: None)
    finally:
        rerank.rp3_weights = original

    allowed = np.arange(60) % 2 == 0
    history = History(np.array([0, 2, 4]), np.ones(3))
    ids, table, _ = model.candidates(history, blocked={6}, allowed=allowed)
    assert len(ids) and table.shape == (len(ids), len(FEATURES))
    assert not set(ids.tolist()) & {0, 2, 4, 6}
    assert (ids % 2 == 0).all()


def test_discovery_strength_zero_keeps_order_and_large_prefers_rare():
    scores = np.array([3.0, 2.0, 1.0])
    counts = np.array([1000, 100, 1])
    assert np.argsort(-discovery_scores(scores, counts, 0.0)).tolist() == [0, 1, 2]
    assert np.argsort(-discovery_scores(scores, counts, 10.0)).tolist() == [2, 1, 0]


def test_extra_features_ignore_undated_rows_when_dating_items():
    import pandas as pd

    import truyen_reco.models.rerank as rerank

    # truyện 0: một dòng thiếu ngày, một dòng thật; truyện 1: chỉ thiếu ngày
    frame = pd.DataFrame({
        "user": ["a", "a", "b", "b"],
        "media_id": [0, 1, 0, 2],
        "event_time": pd.to_datetime(
            ["1970-01-01", "1970-01-01", "2025-01-01", "2025-01-01"]),
    })

    class Model:
        pass

    original = rerank.ease_weights
    rerank.ease_weights = lambda *_: np.zeros((4, 4), np.float32)
    try:
        extra = rerank.ExtraFeatures(Model(), frame, {i: i for i in range(4)},
                                     pd.Timestamp("2026-01-01"),
                                     log=lambda *_: None)
    finally:
        rerank.ease_weights = original
    assert np.allclose(extra.first[[0, 2]], 1.0, atol=0.01)  # một năm trước mốc
    assert np.isclose(extra.first[1], extra.first[0])  # giá trị điển hình
    assert extra.first[3] == 0.0  # chưa có dòng nào
    assert extra.session[1].nnz == 0  # dòng thiếu ngày không tạo đợt đọc chung
