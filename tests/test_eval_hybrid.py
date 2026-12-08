"""M3a: `{}` nghĩa là không dùng mặt nội dung nào, và "phổ biến" phải là phổ biến."""

import numpy as np

from truyen_reco.models.collaborative import ALS, PopularityModel
from truyen_reco.models.content_based import FacetModel
from truyen_reco.models.hybrid import (
    DEFAULT_WEIGHTS,
    HybridRecommender,
    popularity_ranking,
)

ITEMS = {10: 0, 11: 1, 12: 2, 13: 3}


def build(facet_weights):
    als = ALS()
    als.user_factors = np.array([[1.0]])
    als.item_factors = np.array([[0.0], [1.0], [2.0], [3.0]])  # ALS: 3 > 2 > 1
    popularity = PopularityModel()
    popularity.scores = np.array([1.0, 9.0, 5.0, 2.0])
    # Mặt chủ đề kéo lệch ALS: truyện 2 giống lịch sử (truyện 0) nhất.
    theme = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    return HybridRecommender(
        als, FacetModel({"theme": theme}, ITEMS), popularity, {"u": 0}, ITEMS,
        facet_weights=facet_weights, personalize=False)


def test_empty_dict_means_no_facets():
    assert build({}).base_weights == {}
    assert build(None).base_weights == DEFAULT_WEIGHTS


def test_cf_only_follows_als():
    assert build({}).recommend("u", k=3, history=[0]) == [13, 12, 11]
    # Đối chứng: có mặt chủ đề thì thứ tự phải khác, nếu không phép trên vô nghĩa.
    assert build({"theme": 5.0}).recommend("u", k=3, history=[0]) != [13, 12, 11]


def test_popularity_ranking_ignores_als_and_skips_seen():
    scores = np.array([1.0, 9.0, 5.0, 2.0])
    assert popularity_ranking(scores, k=3) == [1, 2, 3]
    assert popularity_ranking(scores, seen=[1], k=3) == [2, 3, 0]
