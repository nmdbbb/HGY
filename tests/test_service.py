"""Lọc 18+ và lọc nước phải xảy ra TRƯỚC khi cắt top-k; lời giải thích không
được lộ tên truyện 18+ hay nói quá cơ chế."""

import json

import numpy as np
import pandas as pd
import pytest

from truyen_reco.api.service import RecommenderService, masked_top_k

N = 60


def test_masked_top_k_filters_before_cutting():
    scores = np.arange(10.0)[::-1]            # vị trí 0 điểm cao nhất
    allowed = np.zeros(10, dtype=bool)
    allowed[[6, 7, 8, 9]] = True              # chỉ những vị trí điểm thấp
    assert masked_top_k(scores, allowed, [7], 3).tolist() == [6, 8, 9]
    assert masked_top_k(scores, allowed, [], 99).tolist() == [6, 7, 8, 9]
    assert masked_top_k(scores, np.zeros(10, bool), [], 3).size == 0


@pytest.fixture
def service(tmp_path):
    rng = np.random.default_rng(0)
    # CN là những truyện ít được đọc nhất: lọc sau top-k sẽ không còn gì
    country = ["JP"] * 40 + ["KR"] * 8 + ["CN"] * 12
    adult = [i % 5 == 0 for i in range(N)]
    pd.DataFrame({
        "media_id": np.arange(N) + 100,
        "title": [f"{'NGUOI-LON' if a else 'Truyen'} {i}"
                  for i, a in enumerate(adult)],
        "country": country, "cover_url": [f"https://x/{i}" for i in range(N)],
        "popularity": np.arange(N)[::-1] + 1, "is_adult": adult,
        "chapters": 20.0, "pub_status": "FINISHED",
        "tag_names": [["A", "B"]] * N,
        "staff_story_ids": [[i % 7] for i in range(N)],
        "staff_art_ids": [[i % 7] for i in range(N)],
    }).to_parquet(tmp_path / "media_core.parquet")
    pd.DataFrame([{"user": f"u{u}", "media_id": 100 + int(i)}
                  for u in range(6)
                  for i in rng.choice(30, 22, replace=False)]
                 ).to_parquet(tmp_path / "train.parquet")
    np.savez_compressed(
        tmp_path / "facets.npz",
        **{f"facet_{name}": np.abs(rng.normal(size=(N, 6)))
           for name in ("theme", "creator", "pace", "art")},
        user_factors=rng.normal(size=(6, 4)), item_factors=rng.normal(size=(N, 4)),
        popularity=(np.arange(N)[::-1] + 1.0))
    (tmp_path / "index.json").write_text(json.dumps({
        "item_index": {str(100 + i): i for i in range(N)},
        "user_index": {f"u{u}": u for u in range(6)},
    }), encoding="utf-8")
    return RecommenderService(tmp_path)


class FakeTower:
    """Điểm giảm theo vị trí: truyện CN luôn đứng cuối bảng."""
    user_index = {}

    def scores(self, user=None, history_positions=()):
        return np.arange(N)[::-1].astype(float)


def _check(service, result, countries=None):
    adult = service.adult_ids
    for card in result["items"]:
        assert card["media_id"] not in adult
        assert "NGUOI-LON" not in card["reason"]
        assert not countries or card["country"] in countries


@pytest.mark.parametrize("engine", ["feed", "hybrid"])
@pytest.mark.parametrize("countries", [None, ["CN"]])
def test_filters_still_return_full_list(service, engine, countries):
    service.towers = {"feed": FakeTower()}
    # chọn cả một truyện 18+ làm mốc: tên nó không được xuất hiện trong lý do
    result = service.recommend(picked_ids=[100, 101], top_k=8,
                               countries=countries, engine=engine)
    assert result["engine"] == engine
    assert len(result["items"]) == 8
    assert not {100, 101} & {c["media_id"] for c in result["items"]}
    _check(service, result, countries)


def test_hybrid_filter_does_not_mutate_shared_model(service):
    service.recommend(picked_ids=[101], engine="hybrid", countries=["CN"])
    assert "_candidates" not in vars(service.model)


def test_onboarding_has_no_adult_titles(service):
    cards = service.onboarding(n_options=12)
    assert cards
    assert not {c["media_id"] for c in cards} & service.adult_ids


def test_sample_user_history_is_safe(service):
    users = service.sample_users(n=3, min_history=5)
    assert len(users) == 3
    cards = service.history_cards(users[0])
    assert cards
    assert not {c["media_id"] for c in cards} & service.adult_ids
    result = service.recommend(user_id=users[0], engine="hybrid", top_k=5)
    _check(service, result)


def test_explanations_only_claim_similarity(service):
    service.towers = {"feed": FakeTower()}
    result = service.recommend(picked_ids=[101, 102], engine="feed")
    assert result["facet_weights"] == {}      # hai tháp không dùng trọng số mặt
    assert all(card["reason"].startswith(("Giống những gì bạn đã chọn",
                                          "Chưa tìm được điểm giống"))
               for card in result["items"])


def test_auto_serves_hybrid_by_default(service):
    # Dù đã nạp đủ hai tháp, `auto` vẫn phải đi hệ hai tầng
    service.towers = {name: FakeTower() for name in ("auto", "feed", "gated")}
    result = service.recommend(picked_ids=[101, 102], top_k=8,
                               countries=["CN"])
    assert result["engine"] == "hybrid"
    assert result["facet_weights"]
    assert len(result["items"]) == 8
    _check(service, result, ["CN"])
    assert service.recommend(picked_ids=[101], engine="feed")["engine"] == "feed"


def test_auto_can_be_switched_back_to_two_towers(service):
    service.towers = {name: FakeTower() for name in ("auto", "feed", "gated")}
    service.auto_engine = "routed"
    assert service.recommend(picked_ids=[101])["engine"] == "auto"
    del service.towers["auto"]
    assert service.recommend(picked_ids=[101])["engine"] == "feed"


def test_rerank_model_from_other_data_is_rejected():
    from types import SimpleNamespace

    import numpy as np
    import pandas as pd

    from truyen_reco.api.service import matches_train

    train = pd.DataFrame({"user": ["a", "a", "b", "b"],
                          "media_id": [10, 11, 10, 10]})
    index = {10: 0, 11: 1, 12: 2}
    same = SimpleNamespace(counts=np.array([2, 1, 0]))
    reordered = SimpleNamespace(counts=np.array([1, 2, 0]))
    smaller = SimpleNamespace(counts=np.array([2, 1]))
    assert matches_train(same, train, index)
    assert not matches_train(reordered, train, index)
    assert not matches_train(smaller, train, index)
