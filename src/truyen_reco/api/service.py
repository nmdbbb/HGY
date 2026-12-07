"""Nạp artifact một lần và phục vụ gợi ý kèm lý do."""

import copy
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from truyen_reco.explain.explainer import Explainer
from truyen_reco.features.art import FEATURE_NAMES
from truyen_reco.models.cold_start import onboarding_grid, profile_from_picks
from truyen_reco.models.collaborative import ALS, PopularityModel
from truyen_reco.models.content_based import FacetModel
from truyen_reco.models.hybrid import HybridRecommender
from truyen_reco.models.two_tower import RoutedTwoTower, ServedTwoTower

DEFAULT_DIR = Path(os.environ.get("TRUYEN_RECO_ARTIFACTS", "data/processed"))

# Các engine là những đánh đổi khác nhau, không phải mức "chất lượng":
#   feed      hai tháp có đầu độ phổ biến theo thời điểm.
#   discover  hai tháp không có đầu đó, nên chấm được cả truyện chưa ai đọc.
#   gated     hai tháp, mỗi người một mức thích-truyện-phổ-biến riêng.
#   hybrid    hai tầng: ứng viên từ ALS (người mới: độ phổ biến) rồi xếp lại
#             theo bốn mặt nội dung.
#   auto      mặc định, đi theo AUTO_ENGINE bên dưới.
# Không ghi số đo ở đây: số và nguồn của chúng nằm ở docs/report/muc-danh-gia.md.
ENGINES = ("auto", "feed", "discover", "gated", "hybrid")
TOWER_ENGINES = ("feed", "discover", "gated")

# MỘT CHỖ DUY NHẤT quyết định `auto` đi đâu.
#   "hybrid"  (hiện tại) hệ hai tầng. Trọng số feed/gated đã lưu được học theo
#             công thức cũ; sau khi sửa cách chấm lúc phục vụ (M2) chúng kém đi,
#             nên chưa dùng làm mặc định.
#   "routed"  `feed` cho người chưa có lịch sử, `gated` cho người đã có. Đổi sang
#             giá trị này khi đã có trọng số huấn luyện lại và O2 chấm đạt.
# Đổi mà không sửa code: biến môi trường TRUYEN_RECO_AUTO_ENGINE.
AUTO_ENGINES = ("hybrid", "routed")
AUTO_ENGINE = os.environ.get("TRUYEN_RECO_AUTO_ENGINE", "hybrid")


def masked_top_k(scores, allowed, blocked, k):
    """Top-k trên toàn danh mục sau khi đã loại những vị trí không được gợi.

    Lọc TRƯỚC khi cắt top-k: lọc sau thì một bộ lọc hẹp (chỉ manhua) có thể trả
    về rất ít truyện dù danh mục còn đủ.
    """
    mask = np.asarray(allowed, dtype=bool).copy()
    mask[np.asarray(list(blocked), dtype=int)] = False
    candidates = np.flatnonzero(mask)
    k = min(k, candidates.size)
    if k <= 0:
        return np.zeros(0, dtype=int)
    values = np.asarray(scores)[candidates]
    top = np.argpartition(-values, k - 1)[:k]
    return candidates[top[np.argsort(-values[top], kind="stable")]]


class RecommenderService:
    def __init__(self, out_dir=DEFAULT_DIR, auto_engine=AUTO_ENGINE):
        if auto_engine not in AUTO_ENGINES:
            raise ValueError(f"auto_engine phải là một trong {AUTO_ENGINES}")
        self.auto_engine = auto_engine
        out_dir = Path(out_dir)
        blob = np.load(out_dir / "facets.npz", allow_pickle=False)
        meta = json.loads((out_dir / "index.json").read_text(encoding="utf-8"))

        self.facet_vectors = {k[len("facet_"):]: blob[k]
                              for k in blob.files if k.startswith("facet_")}
        self.item_index = {int(k): v for k, v in meta["item_index"].items()}
        self.user_index = meta["user_index"]
        self.media = pd.read_parquet(out_dir / "media_core.parquet")

        als = ALS()
        als.user_factors = blob["user_factors"]
        als.item_factors = blob["item_factors"]
        popularity = PopularityModel()
        popularity.scores = blob["popularity"]

        self.facets = FacetModel(self.facet_vectors, self.item_index)
        self.model = HybridRecommender(
            als, self.facets, popularity, self.user_index, self.item_index,
        ).set_creator_groups(self.media, self.item_index)

        train = pd.read_parquet(out_dir / "train.parquet")
        self.history = {
            user: [self.item_index[m] for m in items if m in self.item_index]
            for user, items in train.groupby("user")["media_id"].apply(list).items()
        }
        self.model.fit_weights(self.history)

        art_raw = blob["art_raw"] if "art_raw" in blob.files else None
        art_ids = blob["art_ids"] if "art_ids" in blob.files else None
        if art_raw is not None and art_raw.size == 0:
            art_raw = art_ids = None
        self.explainer = Explainer(self.facets, self.media, self.item_index,
                                   art_raw=art_raw, art_ids=art_ids,
                                   art_names=meta.get("art_feature_names",
                                                      FEATURE_NAMES))
        # Hai tháp: nạp nếu có file, không có thì rơi về hệ hai tầng và nói rõ
        self.towers = {}
        for engine in TOWER_ENGINES:
            path = out_dir / f"two_tower_{engine}.pt"
            if path.exists():
                self.towers[engine] = ServedTwoTower.load(path)
        # Bản định tuyến dùng lại đúng hai blob đã nạp; chỉ được phục vụ khi
        # auto_engine = "routed".
        if "feed" in self.towers and "gated" in self.towers:
            self.towers["auto"] = RoutedTwoTower(self.towers["feed"],
                                                 self.towers["gated"])

        self.titles = dict(zip(self.media["media_id"], self.media["title"]))
        self.countries = dict(zip(self.media["media_id"], self.media["country"]))
        self.covers = dict(zip(self.media["media_id"], self.media["cover_url"]))
        self.reverse_item = {v: k for k, v in self.item_index.items()}

        adult = (self.media["is_adult"].fillna(False).astype(bool)
                 if "is_adult" in self.media else
                 pd.Series(False, index=self.media.index))
        self.adult_ids = set(self.media.loc[adult, "media_id"].astype(int))
        # Mảng theo VỊ TRÍ trong item_index, để lọc thẳng trên vector điểm
        size = len(self.item_index)
        self.safe = np.ones(size, dtype=bool)
        self.country_at = np.full(size, "", dtype=object)
        for media_id, position in self.item_index.items():
            self.safe[position] = media_id not in self.adult_ids
            self.country_at[position] = self.countries.get(media_id) or ""

    def allowed(self, countries=None):
        """Mặt nạ vị trí được phép gợi: không 18+, đúng nước đã chọn."""
        if not countries:
            return self.safe
        return self.safe & np.isin(self.country_at, list(countries))

    def resolve_engine(self, engine):
        """Đổi `auto` thành engine thật; engine chọn tường minh giữ nguyên."""
        if engine != "auto" or self.auto_engine == "hybrid":
            return "hybrid" if engine == "auto" else engine
        if "auto" in self.towers:
            return "auto"
        return "feed" if "feed" in self.towers else "hybrid"

    def sample_users(self, n=5, min_history=20, max_history=200):
        """Vài người đọc có sẵn trong train (mã đã băm), cho chế độ demo."""
        pool = sorted(user for user, items in self.history.items()
                      if min_history <= len(items) <= max_history)
        if len(pool) <= n:
            return pool
        picks = np.linspace(0, len(pool) - 1, n).astype(int)
        return [pool[i] for i in picks]

    def history_cards(self, user_id, n=8):
        """Vài truyện người này đã đọc, không 18+. Ưu tiên bộ phổ biến: ít khả
        năng nhận ra một người cụ thể hơn là liệt kê những bộ hiếm."""
        popularity = self.model.popularity.scores
        positions = sorted((p for p in self.history.get(user_id, []) if self.safe[p]),
                           key=lambda p: -popularity[p])
        return [self._card(self.reverse_item[p]) for p in positions[:n]]

    def onboarding(self, n_options=12):
        positions = onboarding_grid(self.facets, self.media, self.item_index,
                                    n_options=n_options)
        return [self._card(self.reverse_item[p]) for p in positions]

    def _card(self, media_id):
        return {
            "media_id": int(media_id),
            "title": self.titles.get(media_id) or f"#{media_id}",
            "country": self.countries.get(media_id),
            "cover_url": self.covers.get(media_id),
        }

    def _tower_items(self, engine, user_id, history, allowed, blocked, k):
        """Gợi ý bằng hai tháp, kèm độ giống từng mặt để hiển thị.

        Hai tháp chấm bằng một vector 64 chiều nên bản thân nó không nói được
        "giống ở chỗ nào". Độ giống từng mặt tính từ `FacetModel` trên chính
        những truyện hai tháp đã chọn — tức lời giải thích là *hậu kiểm*, không
        phải phân rã điểm của mô hình.
        """
        tower = self.towers[engine]
        known = user_id if user_id in tower.user_index else None
        positions = masked_top_k(tower.scores(known, history), allowed,
                                 blocked, k)
        items = [self.reverse_item[int(p)] for p in positions]

        profile = self.facets.profile(history) if history else {}
        scored = (self.facets.score(profile, positions)
                  if profile else
                  {name: np.full(len(positions), np.nan)
                   for name in self.facets.names})
        facet_scores = {name: {int(p): float(values[row])
                               for row, p in enumerate(positions)}
                        for name, values in scored.items()}
        # Trọng số này chỉ để chọn mặt nào đem ra nói; hai tháp không dùng nó.
        weights = (self.model.user_weights(history) if history
                   else dict(self.model.base_weights))
        return items, {"facet_scores": facet_scores, "weights": weights}

    def _hybrid_items(self, user_id, history, profile, allowed, blocked, k):
        """Hệ hai tầng: coi truyện bị lọc như đã xem NGAY ở bước lấy ứng viên,
        để 400 ứng viên đều là truyện được phép gợi."""
        model = copy.copy(self.model)  # không sửa đối tượng dùng chung
        excluded = set(np.flatnonzero(~allowed).tolist()) | set(blocked)
        candidates = model._candidates
        model._candidates = lambda position, seen: candidates.__func__(
            model, position, seen | excluded)
        result = model.recommend(user_id, k=k, history=history,
                                 extra_profile=profile, return_detail=True)
        items, detail = result
        if not items:
            detail = {"facet_scores": {}, "weights": {}}
        return items, detail

    def recommend(self, user_id=None, picked_ids=None, top_k=10,
                  countries=None, engine="auto"):
        picked = [self.item_index[m] for m in (picked_ids or [])
                  if m in self.item_index]
        stored = self.history.get(user_id, []) if user_id else []
        history = stored or picked
        profile = profile_from_picks(self.facets, picked) if picked else None
        allowed = self.allowed(countries)
        blocked = set(history) | set(picked)

        engine = self.resolve_engine(engine)
        if engine in self.towers:
            items, detail = self._tower_items(engine, user_id, history,
                                              allowed, blocked, top_k)
        else:
            items, detail = self._hybrid_items(user_id, history, profile,
                                               allowed, blocked, top_k)
            engine = "hybrid"

        # Không lấy truyện 18+ làm mốc trong lời giải thích: tên nó sẽ hiện ra
        history_ids = [self.reverse_item[p] for p in history if self.safe[p]]
        verb = "đã đọc" if stored else "đã chọn"
        results = []
        for media_id in items:
            position = self.item_index.get(media_id)
            scores = {name: values.get(position)
                      for name, values in detail["facet_scores"].items()}
            card = self._card(media_id)
            card["reason"] = self.explainer.explain(
                media_id, history_ids, scores, detail["weights"], verb=verb)
            card["breakdown"] = self.explainer.facet_breakdown(
                scores, detail["weights"])
            results.append(card)
        # Chỉ hệ hai tầng thật sự chấm bằng trọng số mặt
        weights = detail["weights"] if engine == "hybrid" else {}
        return {"items": results, "facet_weights": weights, "engine": engine}


@lru_cache(maxsize=1)
def get_service(out_dir=str(DEFAULT_DIR)):
    return RecommenderService(out_dir)
