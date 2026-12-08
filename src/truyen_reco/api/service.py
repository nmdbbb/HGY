"""Nạp artifact một lần và phục vụ gợi ý kèm lý do."""

import copy
import json
import os
import pickle
import warnings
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
from truyen_reco.models.new_titles import ContentToALS
from truyen_reco.models.rerank import (
    History,
    build_histories_with_confidence,
    discovery_scores,
    ranked_candidates,
)
from truyen_reco.models.two_tower import RoutedTwoTower, ServedTwoTower

DEFAULT_DIR = Path(os.environ.get("TRUYEN_RECO_ARTIFACTS", "data/processed"))

# Các engine là những đánh đổi khác nhau, không phải mức "chất lượng":
#   feed      hai tháp có đầu độ phổ biến theo thời điểm.
#   discover  hai tháp không có đầu đó, nên chấm được cả truyện chưa ai đọc.
#   gated     hai tháp, mỗi người một mức thích-truyện-phổ-biến riêng.
#   hybrid    hai tầng: ứng viên từ ALS (người mới: độ phổ biến) rồi xếp lại
#             theo bốn mặt nội dung.
#   rerank    ứng viên từ nhiều nguồn rồi LambdaRank xếp lại
#             (scripts/train_rerank.py); chính xác nhất trong các phép đo.
#   auto      mặc định, đi theo AUTO_ENGINE bên dưới.
# Không ghi số đo ở đây: số và nguồn của chúng nằm ở docs/report/muc-danh-gia.md.
ENGINES = ("auto", "rerank", "feed", "discover", "gated", "hybrid")
TOWER_ENGINES = ("feed", "discover", "gated")

# MỘT CHỖ DUY NHẤT quyết định `auto` đi đâu.
#   "rerank"  (mặc định khi có mô hình) hệ xếp hạng nhiều nguồn.
#   "hybrid"  (mặc định khi chưa có) hệ hai tầng. Trọng số feed/gated đã lưu được học theo
#             công thức cũ; sau khi sửa cách chấm lúc phục vụ (M2) chúng kém đi,
#             nên chưa dùng làm mặc định.
#   "routed"  `feed` cho người chưa có lịch sử, `gated` cho người đã có. Đổi sang
#             giá trị này khi đã có trọng số huấn luyện lại và O2 chấm đạt.
# Đổi mà không sửa code: biến môi trường TRUYEN_RECO_AUTO_ENGINE.
AUTO_ENGINES = ("rerank", "hybrid", "routed")
AUTO_ENGINE = os.environ.get("TRUYEN_RECO_AUTO_ENGINE")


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


def matches_train(sources, train, item_index):
    """Mô hình có học đúng trên tập train này không: cùng danh mục, và mỗi
    truyện có đúng số người đọc đó. Lệch chỉ số thì gợi ý sai mà không lỗi."""
    pairs = train[["user", "media_id"]].drop_duplicates()
    positions = pairs["media_id"].map(item_index).dropna().astype(int)
    counts = np.bincount(positions, minlength=len(item_index))
    return (len(sources.counts) == len(counts)
            and bool(np.array_equal(sources.counts, counts)))


class RecommenderService:
    def __init__(self, out_dir=DEFAULT_DIR, auto_engine=AUTO_ENGINE):
        if auto_engine is not None and auto_engine not in AUTO_ENGINES:
            raise ValueError(f"auto_engine phải là một trong {AUTO_ENGINES}")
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

        # Hệ xếp hạng nhiều nguồn. Tệp pickle do chính train_rerank.py ghi ra;
        # chỉ nạp tệp mình tạo, không nạp tệp từ người khác.
        self.rerank = None
        model_path = Path(os.environ.get("TRUYEN_RECO_RERANK",
                                         out_dir / "rerank" / "model.pkl"))
        if model_path.exists():
            with open(model_path, "rb") as handle:
                blob = pickle.load(handle)
            if matches_train(blob["sources"], train, self.item_index):
                self.rerank = blob
            else:
                warnings.warn(
                    f"{model_path} học trên dữ liệu khác thư mục đang phục vụ; "
                    "bỏ qua. Chạy lại scripts/train_rerank.py.", stacklevel=2)
        if self.rerank:
            self.rerank_history = build_histories_with_confidence(
                train, self.item_index)
            # Làn truyện mới: chỉ những truyện chưa có lượt đọc nào trong train
            known = np.zeros(len(self.item_index), dtype=bool)
            known[train["media_id"].map(self.item_index).dropna().astype(int)] = True
            content = np.hstack([self.facet_vectors["theme"],
                                 self.facet_vectors["creator"]])
            self.read_counts = np.bincount(
                train["media_id"].map(self.item_index).dropna().astype(int),
                minlength=len(self.item_index))
            self.new_titles = ContentToALS(
                content, self.rerank["sources"].als_items, known)
            # Truyện mới chưa được người đọc nào sàng lọc: loại thêm Ecchi, vì
            # nhãn 18+ của nguồn không bắt hết bìa gợi cảm
            self.new_lane_ok = np.ones(len(self.item_index), dtype=bool)
            for row in self.media.itertuples(index=False):
                position = self.item_index.get(row.media_id)
                if position is not None and "Ecchi" in row.genres:
                    self.new_lane_ok[position] = False
        self.auto_engine = auto_engine or ("rerank" if self.rerank else "hybrid")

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
        if self.auto_engine == "rerank":
            return "rerank" if self.rerank else "hybrid"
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

    def _rerank_items(self, user_id, history, allowed, blocked, k,
                      discovery=0.0):
        """Xếp hạng nhiều nguồn. Lý do là truyện trong lịch sử có nhiều người
        đọc chung nhất với truyện được gợi (đúng tín hiệu nguồn láng giềng)."""
        sources, extra_features = self.rerank["sources"], self.rerank.get("extra")
        past = self.rerank_history.get(user_id)
        times = known = None
        if past is None:
            past = History(np.asarray(history, dtype=np.int64),
                           np.ones(len(history)))
        elif extra_features is not None:
            times = extra_features.times[user_id][-len(past.positions):]
            known = user_id
        ids, scores = ranked_candidates(self.rerank, past, times, known,
                                        blocked=blocked, allowed=allowed)
        if len(ids) < k:  # bộ lọc hẹp: bù bằng truyện phổ biến được phép
            extra = masked_top_k(sources.pop_score, allowed,
                                 blocked | set(ids.tolist()), k - len(ids))
        else:
            extra = np.zeros(0, dtype=int)
        order = ids
        if len(ids):
            if discovery > 0:
                scores = discovery_scores(scores, self.read_counts[ids],
                                          discovery)
            order = ids[np.argsort(-scores, kind="stable")]
        positions = np.concatenate([order[:k], extra]).astype(int)

        profile = self.facets.profile(history) if history else {}
        scored = (self.facets.score(profile, positions) if profile else
                  {name: np.full(len(positions), np.nan)
                   for name in self.facets.names})
        facet_scores = {name: {int(p): float(v[i])
                               for i, p in enumerate(positions)}
                        for name, v in scored.items()}
        anchors = {}
        safe_history = [p for p in history if self.safe[p]]
        if safe_history:
            shared = sources.knn[safe_history][:, positions].toarray()
            for column, position in enumerate(positions):
                row = int(shared[:, column].argmax())
                if shared[row, column] > 0:
                    anchors[int(position)] = safe_history[row]
        items = [self.reverse_item[int(p)] for p in positions]
        weights = (self.model.user_weights(history) if history
                   else dict(self.model.base_weights))
        return items, {"facet_scores": facet_scores, "weights": weights,
                       "anchors": anchors}

    def recommend_new(self, user_id=None, picked_ids=None, top_k=6,
                      countries=None):
        """Làn riêng cho truyện chưa ai đọc: không thể so với truyện cũ bằng
        cùng một điểm, nên hiển thị tách khỏi danh sách chính."""
        if not self.rerank:
            return []
        picked = [self.item_index[m] for m in (picked_ids or [])
                  if m in self.item_index]
        stored = self.history.get(user_id, []) if user_id else []
        history = stored or picked
        if not history:
            return []
        past = self.rerank_history.get(user_id) if stored else None
        if past is None:
            past = History(np.asarray(history, dtype=np.int64),
                           np.ones(len(history)))
        scores = self.new_titles.scores(self.rerank["sources"].als_user(past))
        allowed = (self.allowed(countries) & self.new_titles.new
                   & self.new_lane_ok)
        positions = masked_top_k(scores, allowed, set(history), top_k)

        theme = self.facet_vectors["theme"]
        theme = theme / np.maximum(np.linalg.norm(theme, axis=1), 1e-9)[:, None]
        safe_history = [p for p in history if self.safe[p]]
        verb = "đã đọc" if stored else "đã chọn"
        cards = []
        for position in positions:
            card = self._card(self.reverse_item[int(position)])
            if safe_history:
                anchor = safe_history[int(np.argmax(theme[safe_history]
                                                    @ theme[position]))]
                title = self.titles.get(self.reverse_item[anchor])
                card["reason"] = f"Chủ đề gần với “{title}” (bạn {verb})."
            else:
                card["reason"] = "Hợp với gu đọc của bạn."
            cards.append(card)
        return cards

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
                  countries=None, engine="auto", discovery=0.0):
        """discovery > 0 đẩy truyện ít người đọc lên (chỉ với `rerank`)."""
        picked = [self.item_index[m] for m in (picked_ids or [])
                  if m in self.item_index]
        stored = self.history.get(user_id, []) if user_id else []
        history = stored or picked
        profile = profile_from_picks(self.facets, picked) if picked else None
        allowed = self.allowed(countries)
        blocked = set(history) | set(picked)

        engine = self.resolve_engine(engine)
        if engine == "rerank" and self.rerank:
            items, detail = self._rerank_items(user_id, history, allowed,
                                               blocked, top_k, discovery)
        elif engine in self.towers:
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
            anchor = detail.get("anchors", {}).get(position)
            if anchor is not None:
                title = self.titles.get(self.reverse_item[anchor])
                card["reason"] = (f"Nhiều người đọc “{title}” (bạn {verb}) "
                                  "cũng đọc bộ này.")
            card["breakdown"] = self.explainer.facet_breakdown(
                scores, detail["weights"])
            results.append(card)
        # Chỉ hệ hai tầng thật sự chấm bằng trọng số mặt
        weights = detail["weights"] if engine == "hybrid" else {}
        return {"items": results, "facet_weights": weights, "engine": engine}


@lru_cache(maxsize=1)
def get_service(out_dir=str(DEFAULT_DIR)):
    return RecommenderService(out_dir)
