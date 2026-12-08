"""Hệ hai tầng nhiều nguồn: sinh ứng viên rồi học cách xếp hạng.

Tầng 1 lấy hợp top-N của nhiều nguồn rẻ và bổ khuyết nhau (ALS, láng giềng
mục, láng giềng của các bộ đọc gần đây, EASE, RP3beta, đang nổi, phổ biến).
Tầng 2 là LightGBM LambdaRank trên điểm của các nguồn cộng vài đặc trưng nội
dung tĩnh. Mô hình xếp hạng được học trên **validation cắt từ cuối train**,
không bao giờ nhìn test.

Không dùng trường nào chụp lúc crawl (popularity, mean_score, trạng thái phát
hành) để tránh rò rỉ L2.

Tài liệu: Steck 2019 (EASE), Paudel và cộng sự 2017 (RP3beta), Burges 2010
(LambdaRank).
"""

from collections import namedtuple

import numpy as np
import pandas as pd
from scipy import sparse

from truyen_reco.models.collaborative import ALS
from truyen_reco.models.knn import top_k_neighbours

SOURCES = ("als", "knn", "recent", "ease", "rp3", "trend", "pop")
FEATURES = (
    [f"{s}_score" for s in SOURCES] + [f"{s}_rank" for s in SOURCES]
    + ["theme_sim", "creator_sim", "art_sim", "country_share", "age",
       "log_count", "trend_ratio", "history_len"]
)

History = namedtuple("History", "positions confidence")


class TreeEnsemble:
    """Chấm điểm một mô hình cây đã học bằng LightGBM, chỉ cần numpy.

    Phục vụ không nạp `lightgbm`: trên macOS, thư viện OpenMP của nó và của
    torch đụng nhau trong cùng một tiến trình (sập hoặc treo).
    """

    def __init__(self, dump):
        """dump: kết quả `Booster.dump_model()`."""
        feature, threshold, left, right, value, roots = [], [], [], [], [], []

        def add(node):
            index = len(feature)
            for column in (feature, threshold, left, right, value):
                column.append(0)
            if "leaf_value" in node:
                feature[index] = -1
                value[index] = node["leaf_value"]
            else:
                if node["decision_type"] != "<=":
                    raise ValueError("chỉ hỗ trợ chia ngưỡng số")
                feature[index] = node["split_feature"]
                threshold[index] = node["threshold"]
                left[index] = add(node["left_child"])
                right[index] = add(node["right_child"])
            return index

        for tree in dump["tree_info"]:
            roots.append(add(tree["tree_structure"]))
        self.feature = np.asarray(feature, np.int32)
        self.threshold = np.asarray(threshold, np.float64)
        self.left = np.asarray(left, np.int32)
        self.right = np.asarray(right, np.int32)
        self.value = np.asarray(value, np.float64)
        self.roots = np.asarray(roots, np.int32)

    def predict(self, table):
        table = np.asarray(table, np.float64)
        node = np.tile(self.roots, (len(table), 1))
        rows = np.arange(len(table))[:, None]
        while True:
            feature = self.feature[node]
            inner = feature >= 0
            if not inner.any():
                return self.value[node].sum(axis=1)
            go_left = table[rows, np.maximum(feature, 0)] <= self.threshold[node]
            step = np.where(go_left, self.left[node], self.right[node])
            node = np.where(inner, step, node)


def discovery_scores(scores, counts, strength):
    """Trộn điểm xếp hạng với độ hiếm: strength = 0 giữ nguyên thứ tự.

    Cả hai được chuẩn hoá trong tập ứng viên của từng người, nên một mức
    strength có cùng ý nghĩa cho mọi người.
    """
    def standard(values):
        values = np.asarray(values, np.float64)
        return (values - values.mean()) / max(values.std(), 1e-9)

    return standard(scores) - strength * standard(np.log1p(counts))


def unit_rows(matrix):
    matrix = np.asarray(matrix, dtype=np.float32)
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norm, 1e-9)


def build_histories_with_confidence(frame, item_index):
    """user -> History, sắp theo thời gian (bộ cũ trước)."""
    frame = frame.sort_values("event_time")
    positions = frame["media_id"].map(item_index)
    frame = frame[positions.notna()]
    positions = positions.dropna().astype(np.int64).to_numpy()
    confidence = frame["confidence"].to_numpy(dtype=np.float64)
    out = {}
    for user, rows in frame.groupby("user", sort=False).indices.items():
        out[user] = History(positions[rows], confidence[rows])
    return out


def ease_weights(matrix, items, reg):
    """EASE (Steck 2019) trên các truyện trong `items`, nghiệm đóng."""
    sub = matrix[:, items].astype(np.float32)
    gram = (sub.T @ sub).toarray()
    gram[np.diag_indices_from(gram)] += reg
    inverse = np.linalg.inv(gram)
    weights = -inverse / np.diag(inverse)
    np.fill_diagonal(weights, 0.0)
    return weights.astype(np.float32)


def rp3_weights(matrix, alpha=0.8, beta=0.4, top=200, block=1024):
    """RP3beta: bước ngẫu nhiên mục -> người -> mục, phạt mục phổ biến."""
    matrix = matrix.astype(np.float32).tocsr()
    user_degree = np.asarray(matrix.sum(axis=1)).ravel()
    item_degree = np.asarray(matrix.sum(axis=0)).ravel()
    to_item = sparse.diags(
        1.0 / np.maximum(user_degree, 1) ** alpha) @ matrix
    to_user = (sparse.diags(
        1.0 / np.maximum(item_degree, 1) ** alpha) @ matrix.T).tocsr()
    penalty = np.where(item_degree > 0,
                       1.0 / np.maximum(item_degree, 1) ** beta, 0.0)
    n_items = matrix.shape[1]
    indptr, indices, values = [0], [], []
    for start in range(0, n_items, block):
        walk = (to_user[start:start + block] @ to_item).toarray() * penalty
        for row, line in enumerate(walk):
            line[start + row] = 0.0
            picked = np.argpartition(-line, top)[:top]
            picked = picked[line[picked] > 0]
            total = line[picked].sum()
            indices.append(picked.astype(np.int32))
            values.append((line[picked] / max(total, 1e-12)).astype(np.float32))
            indptr.append(indptr[-1] + len(picked))
    return sparse.csr_matrix(
        (np.concatenate(values), np.concatenate(indices), indptr),
        shape=(n_items, n_items))


class MultiSource:
    """Các nguồn chấm điểm học trên một tập `fit` duy nhất."""

    def __init__(self, ease_items=6000, ease_reg=500.0, rp3_alpha=0.8,
                 rp3_beta=0.4, per_source=150):
        self.ease_items_n = ease_items
        self.ease_reg = ease_reg
        self.rp3_alpha = rp3_alpha
        self.rp3_beta = rp3_beta
        self.per_source = per_source

    def fit(self, frame, item_index, cutoff, content, log=print):
        """content: dict có theme/creator/art (ma trận mục), country, age."""
        n_items = len(item_index)
        self.content = content
        histories = build_histories_with_confidence(frame, item_index)
        rows = np.concatenate([np.full(len(h.positions), i)
                               for i, h in enumerate(histories.values())])
        cols = np.concatenate([h.positions for h in histories.values()])
        conf = np.concatenate([h.confidence for h in histories.values()])
        shape = (len(histories), n_items)
        weighted = sparse.csr_matrix((conf, (rows, cols)), shape=shape)
        binary = sparse.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=shape)
        binary.data[:] = 1.0

        counts = np.asarray(binary.sum(axis=0)).ravel()
        recent = frame[(frame["event_time"] > cutoff - np.timedelta64(60, "D"))
                       & (frame["event_time"] <= cutoff)]
        recent_pos = recent["media_id"].map(item_index).dropna().astype(int)
        trend = np.bincount(recent_pos, minlength=n_items).astype(np.float64)
        self.counts, self.trend = counts, trend
        self.pop_score = (np.log1p(counts) / np.log1p(counts.max())
                          ).astype(np.float32)
        self.trend_score = (np.log1p(trend) / np.log1p(max(trend.max(), 1))
                            ).astype(np.float32)
        log("  ALS...")
        self.als = ALS(factors=64, iterations=15).fit(weighted)
        self.als_items = self.als.item_factors
        self.als_gram = (self.als_items.T @ self.als_items
                         + self.als.regularization * np.eye(self.als.factors))
        log("  láng giềng mục...")
        self.knn = top_k_neighbours(binary, k=500, shrink=0.0)
        log("  EASE...")
        top = np.argsort(-counts, kind="stable")[:self.ease_items_n]
        self.ease_ids = top
        self.ease_row = np.full(n_items, -1)
        self.ease_row[top] = np.arange(len(top))
        self.ease = ease_weights(binary, top, self.ease_reg)
        log("  RP3beta...")
        self.rp3 = rp3_weights(binary, self.rp3_alpha, self.rp3_beta)
        return self

    # ------------------------------------------------------------ chấm điểm
    def als_user(self, history):
        """Vector người gấp từ lịch sử, giữ nguyên vector truyện của ALS."""
        factors = self.als_items[history.positions]
        confidence = 1.0 + self.als.alpha * history.confidence
        left = self.als_gram + factors.T @ ((confidence - 1)[:, None] * factors)
        user = np.linalg.solve(left, factors.T @ confidence)
        return user

    def _als_scores(self, history):
        return (self.als_items @ self.als_user(history)).astype(np.float32)

    def _knn_scores(self, positions, weights=None):
        block = self.knn[positions]
        if weights is None:
            return np.asarray(block.sum(axis=0), dtype=np.float32).ravel()
        return np.asarray(block.T @ weights, dtype=np.float32).ravel()

    def scores(self, history):
        """dict nguồn -> vector điểm trên toàn danh mục."""
        n_items = len(self.counts)
        out = {"pop": self.pop_score, "trend": self.trend_score}
        if len(history.positions) == 0:
            zero = np.zeros(n_items, dtype=np.float32)
            out.update({name: zero for name in
                        ("als", "knn", "recent", "ease", "rp3")})
            return out
        positions = history.positions
        out["als"] = self._als_scores(history)
        out["knn"] = self._knn_scores(positions)
        last = positions[-10:]
        out["recent"] = self._knn_scores(
            last, (0.7 ** np.arange(len(last) - 1, -1, -1)).astype(np.float32))
        ease = np.zeros(n_items, dtype=np.float32)
        rows = self.ease_row[positions]
        rows = rows[rows >= 0]
        if len(rows):
            ease[self.ease_ids] = self.ease[rows].sum(axis=0)
        out["ease"] = ease
        out["rp3"] = np.asarray(
            self.rp3[positions].sum(axis=0), dtype=np.float32).ravel()
        return out

    def candidates(self, history, blocked=(), allowed=None):
        """Trả (vị trí ứng viên, ma trận đặc trưng theo FEATURES, điểm nguồn)."""
        scores = self.scores(history)
        n_items = len(self.counts)
        mask = np.ones(n_items, dtype=bool) if allowed is None else allowed.copy()
        mask[history.positions] = False
        if len(blocked):
            mask[np.asarray(list(blocked), dtype=int)] = False
        picked, masked = [], {}
        for name in SOURCES:
            values = np.where(mask, scores[name], -np.inf)
            masked[name] = values
            size = min(self.per_source, int(mask.sum()))
            top = np.argpartition(-values, size - 1)[:size]
            picked.append(top[values[top] > 0])
        ids = np.unique(np.concatenate(picked))
        if not len(ids):
            return ids, np.zeros((0, len(FEATURES)), np.float32), {}

        table = np.zeros((len(ids), len(FEATURES)), dtype=np.float32)
        for column, name in enumerate(SOURCES):
            values = scores[name][ids]
            peak = np.abs(values).max()
            table[:, column] = values / peak if peak > 0 else 0.0
            order = np.argsort(-values, kind="stable")
            rank = np.empty(len(ids), dtype=np.float32)
            rank[order] = np.arange(len(ids))
            table[:, len(SOURCES) + column] = (
                1.0 / (1.0 + rank / 10.0) if peak > 0 else 0.0)
        base = 2 * len(SOURCES)
        recent = history.positions[-50:]
        for offset, name in enumerate(("theme", "creator", "art")):
            if len(recent):
                matrix = self.content[name]
                profile = matrix[history.positions].mean(axis=0)
                norm = np.linalg.norm(profile)
                if norm > 0:
                    table[:, base + offset] = matrix[ids] @ (profile / norm)
        if len(history.positions):
            country = self.content["country"]
            share = np.bincount(country[history.positions], minlength=8)
            table[:, base + 3] = share[country[ids]] / len(history.positions)
        table[:, base + 4] = self.content["age"][ids]
        table[:, base + 5] = self.pop_score[ids]
        table[:, base + 6] = self.trend[ids] / (self.counts[ids] + 5.0)
        table[:, base + 7] = np.log1p(len(history.positions))
        return ids, table, {name: scores[name][ids] for name in SOURCES}


def item_content(facets, media, item_index, reference_year):
    """Đặc trưng nội dung tĩnh, xếp theo vị trí truyện."""
    order = sorted(item_index, key=item_index.get)
    media = media.set_index("media_id").loc[order]
    column = "country" if "country" in media else "country_of_origin"
    codes = {c: i + 1 for i, c in
             enumerate(sorted(media[column].dropna().unique())[:7])}
    year = media["start_year"].fillna(reference_year).to_numpy(float)
    return {
        "theme": unit_rows(facets["theme"]),
        "creator": unit_rows(facets["creator"]),
        "art": unit_rows(facets["art"]),
        "country": media[column].map(codes).fillna(0).astype(int).to_numpy(),
        "age": (np.clip(reference_year - year, 0, 60) / 10).astype(np.float32),
    }


EXTRA = (
    # xu hướng nhiều cửa sổ và "đời" của truyện, suy từ chính lượt đọc
    "trend7", "trend30", "trend180", "ratio30", "growth", "first_seen",
    "median_lag",
    # người đọc so với truyện
    "u_idle", "u_recent_n", "u_pop", "pop_gap", "u_item_age", "age_gap",
    # điểm theo lịch sử gần
    "knn_last1", "knn_last3", "ease_decay", "rp3_decay", "session", "ease_recent",
)
UNDATED_BEFORE = np.datetime64("1990-01-01")
DAY = np.timedelta64(1, "D")


def dropped_before(path, item_index, cutoff, users=None):
    """user -> vị trí truyện đã bỏ dở, theo các dòng cập nhật trước mốc."""
    raw = pd.read_parquet(path, columns=["user", "media_id", "updated_at"],
                          filters=[("status", "==", "DROPPED")])
    when = raw["updated_at"]
    if np.issubdtype(when.dtype, np.number):
        when = pd.to_datetime(when.where(when > 0), unit="s")
    raw = raw[(when <= cutoff).to_numpy()]
    if users is not None:
        raw = raw[raw["user"].isin(users)]
    position = raw["media_id"].map(item_index)
    raw = raw[position.notna().to_numpy()].assign(
        pos=position.dropna().astype(np.int64).to_numpy())
    return {u: g.to_numpy() for u, g in raw.groupby("user")["pos"]}


class ExtraFeatures:
    """Đặc trưng ngoài 22 đặc trưng gốc; chỉ dùng các dòng trước mốc.

    `dropped`: user -> vị trí các truyện người đó đã bỏ dở trước mốc.
    """

    def __init__(self, model, fit, item_index, cut, dropped=None, log=print):
        n = len(item_index)
        self.n, self.cut, self.model = n, np.datetime64(cut), model
        pos = fit["media_id"].map(item_index)
        keep = pos.notna().to_numpy()
        frame = pd.DataFrame({
            "user": fit["user"].to_numpy()[keep],
            "pos": pos.to_numpy()[keep].astype(np.int64),
            "t": fit["event_time"].to_numpy()[keep],
        }).sort_values(["user", "t"], kind="stable")
        lag = (self.cut - frame["t"].to_numpy()) / DAY
        self.windows = {}
        for days in (7, 30, 60, 180):
            self.windows[days] = np.bincount(
                frame["pos"][lag <= days], minlength=n).astype(np.float32)
        # dòng thiếu ngày mang mốc mặc định 1970: không dùng để suy tuổi truyện
        dated = (frame["t"] >= UNDATED_BEFORE).to_numpy()
        grouped = pd.Series(lag[dated]).groupby(frame["pos"].to_numpy()[dated])
        top = grouped.quantile(0.95) / 365.0
        mid = grouped.median() / 365.0
        # truyện chỉ có dòng thiếu ngày nhận giá trị điển hình, không phải 0
        seen = np.bincount(frame["pos"], minlength=n) > 0
        self.first = np.zeros(n, np.float32)
        self.median = np.zeros(n, np.float32)
        for out, values in ((self.first, top), (self.median, mid)):
            if len(values):
                out[seen] = values.median()
            out[values.index] = values.to_numpy()
        self.times = {u: g.to_numpy() for u, g in
                      frame.groupby("user", sort=False)["t"]}

        log("  láng giềng theo đợt đọc 30 ngày")
        known = frame[dated]
        bucket = ((known["t"] - pd.Timestamp("1970-01-01")).dt.days // 30)
        row = known.groupby([known["user"], bucket], sort=False).ngroup().to_numpy()
        sessions = sparse.csr_matrix(
            (np.ones(len(row), np.float32), (row, known["pos"].to_numpy())),
            shape=(row.max() + 1, n))
        sessions.data[:] = 1.0
        self.session = top_k_neighbours(sessions, k=200, shrink=10.0)

        log("  EASE trên hai năm gần nhất")
        new = frame[lag <= 730]
        codes = pd.factorize(new["user"])[0]
        binary = sparse.csr_matrix(
            (np.ones(len(new), np.float32), (codes, new["pos"].to_numpy())),
            shape=(codes.max() + 1, n))
        binary.data[:] = 1.0
        counts = np.asarray(binary.sum(axis=0)).ravel()
        self.recent_ids = np.argsort(-counts, kind="stable")[:6000]
        self.recent_row = np.full(n, -1)
        self.recent_row[self.recent_ids] = np.arange(len(self.recent_ids))
        self.recent_ease = ease_weights(binary, self.recent_ids, 300.0)

        self.dropped = dropped or {}

    def table(self, history, ids, times):
        n = len(ids)
        out = np.zeros((n, len(EXTRA)), np.float32)
        col = {name: i for i, name in enumerate(EXTRA)}
        counts = self.model.counts[ids]
        for days in (7, 30, 180):
            values = self.windows[days]
            out[:, col[f"trend{days}"]] = (np.log1p(values[ids])
                                           / np.log1p(max(values.max(), 1)))
        recent30, recent60 = self.windows[30][ids], self.windows[60][ids]
        out[:, col["ratio30"]] = recent30 / (counts + 5.0)
        out[:, col["growth"]] = recent30 / (recent60 - recent30 + 5.0)
        out[:, col["first_seen"]] = self.first[ids]
        out[:, col["median_lag"]] = self.median[ids]

        positions = history.positions
        lag = (self.cut - times) / DAY
        lag = np.maximum(lag, 0.0)
        out[:, col["u_idle"]] = np.log1p(lag.min())
        out[:, col["u_recent_n"]] = np.log1p((lag <= 90).sum())
        pop = self.model.pop_score
        out[:, col["u_pop"]] = pop[positions].mean()
        out[:, col["pop_gap"]] = pop[ids] - pop[positions].mean()
        out[:, col["u_item_age"]] = self.first[positions].mean()
        out[:, col["age_gap"]] = self.first[ids] - self.first[positions].mean()

        def put(name, vector):
            values = vector[ids]
            peak = np.abs(values).max()
            if peak > 0:
                out[:, col[name]] = values / peak

        def total(matrix, rows, weights=None):
            block = matrix[rows]
            if weights is None:
                return np.asarray(block.sum(axis=0)).ravel()
            return np.asarray(block.T @ weights).ravel()

        put("knn_last1", total(self.model.knn, positions[-1:]))
        put("knn_last3", total(self.model.knn, positions[-3:]))
        # trọng số giảm một nửa sau 180 ngày, tính từ lần thêm mới nhất
        weight = (0.5 ** ((lag - lag.min()) / 180.0)).astype(np.float32)
        rows = self.model.ease_row[positions]
        if (rows >= 0).any():
            vector = np.zeros(self.n, np.float32)
            vector[self.model.ease_ids] = weight[rows >= 0] @ self.model.ease[rows[rows >= 0]]
            put("ease_decay", vector)
        put("rp3_decay", total(self.model.rp3, positions, weight))
        put("session", total(self.session, positions[-50:], weight[-50:]))
        rows = self.recent_row[positions]
        rows = rows[rows >= 0]
        if len(rows):
            vector = np.zeros(self.n, np.float32)
            vector[self.recent_ids] = self.recent_ease[rows].sum(axis=0)
            put("ease_recent", vector)
        return out


class Ensemble:
    """Tổng điểm vài mô hình cây trên một tập cột của bảng đặc trưng đầy đủ."""

    def __init__(self, forests, columns):
        self.forests = list(forests)
        self.columns = list(columns)

    def predict(self, table):
        table = table[:, self.columns]
        return sum(f.predict(table) for f in self.forests)


def ranked_candidates(blob, history, times=None, user=None, blocked=(),
                      allowed=None):
    """(ứng viên, điểm) của một gói phục vụ, có hoặc không có đặc trưng mở rộng.

    `times`: thời điểm thêm của từng truyện trong lịch sử; None = vừa chọn.
    `user`: người đã có lịch sử, để chặn truyện họ đã bỏ dở.
    """
    sources, ranker, extra = blob["sources"], blob["ranker"], blob.get("extra")
    ids, table, _ = sources.candidates(history, blocked=blocked, allowed=allowed)
    if not len(ids):
        return ids, np.zeros(0)
    if not len(history.positions):
        return ids, sources.pop_score[ids].astype(np.float64)
    if extra is not None:
        if times is None:
            times = np.full(len(history.positions), extra.cut)
        table = np.hstack([table, extra.table(history, ids, times)])
    scores = ranker.predict(table)
    if extra is not None and blob.get("block") and user is not None:
        gone = np.isin(ids, extra.dropped.get(user, []))
        ids, scores = ids[~gone], scores[~gone]
    return ids, scores
