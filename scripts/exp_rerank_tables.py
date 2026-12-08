"""Dựng bảng đặc trưng cho các thử nghiệm cải tiến bộ xếp hạng (chỉ validation).

    python scripts/exp_rerank_tables.py --window 0.8
    python scripts/exp_rerank_tables.py --window 0.7
    python scripts/exp_rerank_tables.py --window 0.6

Cửa sổ 0.8 là cửa sổ chấm: một nhóm người cố định (`held`) không bao giờ được
dùng để học. Các cửa sổ sớm hơn chỉ cho thêm mẫu học. Mọi đặc trưng chỉ dùng
dòng có trước mốc của chính cửa sổ đó. Không đọc test. Không import torch hay
lightgbm (hai thư viện này đụng OpenMP với nhau).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from truyen_reco.models.knn import top_k_neighbours
from truyen_reco.models.rerank import (
    FEATURES,
    History,
    MultiSource,
    build_histories_with_confidence,
    ease_weights,
    item_content,
)

DATA = Path("data/processed")
OUT = Path("data/processed_v3/exp_rerank")
DAY = np.timedelta64(1, "D")
EXTRA = (
    # xu hướng nhiều cửa sổ và "đời" của truyện, suy từ chính lượt đọc
    "trend7", "trend30", "trend180", "ratio30", "growth", "first_seen",
    "median_lag", "drop_rate",
    # người đọc so với truyện
    "u_idle", "u_recent_n", "u_pop", "pop_gap", "u_item_age", "age_gap",
    # điểm theo lịch sử gần
    "knn_last1", "knn_last3", "ease_decay", "rp3_decay", "session", "ease_recent",
)
START = time.monotonic()


def log(message):
    print(f"[{time.monotonic() - START:5.0f}s] {message}", flush=True)


def load():
    index = json.loads((DATA / "index.json").read_text(encoding="utf-8"))
    item_index = {int(k): v for k, v in index["item_index"].items()}
    facets = np.load(DATA / "facets.npz")
    facets = {k[len("facet_"):]: facets[k] for k in facets.files
              if k.startswith("facet_")}
    media = pd.read_parquet(DATA / "media_core.parquet")
    train = pd.read_parquet(DATA / "train.parquet",
                            columns=["user", "media_id", "event_time", "confidence"])
    return item_index, facets, media, train, pd.Timestamp(index["cutoff"])


def split(train, item_index, window):
    """Cùng cách cắt với train_rerank.validation_split, thêm phần `held`."""
    main_cut = train["event_time"].quantile(0.8)
    after_main = train[train["event_time"] > main_cut]
    sizes = train.groupby("user").size()
    eligible = np.array(sorted(set(sizes[sizes >= 10].index)
                               & set(after_main["user"])))
    rng = np.random.default_rng(7)
    cold = rng.choice(eligible, min(700, len(eligible)), replace=False)
    held_new, cold = set(cold[:300]), set(cold)
    known = sorted(set(after_main["user"]) - cold)
    held_known = set(np.random.default_rng(11).choice(known, 1500, replace=False))

    cut = train["event_time"].quantile(window)
    horizon = train["event_time"].max() - main_cut
    before = train[train["event_time"] <= cut]
    after = train[(train["event_time"] > cut)
                  & (train["event_time"] <= cut + horizon)]
    fit = before[~before["user"].isin(cold)]
    histories = build_histories_with_confidence(fit, item_index)
    targets = (after[~after["user"].isin(cold)]
               .groupby("user")["media_id"].apply(set).to_dict())
    cases = []
    for user, items in sorted(targets.items()):
        held = user in held_known
        if user in histories and (window == 0.8 or not held):
            cases.append((user, "held_known" if held else "pool_known",
                          histories[user],
                          {item_index[m] for m in items if m in item_index}))
    # người đọc mới: 3 bộ đầu làm mồi, chỉ dùng dữ liệu tới hết cửa sổ
    seen = train[(train["user"].isin(cold))
                 & (train["event_time"] <= cut + horizon)]
    for user, frame in seen.groupby("user"):
        held = user in held_new
        if (held and window != 0.8) or len(frame) < 10:
            continue
        frame = frame.sort_values("event_time")
        frame = frame[frame["media_id"].isin(item_index.keys())]
        positions = frame["media_id"].map(item_index).to_numpy(np.int64)
        history = History(positions[:3], np.ones(3))
        times = frame["event_time"].to_numpy()[:3]
        cases.append((user, "held_new" if held else "pool_new", history,
                      set(positions[3:].tolist()), times))
    return fit, cut, cases


class Extra:
    """Đặc trưng mới; mọi thống kê học trên `fit` và các dòng trước mốc."""

    def __init__(self, model, fit, item_index, cut, users):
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
        grouped = pd.Series(lag).groupby(frame["pos"].to_numpy())
        first = np.zeros(n, np.float32)
        median = np.zeros(n, np.float32)
        top = grouped.quantile(0.95)
        mid = grouped.median()
        first[top.index] = top.to_numpy() / 365.0
        median[mid.index] = mid.to_numpy() / 365.0
        self.first, self.median = first, median
        self.times = {u: g.to_numpy() for u, g in
                      frame.groupby("user", sort=False)["t"]}

        log("  láng giềng theo đợt đọc 30 ngày")
        bucket = ((frame["t"] - pd.Timestamp("1970-01-01")).dt.days // 30)
        row = frame.groupby([frame["user"], bucket], sort=False).ngroup().to_numpy()
        sessions = sparse.csr_matrix(
            (np.ones(len(row), np.float32), (row, frame["pos"].to_numpy())),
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

        log("  danh sách bỏ dở trước mốc")
        raw = pd.read_parquet(DATA / "interactions.parquet",
                              columns=["user", "media_id", "status", "updated_at"],
                              filters=[("status", "!=", "PLANNING")])
        when = raw["updated_at"]
        if np.issubdtype(when.dtype, np.number):
            when = pd.to_datetime(when.where(when > 0), unit="s")
        raw = raw[(when <= cut).to_numpy()]
        position = raw["media_id"].map(item_index)
        raw = raw[position.notna().to_numpy()].assign(
            pos=position.dropna().astype(np.int64).to_numpy())
        dropped = raw["status"].to_numpy() == "DROPPED"
        total = np.bincount(raw["pos"], minlength=n)
        bad = np.bincount(raw["pos"][dropped], minlength=n)
        self.drop_rate = ((bad + 1.0) / (total + 12.0)).astype(np.float32)
        mine = raw[dropped & raw["user"].isin(users).to_numpy()]
        self.dropped = {u: g.to_numpy() for u, g in mine.groupby("user")["pos"]}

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
        out[:, col["drop_rate"]] = self.drop_rate[ids]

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=float, required=True)
    parser.add_argument("--per-source", type=int, default=150)
    parser.add_argument("--tag", default="")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--ease-reg", type=float, default=800.0)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--max-pool", type=int, default=10**9,
                        help="giới hạn số người đã biết dùng để học (bộ lớn)")
    args = parser.parse_args()
    globals().update(DATA=args.data, OUT=args.out)
    OUT.mkdir(parents=True, exist_ok=True)

    item_index, facets, media, train, test_cut = load()
    content = item_content(facets, media, item_index, test_cut.year)
    fit, cut, cases = split(train, item_index, args.window)
    log(f"cửa sổ {args.window}: mốc {cut:%Y-%m-%d}, {len(cases):,} người")
    model = MultiSource(ease_reg=args.ease_reg, per_source=args.per_source).fit(
        fit, item_index, cut, content, log=log)
    pool = [i for i, c in enumerate(cases) if c[1] == "pool_known"]
    if len(pool) > args.max_pool:
        gone = set(np.random.default_rng(5).permutation(pool)[args.max_pool:].tolist())
        cases = [c for i, c in enumerate(cases) if i not in gone]
    users = {c[0] for c in cases}
    extra = Extra(model, fit, item_index, cut, users)

    rng = np.random.default_rng(0)
    parts = {}
    for case in cases:
        user, kind, history, target = case[:4]
        times = case[4] if len(case) > 4 else extra.times[user][-len(history.positions):]
        ids, table, _ = model.candidates(history)
        if not len(ids) or not target:
            continue
        label = np.fromiter((i in target for i in ids), bool, len(ids))
        keep = np.arange(len(ids))
        if kind.startswith("pool"):
            if not label.any():
                continue
            wrong = np.flatnonzero(~label)
            keep = np.concatenate([
                np.flatnonzero(label),
                rng.choice(wrong, min(500, len(wrong)), replace=False)])
        # BẮT BUỘC xáo: LightGBM phá hoà theo thứ tự dòng
        keep = rng.permutation(keep)
        more = extra.table(history, ids[keep], times)
        gone = np.isin(ids[keep], extra.dropped.get(user, []))
        part = parts.setdefault(kind, {k: [] for k in
                                       ("x", "y", "drop", "size", "total")})
        part["x"].append(np.hstack([table[keep], more]).astype(np.float32))
        part["y"].append(label[keep])
        part["drop"].append(gone)
        part["size"].append(len(keep))
        part["total"].append(len(target))

    saved = {"names": np.array(list(FEATURES) + list(EXTRA))}
    for kind, part in parts.items():
        saved[f"{kind}|x"] = np.vstack(part["x"])
        saved[f"{kind}|y"] = np.concatenate(part["y"])
        saved[f"{kind}|drop"] = np.concatenate(part["drop"])
        saved[f"{kind}|size"] = np.array(part["size"])
        saved[f"{kind}|total"] = np.array(part["total"])
        log(f"  {kind}: {len(part['size']):,} người, {saved[f'{kind}|x'].shape[0]:,} dòng")
    np.savez(OUT / f"table_{int(args.window * 100)}{args.tag}.npz", **saved)
    log("xong")


if __name__ == "__main__":
    main()
