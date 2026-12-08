"""Bộ chỉ số mở rộng trên test (THĂM DÒ: không được chỉnh gì theo kết quả).

    python scripts/eval_metrics_suite.py
    python scripts/eval_metrics_suite.py --model moi=data/processed_v3/x/model.pkl
    python scripts/eval_metrics_suite.py --recs moi=data/processed_v3/x/top50.npz

`--model` nhận gói phục vụ {"sources": MultiSource, "ranker": TreeEnsemble};
gói đầu tiên là "rerank" hiện tại, cũng cấp pop/ALS/EASE/RP3beta. `--recs` dành
cho mô hình có đặc trưng riêng: npz gồm `users` (chuỗi) và `items` (n × 50, vị
trí theo index.json, xếp từ cao xuống), chỉ để cục bộ. Kết quả ghi ra chỉ gồm
số gộp. Không import torch hay lightgbm.
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from truyen_reco.data import preprocess
from truyen_reco.evaluation import beyond, metrics
from truyen_reco.evaluation.bootstrap import holm, paired_bootstrap
from truyen_reco.models.rerank import History, build_histories_with_confidence

DEPTH = 50
EMPTY = History(np.zeros(0, np.int64), np.zeros(0))
START = time.monotonic()


def log(message):
    print(f"[{time.monotonic() - START:5.0f}s] {message}", flush=True)


def top_from_vector(values, history, k=DEPTH):
    values = values.astype(np.float64).copy()
    values[history.positions] = -np.inf
    top = np.argpartition(-values, k)[:k]
    return [int(i) for i in top[np.argsort(-values[top], kind="stable")]]


def to_time(column):
    if np.issubdtype(column.dtype, np.number):
        return pd.to_datetime(column.where(column > 0), unit="s")
    return column


def user_sets(frame, column="pos"):
    return {u: set(g.astype(int)) for u, g in frame.groupby("user")[column]}


class Data:
    def __init__(self, folder):
        index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
        self.item_index = {int(k): v for k, v in index["item_index"].items()}
        self.n_items = len(self.item_index)
        self.cutoff = pd.Timestamp(index["cutoff"])
        columns = ["user", "media_id", "event_time", "confidence", "score",
                   "started_at"]
        train = pd.read_parquet(folder / "train.parquet", columns=columns[:4])
        test = pd.read_parquet(folder / "test.parquet", columns=columns)
        cold = pd.read_parquet(folder / "cold_users.parquet", columns=columns)
        self.theme = np.load(folder / "facets.npz")["facet_theme"].astype(np.float32)

        # cùng lịch sử và cùng lát với train_rerank.py
        self.history = build_histories_with_confidence(train, self.item_index)
        holdout = {}
        for user, frame in cold.groupby("user"):
            ordered = frame.sort_values("event_time")["media_id"].tolist()
            if len(ordered) <= 3:
                continue
            seeds = [self.item_index[m] for m in ordered[:3] if m in self.item_index]
            self.history[user] = History(np.asarray(seeds), np.ones(len(seeds)))
            holdout[user] = set(ordered[3:])
        slices = preprocess.evaluation_slices(train, test)
        slices["new_user"] = cold[[m in holdout.get(u, ()) for u, m in
                                   zip(cold["user"], cold["media_id"])]]
        slices.pop("new_item")
        self.slices = {name: self.answers(frame) for name, frame in slices.items()}

        positions = train["media_id"].map(self.item_index).dropna().astype(int)
        self.counts = np.bincount(positions, minlength=self.n_items)
        self.count_map = dict(enumerate(self.counts.tolist()))
        self.n_train_users = train["user"].nunique()
        order = np.argsort(-self.counts, kind="stable")
        head = order[:np.searchsorted(np.cumsum(self.counts[order]),
                                      self.counts.sum() / 2) + 1]
        self.head = set(head.tolist())
        self.popular = [int(i) for i in order[:1000]]

        # định nghĩa "đáp án" chặt hơn, để xem kết luận có đứng không
        hour = test["event_time"].dt.floor("1h")
        burst = test.groupby(["user", hour])["media_id"].transform("size")
        self.variants = {
            "bo_dot_nhap_hang_loat": self.answers(test[burst < 10]),
            "bat_dau_doc_sau_moc": self.answers(test[test["started_at"] > self.cutoff]),
            "cham_tu_70_diem": self.answers(test[test["score"] >= 70]),
        }
        self.load_lists(folder)

    def answers(self, frame):
        positions = frame["media_id"].map(self.item_index)
        frame = pd.DataFrame({"user": frame["user"].to_numpy(),
                              "pos": positions.to_numpy()}).dropna()
        return user_sets(frame)

    def load_lists(self, folder):
        users = set(self.slices["all"]) | set(self.slices["new_user"])
        raw = pd.read_parquet(
            folder / "interactions.parquet",
            columns=["user", "media_id", "status", "created_at", "updated_at"],
            filters=[("status", "in", ["PLANNING", "DROPPED"])])
        raw = raw[raw["user"].isin(users)]
        raw = raw.assign(pos=raw["media_id"].map(self.item_index)).dropna(subset=["pos"])
        dropped = raw["status"] == "DROPPED"
        updated = to_time(raw["updated_at"])
        created = to_time(raw["created_at"])
        self.dropped_before = user_sets(raw[dropped & (updated <= self.cutoff)])
        self.dropped_after = user_sets(raw[dropped & (updated > self.cutoff)])
        self.planned_new = user_sets(
            raw[(raw["status"] == "PLANNING") & (created > self.cutoff)])


def recommend_all(data, users, sources, rankers):
    """method -> user -> top 50."""
    names = ("pop", "als", "ease", "rp3", *rankers)
    lists = {name: {} for name in names}
    for done, user in enumerate(users):
        history = data.history.get(user, EMPTY)
        popular = top_from_vector(sources.pop_score, history)
        lists["pop"][user] = popular
        if not len(history.positions):
            for name in names[1:]:
                lists[name][user] = popular
            continue
        scores = sources.scores(history)
        for name in ("als", "ease", "rp3"):
            lists[name][user] = top_from_vector(scores[name], history)
        for name, (own, ranker) in rankers.items():
            ids, table, _ = own.candidates(history)
            order = np.argsort(-ranker.predict(table), kind="stable")[:DEPTH]
            lists[name][user] = [int(i) for i in ids[order]]
        if done % 1000 == 999:
            log(f"  {done + 1:,}/{len(users):,} người")
    return lists


def per_user(data, lists, answers):
    """metric -> vector theo người (thứ tự users đã sắp)."""
    users = sorted(answers)
    names = (
        "ndcg@10", "hr@10", "recall@10", "recall@20", "recall@50", "hr@20",
        "hr@50", "mrr@10", "hits@10", "strat_recall@10", "tail_recall@10",
        "serendipity@10", "novelty@10", "tail_share@10", "ild@10",
        "dropped_before@10", "dropped_after@10", "planned_new@10",
        "hr_read_or_planned@10")
    out = {name: np.full(len(users), np.nan) for name in names}
    identity = range(data.n_items)
    exposure = np.zeros(data.n_items)
    index = dict(zip(identity, identity))
    for row, user in enumerate(users):
        ranked, relevant = lists[user], answers[user]
        top = ranked[:10]
        exposure[top] += 1
        expected = data.popular[:100 + len(data.history.get(user, EMPTY).positions)]
        seen = set(data.history.get(user, EMPTY).positions.tolist())
        expected = [i for i in expected if i not in seen][:100]
        planned = data.planned_new.get(user, set()) - relevant
        values = {
            "ndcg@10": metrics.ndcg_at_k(ranked, relevant, 10),
            "hr@10": metrics.hit_rate_at_k(ranked, relevant, 10),
            "recall@10": metrics.recall_at_k(ranked, relevant, 10),
            "recall@20": metrics.recall_at_k(ranked, relevant, 20),
            "recall@50": metrics.recall_at_k(ranked, relevant, 50),
            "hr@20": metrics.hit_rate_at_k(ranked, relevant, 20),
            "hr@50": metrics.hit_rate_at_k(ranked, relevant, 50),
            "mrr@10": metrics.mrr_at_k(ranked, relevant, 10),
            "hits@10": len(set(top) & relevant),
            "strat_recall@10": beyond.stratified_recall(
                ranked, relevant, data.count_map, 10),
            "tail_recall@10": metrics.recall_at_k(
                ranked, relevant - data.head, 10),
            "serendipity@10": beyond.serendipity(ranked, relevant, expected, 10),
            "novelty@10": metrics.novelty(top, data.count_map, data.n_train_users),
            "tail_share@10": metrics.long_tail_share(top, data.head),
            "ild@10": metrics.intra_list_diversity(top, data.theme, index),
            "dropped_before@10": beyond.share_in(
                ranked, data.dropped_before.get(user, ()), 10),
            "dropped_after@10": beyond.share_in(
                ranked, data.dropped_after.get(user, ()), 10),
            "planned_new@10": beyond.share_in(ranked, planned, 10),
            "hr_read_or_planned@10": metrics.hit_rate_at_k(
                ranked, relevant | planned, 10),
        }
        for name, value in values.items():
            out[name][row] = value
    extra = {"coverage@10": float((exposure > 0).mean()),
             "gini@10": beyond.gini(exposure), "n_users": len(users)}
    return out, extra


def summary(values, extra):
    return {**{k: float(np.nanmean(v)) for k, v in values.items()}, **extra}


def compare(store, main, rivals, names):
    rows = []
    for rival in rivals:
        for name in names:
            a, b = store[main][name], store[rival][name]
            keep = np.isfinite(a) & np.isfinite(b)
            row = paired_bootstrap(a[keep], b[keep])
            rows.append({"a": main, "b": rival, "metric": name, **row})
    for row, adjusted in zip(rows, holm([r["p"] for r in rows])):
        row["p_holm"] = adjusted
    return rows


def named(text):
    name, _, path = text.partition("=")
    return name, Path(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--current", type=Path,
                        default=Path("data/processed/rerank/model.pkl"))
    parser.add_argument("--model", type=named, action="append", default=[])
    parser.add_argument("--recs", type=named, action="append", default=[])
    parser.add_argument("--out", type=Path,
                        default=Path("docs/report/ket-qua/anilist_bo_chi_so.json"))
    args = parser.parse_args()

    data = Data(args.data)
    rankers = {}
    overridden = {name for name, _ in args.recs}
    for name, path in [("rerank", args.current), *args.model]:
        with open(path, "rb") as handle:
            blob = pickle.load(handle)
        rankers[name] = (blob["sources"], blob["ranker"])
    sources = rankers["rerank"][0]

    users = sorted(set().union(*data.slices.values(), *data.variants.values()))
    log(f"{len(users):,} người, {len(rankers)} mô hình xếp hạng")
    lists = recommend_all(data, users, sources,
                          {n: v for n, v in rankers.items() if n not in overridden})
    for name, path in args.recs:
        stored = np.load(path, allow_pickle=False)
        lists[name] = {u: [int(i) for i in row]
                       for u, row in zip(stored["users"].tolist(), stored["items"])}
        missing = len(set(users) - set(lists[name]))
        if missing:
            raise SystemExit(f"{name}: thiếu danh sách cho {missing} người")

    challengers = [n for n in lists if n not in ("pop", "als", "ease", "rp3")]
    report = {"note": "thăm dò: tập test đã được xem nhiều lần, không chỉnh theo nó",
              "head_items": len(data.head), "slices": {}, "relevance": {},
              "tests": {}, "by_answer_count": {}}
    comparisons = ("ndcg@10", "hr@10", "recall@50", "mrr@10", "strat_recall@10",
                   "tail_recall@10", "serendipity@10", "planned_new@10",
                   "dropped_before@10")
    for group, table in (("slices", data.slices), ("relevance", data.variants)):
        for label, answers in table.items():
            store, rows = {}, {}
            for method, chosen in lists.items():
                store[method], extra = per_user(data, chosen, answers)
                rows[method] = summary(store[method], extra)
            report[group][label] = rows
            names = comparisons if group == "slices" else ("ndcg@10", "hr@10")
            report["tests"][label] = []
            for main_model in challengers:
                rivals = ["pop", "als", "ease", "rp3"]
                if main_model != "rerank":
                    rivals.append("rerank")
                report["tests"][label] += compare(store, main_model, rivals, names)
            if label == "all":
                sizes = np.array([len(answers[u]) for u in sorted(answers)])
                for bucket, mask in (("1-3", sizes <= 3),
                                     ("4-20", (sizes > 3) & (sizes <= 20)),
                                     ("trên 20", sizes > 20)):
                    report["by_answer_count"][bucket] = {
                        "n_users": int(mask.sum()),
                        **{m: {k: float(np.nanmean(v[k][mask]))
                               for k in ("ndcg@10", "hr@10", "recall@10")}
                           for m, v in store.items()}}
            log(f"xong {label}")
            args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                encoding="utf-8")
    log(f"ghi {args.out}")


if __name__ == "__main__":
    main()
