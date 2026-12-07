"""Xếp hạng TRUYỆN MỚI (chưa ai đọc trong train) bằng cách học trộn tín hiệu tĩnh.

    python scripts/train_newitem.py --out-dir data/processed --work data/processed_v3/newitem

Học trên mô phỏng: cắt train theo thời gian, coi truyện chỉ xuất hiện sau mốc
validation là "truyện mới". Không dùng trường chụp lúc crawl như popularity hay
mean_score (rò rỉ L2). Test chấm đúng một lần, cùng rổ và cùng cách đo với
`baseline_new_item.py`.
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from baseline_new_item import (
    load_data,
    make_recommender,
    make_scorers,
    tag_matrix,
    user_rng,
)

from truyen_reco.evaluation import metrics
from truyen_reco.evaluation.als_refit import fit_als
from truyen_reco.evaluation.bootstrap import holm, paired_bootstrap, verdict
from truyen_reco.models.rerank import unit_rows

SIGNALS = ("mới ra trước", "cùng người sáng tác", "tag TF-IDF",
           "hồi quy nội dung -> ALS")
FEATURES = ([f"{s} (điểm)" for s in SIGNALS] + [f"{s} (hạng)" for s in SIGNALS]
            + ["tag gần đây", "theme_sim", "art_sim", "country_share",
               "format_share", "history_len", "start_year"])
# Nhóm bỏ-từng-phần. "bìa" phải bỏ cả khỏi hồi quy nội dung -> ALS, nếu không
# nét vẽ vẫn lọt vào qua điểm hồi quy.
ABLATIONS = ("không bìa", "bìa ngẫu nhiên", "không người sáng tác",
             "không tag/chủ đề")


def ablated(data, name, seed=0):
    """Bản sao dữ liệu với một mặt nội dung bị xoá hoặc thay bằng nhiễu."""
    facets = dict(data["facets"])
    media = data["media"]
    if name == "không bìa":
        facets["art"] = np.zeros_like(facets["art"])
    elif name == "bìa ngẫu nhiên":
        # Xáo bìa giữa các truyện CÓ bìa: giữ phân phối, phá liên hệ
        rng = np.random.default_rng(seed)
        art = facets["art"].copy()
        has = np.flatnonzero(np.abs(art).sum(axis=1) > 0)
        art[has] = art[rng.permutation(has)]
        facets["art"] = art
    elif name == "không người sáng tác":
        facets["creator"] = np.zeros_like(facets["creator"])
        empty = [[] for _ in range(len(media))]
        media = media.assign(staff_story_ids=empty, staff_art_ids=empty)
    elif name == "không tag/chủ đề":
        facets["theme"] = np.zeros_like(facets["theme"])
        empty = [[] for _ in range(len(media))]
        media = media.assign(tag_names=empty, tag_ranks=empty, genres=empty)
    return dict(data, facets=facets, media=media)


class NewItemRanker:
    """Đặc trưng cho cặp (người đọc, truyện mới) trên một tập dữ liệu."""

    def __init__(self, data):
        self.data = data
        self.candidates = np.flatnonzero(data["counts"] == 0)
        scorers = make_scorers(data, blob=None)
        self.scorers = {name: scorers[name] for name in SIGNALS}
        media = data["media"]
        self.tags = tag_matrix(media)
        self.theme = unit_rows(data["facets"]["theme"])
        self.art = unit_rows(data["facets"]["art"])
        self.codes = {}
        for column in ("country", "format"):
            values = media[column].fillna("?").astype(str)
            index = {v: i for i, v in enumerate(sorted(values.unique()))}
            self.codes[column] = values.map(index).to_numpy()
        self.year = media["start_year"].astype(float).fillna(1990).to_numpy()

    def features(self, user, history):
        ids = self.candidates
        table = np.zeros((len(ids), len(FEATURES)), dtype=np.float32)
        history = list(history)
        for column, name in enumerate(SIGNALS):
            scores = self.scorers[name](user, history)
            if scores is None:
                continue
            values = np.asarray(scores, dtype=np.float64)[ids]
            values = np.where(np.isfinite(values), values, 0.0)
            peak = np.abs(values).max()
            table[:, column] = values / peak if peak > 0 else 0.0
            # Điểm bằng nhau cùng hạng, nếu không thứ tự id lọt vào đặc trưng
            rank = rankdata(-values, method="min") - 1
            table[:, len(SIGNALS) + column] = 1.0 / (1.0 + rank / 10.0)
        base = 2 * len(SIGNALS)
        if history:
            recent = np.asarray(self.tags[history[-20:]].mean(axis=0)).ravel()
            table[:, base] = self.tags[ids] @ (recent / max(np.linalg.norm(recent),
                                                            1e-9))
            for offset, matrix in ((1, self.theme), (2, self.art)):
                profile = matrix[history].mean(axis=0)
                norm = np.linalg.norm(profile)
                if norm > 0:
                    table[:, base + offset] = matrix[ids] @ (profile / norm)
            for offset, column in ((3, "country"), (4, "format")):
                codes = self.codes[column]
                share = np.bincount(codes[history], minlength=codes.max() + 1)
                table[:, base + offset] = share[codes[ids]] / len(history)
        table[:, base + 5] = np.log1p(len(history))
        table[:, base + 6] = (self.year[ids] - 2000) / 10
        return table


def validation_data(full, train, fraction=0.2):
    cutoff = train["event_time"].quantile(1 - fraction)
    fit = train[train["event_time"] <= cutoff]
    after = train[train["event_time"] > cutoff]
    item_index = full["item_index"]
    positions = fit["media_id"].map(item_index).dropna().astype(int)
    counts = np.bincount(positions, minlength=len(item_index))
    user_factors, item_factors, user_index = fit_als(fit, item_index)
    history = {u: [item_index[m] for m in items if m in item_index]
               for u, items in fit.sort_values("event_time")
               .groupby("user")["media_id"].apply(list).items()}
    data = dict(full, counts=counts, history=history, als_user=user_factors,
                als_item=item_factors, als_user_index=user_index)
    targets = {}
    for user, media_id in zip(after["user"], after["media_id"]):
        position = item_index.get(media_id)
        if position is not None and counts[position] == 0 and user in history:
            targets.setdefault(user, set()).add(position)
    return data, targets, cutoff


def table_for(ranker, users, targets, rng, negatives):
    features, labels, groups = [], [], []
    for user in users:
        table = ranker.features(user, ranker.data["history"][user])
        label = np.isin(ranker.candidates, list(targets[user]))
        wrong = np.flatnonzero(~label)
        keep = np.concatenate([np.flatnonzero(label), rng.choice(
            wrong, min(negatives, len(wrong)), replace=False)])
        keep = rng.permutation(keep)  # không để mẫu đúng đứng đầu khi có hoà
        features.append(table[keep])
        labels.append(label[keep].astype(np.int8))
        groups.append(len(keep))
    return np.vstack(features), np.concatenate(labels), groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data/processed", type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--no-art", action="store_true",
                        help="bỏ mặt bìa ở MỌI phương pháp. Bắt buộc với AniList: "
                             "bìa chỉ được tải cho truyện phổ biến lúc crawl nên "
                             "việc CÓ bìa rò rỉ độ phổ biến (86%% truyện mới "
                             "không bìa).")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)

    import pandas as pd
    train = pd.read_parquet(args.out_dir / "train.parquet")
    full = load_data(args.out_dir)
    data_v, targets, cutoff = validation_data(full, train)
    reverse = full["reverse"]
    if args.no_art:
        full, data_v = ablated(full, "không bìa"), ablated(data_v, "không bìa")
    ablations = [a for a in ABLATIONS if not (args.no_art and "bìa" in a)]

    def fit_ranker(data):
        """Học bộ trộn trên mô phỏng validation của `data`."""
        ranker_v = NewItemRanker(data)
        rng = np.random.default_rng(0)
        users = sorted(targets)
        users = [users[i] for i in rng.permutation(len(users))[:3000]]
        n_dev = len(users) // 5
        print(f"validation: mốc {cutoff:%Y-%m-%d}, {len(ranker_v.candidates):,} "
              f"truyện mới mô phỏng, {len(users):,} người")
        x, y, g = table_for(ranker_v, users[n_dev:], targets, rng, 150)
        xd, yd, gd = table_for(ranker_v, users[:n_dev], targets, rng, 10**6)
        model = lgb.LGBMRanker(
            objective="lambdarank", n_estimators=600, learning_rate=0.03,
            num_leaves=15, min_child_samples=200, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, n_jobs=4,
            random_state=0, verbose=-1)
        model.fit(x, y, group=g, eval_set=[(xd, yd)], eval_group=[gd],
                  eval_at=[10], callbacks=[lgb.early_stopping(50, verbose=False)])
        dev = float(model.best_score_["valid_0"]["ndcg@10"])
        print(f"validation NDCG@10 (dev) {dev:.4f}, {model.best_iteration_} cây")
        return model, dev

    def recommender(model, ranker):
        items = ranker.candidates

        def learned(user, history):
            scores = model.predict(ranker.features(user, history), num_threads=4)
            order = np.lexsort((user_rng(0, user).random(len(items)), -scores))
            seen = set(history)
            return [reverse[int(items[i])] for i in order
                    if items[i] not in seen][:10]
        return learned

    report = {"methods": {}}
    per_user = {}

    def evaluate(name, recommend):
        got = metrics.evaluate(recommend, full["new_item"], full["history"], k=10,
                               max_users=10**9,
                               catalog_size=len(full["counts"]),
                               return_per_user=True)
        values = got.pop("per_user")
        per_user[name] = np.array([values[u][0] for u in sorted(values)])
        report["methods"][name] = {
            "ndcg": got["ndcg"], "recall": got["recall"],
            "hit_rate": got["hit_rate"], "coverage": got["coverage"],
            "n_users": len(values)}
        print(f"TEST {name:<26} NDCG {got['ndcg']:.4f}  Recall {got['recall']:.4f}"
              f"  HR {got['hit_rate']:.4f}  người {len(values):,}", flush=True)

    model, dev = fit_ranker(data_v)
    ranker = NewItemRanker(full)
    report.update(validation_ndcg=dev, new_items=int(len(ranker.candidates)),
                  feature_gain=dict(zip(FEATURES, model.booster_.feature_importance(
                      importance_type="gain").tolist())))
    for name in SIGNALS:
        evaluate(name, make_recommender(ranker.scorers[name], full, "new", 10))
    evaluate("học trộn", recommender(model, ranker))
    with open(args.work / "model.pkl", "wb") as handle:
        pickle.dump(model, handle)
    for name in ablations:
        smaller, _ = fit_ranker(ablated(data_v, name))
        evaluate(name, recommender(smaller, NewItemRanker(ablated(full, name))))

    np.savez_compressed(args.work / "per_user.npz", **per_user)
    others = [n for n in per_user if n != "học trộn"]
    rows = [{"a": "học trộn", "b": n,
             **paired_bootstrap(per_user["học trộn"], per_user[n])} for n in others]
    for row, adjusted in zip(rows, holm([r["p"] for r in rows])):
        row["p_holm"] = adjusted
        row["verdict"] = verdict(row)
        print(f"học trộn - {row['b']:<26} {row['diff']:+.4f} "
              f"[{row['ci_low']:+.4f}; {row['ci_high']:+.4f}] {row['verdict']}")
    report["comparisons"] = rows
    (args.work / "newitem.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
