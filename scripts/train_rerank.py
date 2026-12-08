"""Huấn luyện và đánh giá hệ xếp hạng hai tầng nhiều nguồn.

    python scripts/train_rerank.py --out-dir data/processed --work data/processed_v3/rerank

Trình tự (không chỉnh gì theo test):
1. Cắt validation theo thời gian từ cuối train; học các nguồn trên phần trước.
2. Tách riêng một nhóm người làm "người đọc mới" (3 bộ mồi).
3. Chọn tham số EASE/RP3beta và học LambdaRank trên validation.
4. Học lại các nguồn trên toàn train, chấm test đúng một lần theo cùng lát và
   cùng cách đo với các baseline của O2.
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_embedding import build_histories, load_state, preprocess_slices

from truyen_reco.evaluation import metrics
from truyen_reco.models.rerank import (
    FEATURES,
    SOURCES,
    History,
    MultiSource,
    TreeEnsemble,
    build_histories_with_confidence,
    ease_weights,
    item_content,
    rp3_weights,
)

SLICES = ("all", "warm", "sparse_user", "new_user")
EMPTY = History(np.zeros(0, np.int64), np.zeros(0))
START = time.monotonic()


def log(message):
    print(f"[{time.monotonic() - START:6.0f}s] {message}", flush=True)


def validation_split(train, item_index, fraction=0.2, new_users=700, seed=7):
    """fit / người validation đã biết / người validation mới."""
    cutoff = train["event_time"].quantile(1 - fraction)
    before = train[train["event_time"] <= cutoff]
    after = train[train["event_time"] > cutoff]
    rng = np.random.default_rng(seed)
    sizes = train.groupby("user").size()
    eligible = np.array(sorted(set(sizes[sizes >= 10].index) & set(after["user"])))
    cold = set(rng.choice(eligible, min(new_users, len(eligible)), replace=False))

    fit = before[~before["user"].isin(cold)]
    histories = build_histories_with_confidence(fit, item_index)
    targets = (after[~after["user"].isin(cold)]
               .groupby("user")["media_id"].apply(set).to_dict())
    cases = [(histories[u], {item_index[m] for m in t if m in item_index})
             for u, t in sorted(targets.items()) if u in histories]

    fresh = []
    for user, frame in train[train["user"].isin(cold)].groupby("user"):
        frame = frame.sort_values("event_time")
        positions = frame["media_id"].map(item_index).dropna().astype(int)
        positions = positions.to_numpy()
        fresh.append((History(positions[:3], np.ones(3)), set(positions[3:])))
    return fit, cutoff, cases, fresh


def ndcg(ranked, relevant, k=10):
    return metrics.ndcg_at_k(list(ranked[:k]), relevant, k)


def top_from_vector(values, history, k=10):
    values = values.astype(np.float64).copy()
    values[history.positions] = -np.inf
    top = np.argpartition(-values, k)[:k]
    return [int(i) for i in top[np.argsort(-values[top])]]


def tune_sources(model, fit, item_index, cases, sample=1500):
    """Chọn λ của EASE và (α, β) của RP3beta trên validation."""
    from scipy import sparse
    histories = build_histories_with_confidence(fit, item_index)
    rows = np.concatenate([np.full(len(h.positions), i)
                           for i, h in enumerate(histories.values())])
    cols = np.concatenate([h.positions for h in histories.values()])
    binary = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)),
                               shape=(len(histories), len(item_index)))
    binary.data[:] = 1.0
    rng = np.random.default_rng(0)
    pick = [cases[i] for i in rng.choice(len(cases), min(sample, len(cases)),
                                         replace=False)]
    report = {"ease": {}, "rp3": {}}

    for reg in (200.0, 800.0, 2500.0):
        model.ease = ease_weights(binary, model.ease_ids, reg)
        score = np.mean([ndcg(top_from_vector(model.scores(h)["ease"], h), t)
                         for h, t in pick])
        report["ease"][reg] = float(score)
        log(f"  EASE λ={reg:g}: {score:.4f}")
    best_reg = max(report["ease"], key=report["ease"].get)
    model.ease_reg = best_reg
    model.ease = ease_weights(binary, model.ease_ids, best_reg)

    best = None
    for alpha, beta in ((0.8, 0.2), (0.8, 0.4), (1.0, 0.2)):
        model.rp3 = rp3_weights(binary, alpha, beta)
        score = np.mean([ndcg(top_from_vector(model.scores(h)["rp3"], h), t)
                         for h, t in pick])
        report["rp3"][f"{alpha},{beta}"] = float(score)
        log(f"  RP3 α={alpha} β={beta}: {score:.4f}")
        if best is None or score > best[0]:
            best = (score, alpha, beta, model.rp3)
    _, model.rp3_alpha, model.rp3_beta, model.rp3 = best
    return report


def ranking_table(model, cases, rng, negatives=200):
    """Bảng huấn luyện LambdaRank: giữ mọi ứng viên đúng và mẫu ứng viên sai."""
    features, labels, groups = [], [], []
    for history, target in cases:
        ids, table, _ = model.candidates(history)
        if not len(ids):
            continue
        label = np.fromiter((i in target for i in ids), bool, len(ids))
        if not label.any():
            continue
        wrong = np.flatnonzero(~label)
        keep = np.concatenate([
            np.flatnonzero(label),
            rng.choice(wrong, min(negatives, len(wrong)), replace=False)])
        # BẮT BUỘC xáo: LightGBM phá hoà theo thứ tự dòng, để mẫu đúng đứng
        # đầu thì NDCG kiểm bị thổi phồng và dừng sớm ngay ở cây đầu tiên.
        keep = rng.permutation(keep)
        features.append(table[keep])
        labels.append(label[keep].astype(np.int8))
        groups.append(len(keep))
    return np.vstack(features), np.concatenate(labels), groups


def train_ranker(model, cases, fresh, max_users=5000, seed=0):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(cases))[:max_users]
    new_order = rng.permutation(len(fresh))
    train_cases = ([cases[i] for i in order[len(order) // 5:]]
                   + [fresh[i] for i in new_order[len(fresh) // 5:]])
    dev_cases = ([cases[i] for i in order[:len(order) // 5]]
                 + [fresh[i] for i in new_order[:len(fresh) // 5]])
    x, y, g = ranking_table(model, train_cases, rng)
    xd, yd, gd = ranking_table(model, dev_cases, rng, negatives=10_000)
    log(f"  bảng xếp hạng: {x.shape[0]:,} dòng học, {xd.shape[0]:,} dòng kiểm")
    ranker = lgb.LGBMRanker(
        objective="lambdarank", n_estimators=600, learning_rate=0.03,
        num_leaves=31, min_child_samples=200, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=5.0, lambdarank_truncation_level=30,
        n_jobs=4, random_state=seed, verbose=-1)
    ranker.fit(x, y, group=g, eval_set=[(xd, yd)], eval_group=[gd],
               eval_at=[10], callbacks=[lgb.early_stopping(50, verbose=False)])
    n_new = len(fresh) // 5
    return ranker, dev_cases, n_new


def rank(model, ranker, history, k=10, drop=()):
    ids, table, raw = model.candidates(history)
    if not len(ids):
        values = model.pop_score.copy()
        return top_from_vector(values, history, k)
    if drop:
        table = table.copy()
        table[:, [FEATURES.index(f) for f in drop]] = 0.0
    scores = ranker.predict(table, num_threads=4)
    return [int(i) for i in ids[np.argsort(-scores, kind="stable")[:k]]]


def export_serving(path, sources, ranker):
    """Gói phục vụ: các nguồn và cây quyết định dạng mảng (không cần lightgbm)."""
    trees = TreeEnsemble(ranker.booster_.dump_model(
        num_iteration=ranker.best_iteration_))
    with open(path, "wb") as handle:
        pickle.dump({"sources": sources, "ranker": trees}, handle, protocol=5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data/processed", type=Path)
    parser.add_argument("--work", required=True, type=Path,
                        help="thư mục ghi mô hình và kết quả (ngoài git)")
    parser.add_argument("--ease-items", type=int, default=6000)
    parser.add_argument("--shuffle-art", action="store_true",
                        help="đối chứng: xáo vector bìa giữa các truyện CÓ bìa")
    parser.add_argument("--seed", type=int, default=0,
                        help="seed lấy mẫu và học bộ xếp hạng")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)

    state = load_state(args.out_dir)
    item_index = state["item_index"]
    train, test, cold = state["train"], state["test"], state["cold_users"]
    content = item_content(state["facets"], state["media"], item_index,
                           state["cutoff"].year)
    if args.shuffle_art:
        art = content["art"].copy()
        has = np.flatnonzero(np.abs(art).sum(axis=1) > 0)
        art[has] = art[np.random.default_rng(0).permutation(has)]
        content["art"] = art

    fit, cutoff_v, cases, fresh = validation_split(train, item_index)
    log(f"validation: mốc {cutoff_v:%Y-%m-%d}, fit {len(fit):,} dòng, "
        f"{len(cases):,} người đã biết, {len(fresh):,} người mới")
    model = MultiSource(ease_items=args.ease_items).fit(
        fit, item_index, cutoff_v, content, log=log)
    tuning = tune_sources(model, fit, item_index, cases)

    ranker, dev_cases, n_new = train_ranker(model, cases, fresh, seed=args.seed)
    groups = {"known": dev_cases[:-n_new], "new": dev_cases[-n_new:]}
    validation = {}
    for group, members in groups.items():
        row = validation[group] = {name: float(np.mean(
            [ndcg(top_from_vector(model.scores(h)[name], h), t)
             for h, t in members])) for name in SOURCES}
        row["rerank"] = float(np.mean(
            [ndcg(rank(model, ranker, h), t) for h, t in members]))
        row["n"] = len(members)
        log(f"validation {group} " + "  ".join(f"{k}={v:.4f}"
                                              for k, v in row.items() if k != "n"))
    importance = dict(zip(FEATURES, (ranker.booster_.feature_importance(
        importance_type="gain")).tolist()))
    chosen = {"ease_reg": model.ease_reg, "rp3_alpha": model.rp3_alpha,
              "rp3_beta": model.rp3_beta, "trees": ranker.best_iteration_}
    del model, fit, cases, fresh, dev_cases

    log("học lại các nguồn trên toàn train")
    model = MultiSource(
        ease_items=args.ease_items, ease_reg=chosen["ease_reg"],
        rp3_alpha=chosen["rp3_alpha"], rp3_beta=chosen["rp3_beta"],
    ).fit(train, item_index, state["cutoff"], content, log=log)
    export_serving(args.work / "model.pkl", model, ranker)

    # --- test: cùng lát, cùng lịch sử, cùng hàm đo với bootstrap_score.py
    history, seed, holdout = build_histories(train, cold, item_index)
    combined = dict(history)
    combined.update(seed)
    slices = dict(preprocess_slices(train, test))
    slices["new_user"] = cold[[m in holdout.get(u, set())
                               for u, m in zip(cold["user"], cold["media_id"])]]
    with_conf = build_histories_with_confidence(train, item_index)
    for user, positions in seed.items():
        with_conf[user] = History(np.asarray(positions), np.ones(len(positions)))
    reverse = {v: k for k, v in item_index.items()}

    no_content = ("theme_sim", "creator_sim", "art_sim", "country_share")
    methods = {name: (lambda h, n=name: top_from_vector(model.scores(h)[n], h))
               for name in ("pop", "als", "ease", "rp3", "knn", "recent")}
    methods["rerank"] = lambda h: rank(model, ranker, h)
    methods["rerank_no_content"] = lambda h: rank(model, ranker, h,
                                                  drop=no_content)
    report = {"validation": validation, "tuning": tuning, "chosen": chosen,
              "feature_gain": importance, "methods": {}}
    per_user = {}
    for label, method in methods.items():
        cache = {}

        def recommend(user, items, method=method, cache=cache):
            if user not in cache:
                past = with_conf.get(user, EMPTY)
                if not len(past.positions):
                    picked = top_from_vector(model.pop_score, EMPTY)
                else:
                    picked = method(past)
                cache[user] = [reverse[i] for i in picked]
            return cache[user]

        row = report["methods"][label] = {}
        for name in SLICES:
            got = metrics.evaluate(recommend, slices[name], combined, k=10,
                                   max_users=10**9,
                                   catalog_size=len(item_index),
                                   return_per_user=True)
            values = got.pop("per_user")
            per_user[f"{label}|{name}"] = np.array(
                [values[u][0] for u in sorted(values)])
            row[name] = {"ndcg": got["ndcg"], "recall": got["recall"],
                         "hit_rate": got["hit_rate"],
                         "coverage": got["coverage"], "n_users": len(values)}
        log(f"TEST {label:<18}" + "  ".join(
            f"{s}={row[s]['ndcg']:.4f}" for s in SLICES))
        np.savez_compressed(args.work / "per_user.npz", **per_user)
        (args.work / "rerank.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    log("xong")


if __name__ == "__main__":
    main()
