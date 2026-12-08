"""Chốt một cấu hình đã chọn trên validation rồi chấm test (thăm dò).

    python scripts/train_rerank_v2.py rank --config combo500
    python scripts/train_rerank_v2.py test

`rank` học 3 bộ xếp hạng trên mọi người của validation (chỉ import lightgbm).
`test` học lại các nguồn trên toàn train và chấm test (không import lightgbm,
vì thư viện OpenMP của nó đụng với torch).
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from truyen_reco.models.rerank import History, TreeEnsemble

SLICES = ("all", "warm", "sparse_user", "new_user")
EMPTY = History(np.zeros(0, np.int64), np.zeros(0))
START = time.monotonic()


def log(message):
    print(f"[{time.monotonic() - START:5.0f}s] {message}", flush=True)


def rank_stage(args):
    import exp_rerank_eval as ev
    import lightgbm as lgb

    ev.OUT = args.tables
    cfg = ev.CONFIGS[args.config]
    main = ev.tables(80, cfg["tag"])
    names = list(main["names"])
    used = names[:22] + list(cfg["groups"])
    columns = [names.index(c) for c in used]
    forests, trees = [], []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        parts, dev = [], []
        for window in cfg["windows"]:
            data = ev.tables(window, cfg["tag"])
            for kind in ("pool_known", "pool_new", "held_known", "held_new"):
                if f"{kind}|size" not in data:
                    continue
                spans = ev.groups_of(data, kind)
                users = np.array([i for i, (a, b) in enumerate(spans)
                                  if data[f"{kind}|y"][a:b].any()])
                if window == 80 and kind.startswith("pool"):
                    users = rng.permutation(users)
                    cut = len(users) // 5
                    dev.append(ev.sample(data, kind, users[:cut], columns, 500, rng))
                    users = users[cut:]
                parts.append(ev.sample(data, kind, users, columns,
                                       cfg["negatives"], rng))
        train_set = lgb.Dataset(
            np.vstack([p[0] for p in parts]),
            np.concatenate([p[1] for p in parts]),
            group=[s for p in parts for s in p[2]])
        dev_set = lgb.Dataset(
            np.vstack([d[0] for d in dev]), np.concatenate([d[1] for d in dev]),
            group=[s for d in dev for s in d[2]], reference=train_set)
        booster = lgb.train(
            {**ev.PARAMS, **cfg["params"], "seed": seed}, train_set,
            num_boost_round=1500, valid_sets=[dev_set],
            callbacks=[lgb.early_stopping(80, verbose=False)])
        forests.append(TreeEnsemble(
            booster.dump_model(num_iteration=booster.best_iteration)))
        trees.append(booster.best_iteration)
        log(f"seed {seed}: {booster.best_iteration} cây")
    args.work.mkdir(parents=True, exist_ok=True)
    with open(args.work / "rankers.pkl", "wb") as handle:
        pickle.dump({"forests": forests, "features": used, "config": args.config,
                     "block": cfg["block"], "per_source_tag": cfg["tag"],
                     "trees": trees}, handle, protocol=5)


def test_stage(args):
    import exp_rerank_tables as tb
    from train_embedding import build_histories, load_state, preprocess_slices

    from truyen_reco.evaluation import metrics
    from truyen_reco.models.rerank import (
        FEATURES,
        MultiSource,
        build_histories_with_confidence,
        item_content,
    )

    with open(args.work / "rankers.pkl", "rb") as handle:
        bundle = pickle.load(handle)
    per_source = int(bundle["per_source_tag"][2:] or 150)
    all_names = list(FEATURES) + list(tb.EXTRA)
    columns = [all_names.index(c) for c in bundle["features"]]
    tb.DATA = args.data

    state = load_state(args.data)
    item_index, train, test = state["item_index"], state["train"], state["test"]
    cold, cut = state["cold_users"], state["cutoff"]
    content = item_content(state["facets"], state["media"], item_index, cut.year)
    model = MultiSource(ease_reg=args.ease_reg, per_source=per_source).fit(
        train, item_index, cut, content, log=log)

    history, seed, holdout = build_histories(train, cold, item_index)
    combined = dict(history)
    combined.update(seed)
    slices = dict(preprocess_slices(train, test))
    slices["new_user"] = cold[[m in holdout.get(u, set())
                               for u, m in zip(cold["user"], cold["media_id"])]]
    with_conf = build_histories_with_confidence(train, item_index)
    seed_times = {}
    for user, frame in cold[cold["user"].isin(seed)].groupby("user"):
        frame = frame.sort_values("event_time")
        frame = frame[frame["media_id"].isin(item_index.keys())]
        seed_times[user] = frame["event_time"].to_numpy()[:len(seed[user])]
    for user, positions in seed.items():
        with_conf[user] = History(np.asarray(positions), np.ones(len(positions)))

    users = set()
    for frame in slices.values():
        users.update(frame["user"].unique())
    extra = tb.Extra(model, train, item_index, cut, users)
    reverse = {v: k for k, v in item_index.items()}
    cache = {}

    def recommend(user, _items):
        if user not in cache:
            past = with_conf.get(user, EMPTY)
            if not len(past.positions):
                values = model.pop_score.astype(np.float64)
                top = np.argsort(-values, kind="stable")[:10]
            else:
                times = (seed_times[user] if user in seed_times
                         else extra.times[user][-len(past.positions):])
                ids, table, _ = model.candidates(past)
                full = np.hstack([table, extra.table(past, ids, times)])
                matrix = full[:, columns]
                scores = sum(f.predict(matrix) for f in bundle["forests"])
                if bundle["block"] and user not in seed_times:
                    gone = np.isin(ids, extra.dropped.get(user, []))
                    scores = np.where(gone, -np.inf, scores)
                top = ids[np.argsort(-scores, kind="stable")[:10]]
            cache[user] = [reverse[int(i)] for i in top]
        return cache[user]

    report = {"config": bundle["config"], "trees": bundle["trees"],
              "ghi_chu": "thăm dò: test đã được xem nhiều lần trước đó",
              "slices": {}}
    per_user, lists = {}, {}
    for name in SLICES:
        got = metrics.evaluate(recommend, slices[name], combined, k=10,
                               max_users=10**9, catalog_size=len(item_index),
                               return_per_user=True)
        values = got.pop("per_user")
        order = sorted(values)
        per_user[f"rerank_v2|{name}"] = np.array([values[u][0] for u in order])
        per_user[f"rerank_v2_hit|{name}"] = np.array([values[u][2] for u in order])
        # cùng thứ tự với per_user.npz, không kèm mã người đọc
        lists[name] = [cache[u] for u in order]
        report["slices"][name] = {
            "ndcg": got["ndcg"], "recall": got["recall"],
            "hit_rate": got["hit_rate"], "coverage": got["coverage"],
            "n_users": len(order)}
        log(f"TEST {name}: ndcg {got['ndcg']:.4f} hit {got['hit_rate']:.3f} "
            f"coverage {got['coverage']:.3f} n {len(order)}")

    if args.compare:
        old = np.load(args.compare)
        for name in SLICES:
            diff = per_user[f"rerank_v2|{name}"] - old[f"rerank|{name}"]
            rng = np.random.default_rng(0)
            means = np.array([diff[rng.integers(0, len(diff), len(diff))].mean()
                              for _ in range(2000)])
            low, high = np.percentile(means, [2.5, 97.5])
            report["slices"][name]["vs_cu"] = {
                "cu": float(old[f"rerank|{name}"].mean()),
                "diff": float(diff.mean()), "ci": [float(low), float(high)]}
            log(f"  {name}: cũ {old[f'rerank|{name}'].mean():.4f} "
                f"Δ{diff.mean():+.4f} [{low:+.4f},{high:+.4f}]")

    np.savez_compressed(args.work / "per_user.npz", **per_user)
    # danh sách gợi ý theo lát (để tính thêm chỉ số): chỉ nằm cục bộ
    with open(args.work / "top10.pkl", "wb") as handle:
        pickle.dump(lists, handle, protocol=5)
    with open(args.work / "model_v2.pkl", "wb") as handle:
        pickle.dump({"sources": model, "rankers": bundle["forests"],
                     "features": bundle["features"], "block": bundle["block"]},
                    handle, protocol=5)
    (args.work / "rerank_v2.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("rank", "test"))
    parser.add_argument("--config", default="combo500")
    parser.add_argument("--tables", type=Path,
                        default=Path("data/processed_v3/exp_rerank"))
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--work", type=Path,
                        default=Path("data/processed_v3/rerank_v2"))
    parser.add_argument("--ease-reg", type=float, default=800.0)
    parser.add_argument("--compare", type=Path,
                        help="per_user.npz của bản cũ để so ghép cặp")
    args = parser.parse_args()
    (rank_stage if args.stage == "rank" else test_stage)(args)


if __name__ == "__main__":
    main()
