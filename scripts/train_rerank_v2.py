"""Học và chấm bộ xếp hạng cuối cùng (phương pháp đề xuất).

    python scripts/train_rerank_v2.py rank --config combo500
    python scripts/train_rerank_v2.py rank --config no_content
    python scripts/train_rerank_v2.py rank --config no_art
    python scripts/train_rerank_v2.py test

`rank` học 3 bộ xếp hạng trên mọi người của validation (chỉ import lightgbm).
`test` học lại các nguồn trên toàn train rồi chấm test mọi cấu hình đã học
(không import lightgbm, vì thư viện OpenMP của nó đụng với torch).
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
MAIN = "combo500"
LABELS = {MAIN: "rerank", "no_content": "rerank_no_content",
          "no_art": "rerank_no_art"}
EMPTY = History(np.zeros(0, np.int64), np.zeros(0))
DEPTH = 50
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
    used = [c for c in names[:22] + list(cfg["groups"]) if c not in cfg["exclude"]]
    columns = [names.index(c) for c in used]
    forests, trees, gain = [], [], np.zeros(len(used))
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
        part = booster.feature_importance("gain", iteration=booster.best_iteration)
        gain += part / part.sum() / 3
        log(f"{args.config} seed {seed}: {booster.best_iteration} cây")
    args.work.mkdir(parents=True, exist_ok=True)
    with open(args.work / f"rankers_{args.config}.pkl", "wb") as handle:
        pickle.dump({"forests": forests, "features": used, "config": args.config,
                     "block": cfg["block"], "trees": trees,
                     "gain": dict(zip(used, gain.tolist()))}, handle, protocol=5)


def test_stage(args):
    from train_embedding import build_histories, load_state, preprocess_slices

    from truyen_reco.evaluation import metrics
    from truyen_reco.models.rerank import (
        EXTRA,
        FEATURES,
        Ensemble,
        ExtraFeatures,
        MultiSource,
        build_histories_with_confidence,
        dropped_before,
        item_content,
        ranked_candidates,
    )

    state = load_state(args.data)
    item_index, train, test = state["item_index"], state["train"], state["test"]
    cold, cut = state["cold_users"], state["cutoff"]
    content = item_content(state["facets"], state["media"], item_index, cut.year)
    model = MultiSource(ease_reg=args.ease_reg).fit(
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

    dropped = dropped_before(args.data / "interactions.parquet", item_index, cut)
    extra = ExtraFeatures(model, train, item_index, cut, dropped, log=log)

    names = list(FEATURES) + list(EXTRA)
    blobs = {}
    for path in sorted(args.work.glob("rankers_*.pkl")):
        with open(path, "rb") as handle:
            bundle = pickle.load(handle)
        ranker = Ensemble(bundle["forests"],
                          [names.index(c) for c in bundle["features"]])
        blobs[LABELS[bundle["config"]]] = (
            {"sources": model, "extra": extra, "ranker": ranker,
             "block": bundle["block"]}, bundle)

    popular = np.argsort(-model.pop_score, kind="stable")[:DEPTH + 10]
    users = sorted(set().union(*(set(f["user"]) for f in slices.values())))
    lists = {label: {} for label in blobs}
    for done, user in enumerate(users):
        past = with_conf.get(user, EMPTY)
        if user in seed_times:
            times, known = seed_times[user], None   # chưa biết họ đã bỏ gì
        else:
            times = extra.times.get(user, np.zeros(0))[-len(past.positions):]
            known = user
        for label, (blob, _) in blobs.items():
            if len(past.positions):
                ids, scores = ranked_candidates(blob, past, times, known)
                top = ids[np.argsort(-scores, kind="stable")[:DEPTH]].tolist()
            else:
                top = []
            if len(top) < DEPTH:
                seen = set(past.positions.tolist()) | set(top)
                top += [int(i) for i in popular if i not in seen][:DEPTH - len(top)]
            lists[label][user] = top
        if done % 2000 == 1999:
            log(f"  {done + 1:,}/{len(users):,} người")

    reverse = {v: k for k, v in item_index.items()}
    report = {"methods": {}, "rankers": {}}
    per_user = {}
    for label, (_, bundle) in blobs.items():
        report["rankers"][label] = {"features": bundle["features"],
                                    "trees": bundle["trees"],
                                    "gain": bundle["gain"]}

        def recommend(user, _items, chosen=lists[label]):
            return [reverse[i] for i in chosen[user][:10]]

        row = report["methods"][label] = {}
        for name in SLICES:
            got = metrics.evaluate(recommend, slices[name], combined, k=10,
                                   max_users=10**9, catalog_size=len(item_index),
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
    # danh sách gợi ý theo người và gói phục vụ: chỉ nằm cục bộ
    np.savez_compressed(args.work / "recs.npz", users=np.array(users),
                        items=np.array([lists["rerank"][u] for u in users]))
    with open(args.work / "model.pkl", "wb") as handle:
        pickle.dump(blobs["rerank"][0], handle, protocol=5)
    (args.work / "rerank_v2.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("rank", "test"))
    parser.add_argument("--config", default=MAIN, choices=list(LABELS))
    parser.add_argument("--tables", type=Path,
                        default=Path("data/processed_v3/fix/exp_ani"))
    parser.add_argument("--data", type=Path,
                        default=Path("data/processed_v3/fix/ani"))
    parser.add_argument("--work", type=Path,
                        default=Path("data/processed_v3/fix/v2_ani"))
    parser.add_argument("--ease-reg", type=float, default=800.0)
    args = parser.parse_args()
    (rank_stage if args.stage == "rank" else test_stage)(args)


if __name__ == "__main__":
    main()
