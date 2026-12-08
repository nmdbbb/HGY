"""So các cấu hình bộ xếp hạng trên nhóm `held` của validation.

    python scripts/exp_rerank_eval.py base +drop +windows ...

Mỗi tên là một cấu hình trong CONFIGS; cấu hình đầu tiên làm mốc. In NDCG@10,
tỉ lệ trúng và chênh lệch ghép cặp (bootstrap 95%) so với mốc.
Chỉ import numpy và lightgbm.
"""

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

OUT = Path("data/processed_v3/exp_rerank")
ITEM = ("trend7", "trend30", "trend180", "ratio30", "growth", "first_seen",
        "median_lag")
USER = ("u_idle", "u_recent_n", "u_pop", "pop_gap", "u_item_age", "age_gap")
RECENT = ("knn_last1", "knn_last3", "ease_decay", "rp3_decay", "session",
          "ease_recent")
PARAMS = {"objective": "lambdarank", "learning_rate": 0.03, "num_leaves": 31,
          "min_data_in_leaf": 200, "bagging_fraction": 0.8, "bagging_freq": 1,
          "feature_fraction": 0.8, "lambda_l2": 5.0,
          "lambdarank_truncation_level": 30, "num_threads": 4,
          "metric": "ndcg", "eval_at": [10], "verbose": -1}


def config(groups=(), windows=(80,), negatives=200, block=False, tag="",
           exclude=(), **params):
    return {"groups": groups, "windows": windows, "negatives": negatives,
            "block": block, "tag": tag, "exclude": exclude, "params": params}


CONFIGS = {
    "base": config(),
    "+drop": config(block=True),
    "+windows": config(windows=(80, 70, 60)),
    "+item": config(groups=ITEM),
    "+user": config(groups=USER),
    "+recent": config(groups=RECENT),
    "+feats": config(groups=ITEM + USER + RECENT),
    "+neg500": config(negatives=500),
    "+leaves63": config(num_leaves=63),
    "+trunc10": config(lambdarank_truncation_level=10),
    "+trunc100": config(lambdarank_truncation_level=100),
    "combo": config(groups=ITEM + USER + RECENT, windows=(80, 70, 60),
                    block=True),
    "combo500": config(groups=ITEM + USER + RECENT, windows=(80, 70, 60),
                       block=True, negatives=500),
    "combo_slow": config(groups=ITEM + USER + RECENT, windows=(80, 70, 60),
                         block=True, negatives=500, learning_rate=0.015,
                         min_data_in_leaf=500),
    "no_content": config(groups=ITEM + USER + RECENT, windows=(80, 70, 60),
                         block=True, negatives=500,
                         exclude=("theme_sim", "creator_sim", "art_sim",
                                  "country_share")),
    "no_art": config(groups=ITEM + USER + RECENT, windows=(80, 70, 60),
                     block=True, negatives=500, exclude=("art_sim",)),
    "wide300": config(groups=ITEM + USER + RECENT, windows=(80, 70, 60),
                      block=True, negatives=500, tag="_n300"),
}
CACHE = {}


def tables(window, tag=""):
    key = f"{window}{tag}"
    if key not in CACHE:
        CACHE[key] = dict(np.load(OUT / f"table_{key}.npz"))
    return CACHE[key]


def groups_of(data, kind):
    sizes = data[f"{kind}|size"]
    ends = np.cumsum(sizes)
    return list(zip(ends - sizes, ends))


def sample(data, kind, users, columns, negatives, rng):
    x, y = data[f"{kind}|x"], data[f"{kind}|y"]
    spans = groups_of(data, kind)
    rows, sizes = [], []
    for u in users:
        start, end = spans[u]
        label = y[start:end]
        wrong = np.flatnonzero(~label)
        if len(wrong) > negatives:
            wrong = rng.choice(wrong, negatives, replace=False)
        keep = rng.permutation(np.concatenate([np.flatnonzero(label), wrong]))
        rows.append(start + keep)
        sizes.append(len(keep))
    rows = np.concatenate(rows)
    return x[np.ix_(rows, columns)], y[rows].astype(np.int8), sizes


def train(cfg, columns, seed):
    rng = np.random.default_rng(seed)
    fit_x, fit_y, fit_g, dev = [], [], [], []
    main = tables(80, cfg["tag"])
    held_out = {}
    for kind in ("pool_known", "pool_new"):
        n = len(main[f"{kind}|size"])
        order = np.random.default_rng(seed).permutation(n)
        held_out[kind] = order[:n // 5]
        dev.append(sample(main, kind, order[:n // 5], columns, 500, rng))
    for window in cfg["windows"]:
        data = tables(window, cfg["tag"])
        for kind in ("pool_known", "pool_new"):
            n = len(data[f"{kind}|size"])
            users = np.arange(n)
            if window == 80:
                users = np.setdiff1d(users, held_out[kind])
            x, y, g = sample(data, kind, users, columns, cfg["negatives"], rng)
            fit_x.append(x)
            fit_y.append(y)
            fit_g.extend(g)
    train_set = lgb.Dataset(np.vstack(fit_x), np.concatenate(fit_y), group=fit_g)
    dev_set = lgb.Dataset(
        np.vstack([d[0] for d in dev]), np.concatenate([d[1] for d in dev]),
        group=[s for d in dev for s in d[2]], reference=train_set)
    return lgb.train(
        {**PARAMS, **cfg["params"], "seed": seed}, train_set,
        num_boost_round=1500, valid_sets=[dev_set],
        callbacks=[lgb.early_stopping(80, verbose=False)])


def predict(booster, data, kind, columns):
    return booster.predict(data[f"{kind}|x"][:, columns],
                           num_iteration=booster.best_iteration)


def score(predicted, data, kind, block):
    # người mới chỉ đưa 3 bộ mồi: hệ không biết họ đã bỏ gì, nên không chặn
    if block and kind == "held_known":
        predicted = np.where(data[f"{kind}|drop"], -np.inf, predicted)
    y = data[f"{kind}|y"]
    gain = 1.0 / np.log2(np.arange(10) + 2)
    ndcg, hit = [], []
    for (start, end), total in zip(groups_of(data, kind), data[f"{kind}|total"]):
        top = np.argsort(-predicted[start:end], kind="stable")[:10]
        got = y[start:end][top]
        ndcg.append((got * gain[:len(got)]).sum() / gain[:min(total, 10)].sum())
        hit.append(got.any())
    return np.array(ndcg), np.array(hit, float)


def interval(diff, rounds=4000):
    rng = np.random.default_rng(0)
    picks = rng.integers(0, len(diff), (rounds, len(diff)))
    return np.percentile(diff[picks].mean(axis=1), [2.5, 97.5])


def main():
    global OUT
    args = sys.argv[1:]
    if args and args[0].startswith("--dir="):
        OUT = Path(args.pop(0)[6:])
    names = args or list(CONFIGS)
    base, report = {}, {}
    for name in names:
        cfg = CONFIGS[name]
        data = tables(80, cfg["tag"])
        columns_all = list(data["names"])
        base_columns = columns_all[:22]
        columns = [columns_all.index(c) for c in base_columns + list(cfg["groups"])]
        runs = {k: [] for k in ("held_known", "held_new")}
        trees = []
        summed = {kind: 0.0 for kind in runs}
        for seed in range(3):
            booster = train(cfg, columns, seed)
            trees.append(booster.best_iteration)
            for kind in runs:
                predicted = predict(booster, data, kind, columns)
                summed[kind] = summed[kind] + predicted
                runs[kind].append(score(predicted, data, kind, cfg["block"]))
        line = [f"{name:<11}"]
        row = report[name] = {"trees": trees}
        for kind, values in runs.items():
            ndcg = np.mean([v[0] for v in values], axis=0)
            hit = np.mean([v[1] for v in values], axis=0)
            if kind not in base:
                base[kind] = ndcg
            low, high = interval(ndcg - base[kind])
            row[kind] = {"ndcg": float(ndcg.mean()), "hit": float(hit.mean()),
                         "diff": float((ndcg - base[kind]).mean()),
                         "ci": [float(low), float(high)], "n": len(ndcg)}
            joint, joint_hit = score(summed[kind] / 3, data, kind, cfg["block"])
            low2, high2 = interval(joint - base[kind])
            row[kind]["ensemble"] = {
                "ndcg": float(joint.mean()), "hit": float(joint_hit.mean()),
                "diff": float((joint - base[kind]).mean()),
                "ci": [float(low2), float(high2)]}
            line.append(f"{kind[5:]}: {ndcg.mean():.4f} hit {hit.mean():.3f} "
                        f"Δ{(ndcg - base[kind]).mean():+.4f} [{low:+.4f},{high:+.4f}] "
                        f"ens {joint.mean():.4f} hit {joint_hit.mean():.3f} "
                        f"Δ{(joint - base[kind]).mean():+.4f} [{low2:+.4f},{high2:+.4f}]")
        print(" | ".join(line), f"cây {trees}", flush=True)
    path = OUT / "report.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**old, **report}, indent=1))


if __name__ == "__main__":
    main()
