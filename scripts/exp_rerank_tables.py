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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from truyen_reco.models.rerank import (
    EXTRA,
    FEATURES,
    ExtraFeatures,
    History,
    MultiSource,
    build_histories_with_confidence,
    dropped_before,
    item_content,
)

DATA = Path("data/processed")
OUT = Path("data/processed_v3/exp_rerank")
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
    dropped = dropped_before(DATA / "interactions.parquet", item_index, cut, users)
    extra = ExtraFeatures(model, fit, item_index, cut, dropped, log=log)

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
