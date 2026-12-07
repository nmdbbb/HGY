"""Chấm theo giao thức đã đóng băng và lưu NDCG từng người để bootstrap.

    python scripts/bootstrap_score.py --out-dir data/processed_v2 --tag nen --baselines
    python scripts/bootstrap_score.py --out-dir data/processed_v2 --tag truoc \
        --blobs two_tower_feed.pt two_tower_gated.pt two_tower_discover.pt \
        --route two_tower_feed.pt two_tower_gated.pt

Giao thức: `docs/report/tieu-chi-danh-gia.md`. Mọi phương pháp chấm toàn bộ
người của mỗi lát, đi qua cùng `metrics.evaluate`. Ghi hai tệp:

- `<out-dir>/<tag>.json`            số tổng hợp
- `<out-dir>/per_user/<tag>.npz`    NDCG@10 từng người, khoá "phương pháp|lát",
                                    thứ tự theo mã người đã sắp (không lưu mã)
"""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")
torch.set_num_threads(min(4, torch.get_num_threads()))

from crossarm_knn import knn_recommender
from train_embedding import (
    als_recommender,
    build_histories,
    load_state,
    make_recommender,
    preprocess_slices,
    static_recommender,
)

from truyen_reco.evaluation import metrics
from truyen_reco.models.knn import top_k_neighbours
from truyen_reco.models.two_tower import RoutedTwoTower, ServedTwoTower

SLICES = ("all", "warm", "sparse_user", "new_user", "new_item")


def with_fallback(recommend, fallback):
    """Người mà phương pháp không chấm được thì rơi về phổ biến, không bị bỏ."""
    def wrapped(user, history):
        return recommend(user, history) or fallback(user, history)
    return wrapped


def pool_recommender(served, reverse, allowed, k):
    """Như `top_k` nhưng chỉ xếp các truyện trong `allowed` (mặt nạ bool)."""
    def recommend(user, history):
        values = served.scores(user, list(history)).astype(float)
        values[~allowed] = -np.inf
        if len(history):
            values[np.asarray(history, dtype=int)] = -np.inf
        top = np.argpartition(-values, k)[:k]
        top = top[np.argsort(-values[top])]
        return [reverse[int(i)] for i in top if np.isfinite(values[i])]
    return recommend


def clean(value):
    """NaN không phải JSON hợp lệ."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (float, np.floating)):
        return None if math.isnan(value) else float(value)
    return value


def commit():
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          check=False, capture_output=True, text=True,
                          cwd=Path(__file__).parent).stdout.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--blobs", nargs="*", default=[])
    parser.add_argument("--route", nargs=2, metavar=("COLD", "WARM"))
    parser.add_argument("--baselines", action="store_true")
    args = parser.parse_args()

    started = time.monotonic()
    state = load_state(args.out_dir)
    item_index = state["item_index"]
    reverse = {v: k for k, v in item_index.items()}
    train, test, cold = state["train"], state["test"], state["cold_users"]
    history, seed, holdout = build_histories(train, cold, item_index)
    combined = dict(history)
    combined.update(seed)
    slices = dict(preprocess_slices(train, test))
    slices["new_user"] = cold[[m in holdout.get(u, set())
                               for u, m in zip(cold["user"], cold["media_id"])]]

    n_items = len(item_index)
    positions = train["media_id"].map(item_index).dropna().astype(int)
    train_counts = np.bincount(positions, minlength=n_items)

    report = {"commit": commit(), "out_dir": args.out_dir.name, "k": args.k,
              "methods": {}}
    per_user = {}

    def score(label, recommend, names=SLICES):
        row = report["methods"].setdefault(label, {})
        line = f"{label:<28}"
        for name in names:
            got = metrics.evaluate(
                recommend, slices[name], combined, k=args.k,
                max_users=10**9, catalog_size=n_items, return_per_user=True)
            values = got.pop("per_user")
            per_user[f"{label}|{name}"] = np.array(
                [values[u][0] for u in sorted(values)])
            got["n_users"] = len(values)
            row[name] = got
            line += f" {name}={got['ndcg']:.4f}"
        print(line + f"  ({time.monotonic() - started:.0f}s)", flush=True)

    if args.baselines:
        popular = static_recommender(train_counts, reverse, args.k)
        recent = train[train["event_time"]
                       > state["cutoff"] - np.timedelta64(60, "D")]
        recent_positions = recent["media_id"].map(item_index).dropna().astype(int)
        score("popularity", popular)
        score("trending60", static_recommender(
            np.bincount(recent_positions, minlength=n_items), reverse, args.k))
        score("als", als_recommender(
            state["als_user"], state["als_item"], state["als_user_index"],
            train_counts, reverse, args.k))

        rows, cols = [], []
        for position, items in enumerate(history.values()):
            rows.extend([position] * len(items))
            cols.extend(items)
        matrix = sparse.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(len(history), n_items))
        del rows, cols
        similarity = top_k_neighbours(matrix, k=500, shrink=0.0)
        score("itemknn", with_fallback(
            knn_recommender(similarity, reverse, args.k), popular))
        for length in (2, 5, 10):
            score(f"sessionknn{length}", with_fallback(
                knn_recommender(similarity, reverse, args.k, length, 0.7),
                popular))

    new_only = train_counts == 0
    served = {}
    for name in args.blobs:
        label = Path(name).stem.removeprefix("two_tower_")
        served[label] = ServedTwoTower.load(args.out_dir / name)
        score(label, make_recommender(served[label], reverse, args.k))
        score(f"{label}@new_only",
              pool_recommender(served[label], reverse, new_only, args.k),
              names=("new_item",))
    if args.route:
        routed = RoutedTwoTower(*(ServedTwoTower.load(args.out_dir / n)
                                  for n in args.route))
        score("auto", make_recommender(routed, reverse, args.k))

    (args.out_dir / "per_user").mkdir(exist_ok=True)
    np.savez_compressed(args.out_dir / "per_user" / f"{args.tag}.npz", **per_user)
    path = args.out_dir / f"{args.tag}.json"
    path.write_text(json.dumps(clean(report), ensure_ascii=False, indent=1),
                    encoding="utf-8")
    print(f"-> {path}  ({(time.monotonic() - started) / 60:.1f} phút)")


if __name__ == "__main__":
    main()
