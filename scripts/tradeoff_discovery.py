"""Đường đánh đổi giữa độ chính xác và khám phá của hệ xếp hạng nhiều nguồn.

    python scripts/tradeoff_discovery.py --out-dir data/processed \
        --out docs/report/ket-qua/anilist_kham_pha.json

Điểm = điểm bộ xếp hạng (chuẩn hoá theo từng người) - λ * độ phổ biến (chuẩn
hoá). Đây là mô tả đánh đổi trên test, KHÔNG dùng để chọn λ cho số kết quả.
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_embedding import build_histories, load_state, preprocess_slices

from truyen_reco.evaluation import metrics
from truyen_reco.models.rerank import (
    History,
    build_histories_with_confidence,
    discovery_scores,
    ranked_candidates,
)

LAMBDAS = (0.0, 0.1, 0.2, 0.4, 0.8, 1.6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    state = load_state(args.out_dir)
    train, test, item_index = state["train"], state["test"], state["item_index"]
    cold = state["cold_users"]
    with open(args.model or args.out_dir / "rerank/model.pkl", "rb") as handle:
        blob = pickle.load(handle)
    sources, extra = blob["sources"], blob.get("extra")

    history, seed, holdout = build_histories(train, cold, item_index)
    combined = dict(history)
    combined.update(seed)
    users_test = preprocess_slices(train, test)["all"]
    with_conf = build_histories_with_confidence(train, item_index)
    reverse = {v: k for k, v in item_index.items()}
    seed_times = {}
    for user, frame in cold[cold["user"].isin(seed)].groupby("user"):
        frame = frame.sort_values("event_time")
        frame = frame[frame["media_id"].isin(item_index.keys())]
        seed_times[user] = frame["event_time"].to_numpy()[:len(seed[user])]

    counts = np.bincount(train["media_id"].map(item_index).dropna().astype(int),
                         minlength=len(item_index))
    # đuôi dài: mọi truyện ngoài nhóm đầu chiếm một nửa tổng lượt đọc
    order = np.argsort(-counts, kind="stable")
    head = order[:np.searchsorted(np.cumsum(counts[order]), counts.sum() / 2) + 1]
    tail = np.ones(len(item_index), dtype=bool)
    tail[head] = False

    cache = {}
    rows = []
    for lam in LAMBDAS:
        shown = []

        def recommend(user, items, lam=lam, shown=shown):
            if user not in cache:
                past = with_conf.get(user)
                if past is None:
                    positions = np.asarray(seed.get(user, ()), dtype=np.int64)
                    past = History(positions, np.ones(len(positions)))
                if len(past.positions):
                    times, known = None, None
                    if extra is not None:
                        if user in seed:
                            times = seed_times[user]
                        else:
                            times = extra.times[user][-len(past.positions):]
                            known = user
                    cache[user] = ranked_candidates(blob, past, times, known)
                else:
                    cache[user] = (np.argsort(-sources.pop_score)[:10], None)
            ids, scores = cache[user]
            if scores is not None:
                ids = ids[np.argsort(-discovery_scores(scores, counts[ids], lam),
                                     kind="stable")]
            top = [int(i) for i in ids[:10]]
            shown.extend(top)
            return [reverse[i] for i in top]

        got = metrics.evaluate(recommend, users_test, combined, k=10,
                               max_users=10**9, catalog_size=len(item_index))
        row = {"lambda": lam, "ndcg": got["ndcg"], "hit_rate": got["hit_rate"],
               "coverage": got["coverage"],
               "tail_share": float(tail[shown].mean()),
               "n_users": got["users_evaluated"]}
        rows.append(row)
        print(f"λ={lam:<4} NDCG {row['ndcg']:.4f}  HR {row['hit_rate']:.4f}  "
              f"phủ {row['coverage']:.4f}  đuôi dài {row['tail_share']:.3f}",
              flush=True)

    args.out.write_text(json.dumps(
        {"head_items": int(len(head)), "rows": rows},
        ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
