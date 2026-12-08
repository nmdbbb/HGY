"""Hai phép đo bổ sung trên phần kiểm tra, chỉ ghi số gộp.

    python scripts/eval_fusion_series.py --data <dir> --work <v2 dir> \
        --fusion-out <json> [--series-out <json>]

(1) Gộp thứ hạng đối ứng (RRF) trên cùng bảy nguồn của tầng xếp hạng (không
    chặn truyện đã bỏ dở), để đo phần do mô hình học đem lại so với việc chỉ gộp bảy nguồn.
(2) Truyện cùng bộ: chấm lại sau khi bỏ mọi truyện thuộc bộ đã có trong lịch sử
    khỏi cả danh sách lẫn đáp án (cần `series_map.parquet`).
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_embedding import build_histories, load_state, preprocess_slices

from truyen_reco.evaluation import metrics
from truyen_reco.evaluation.bootstrap import paired_bootstrap
from truyen_reco.models.rerank import (
    SOURCES,
    History,
    build_histories_with_confidence,
)

SLICES = ("all", "warm", "sparse_user", "new_user")
RRF_CONSTANT = 60
DEPTH = 50


def ranked(values, size):
    """`size` vị trí điểm cao nhất, chỉ giữ điểm dương."""
    top = np.argpartition(-values, size - 1)[:size]
    top = top[np.argsort(-values[top], kind="stable")]
    return top[values[top] > 0]


def fill(top, seen, popular, size):
    top = [int(i) for i in top[:size]]
    taken = seen | set(top)
    return top + [int(i) for i in popular if int(i) not in taken][:size - len(top)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True,
                        help="thư mục có model.pkl, recs.npz, per_user.npz")
    parser.add_argument("--fusion-out", type=Path, required=True)
    parser.add_argument("--series-out", type=Path)
    args = parser.parse_args()

    state = load_state(args.data)
    item_index, train, cold = state["item_index"], state["train"], state["cold_users"]
    _, seed, holdout = build_histories(train, cold, item_index)
    histories = build_histories_with_confidence(train, item_index)
    for user, positions in seed.items():
        histories[user] = History(np.asarray(positions), np.ones(len(positions)))
    slices = dict(preprocess_slices(train, state["test"]))
    slices["new_user"] = cold[[m in holdout.get(u, set())
                               for u, m in zip(cold["user"], cold["media_id"])]]
    answers = {
        name: {u: {item_index[m] for m in g if m in item_index}
               for u, g in slices[name].groupby("user")["media_id"]}
        for name in SLICES}

    with open(args.work / "model.pkl", "rb") as handle:
        sources = pickle.load(handle)["sources"]
    popular = np.argsort(-sources.pop_score, kind="stable")[:DEPTH + 10]
    users = sorted(set().union(*(set(answers[name]) for name in SLICES)))

    fused, nearest = {}, {}
    for done, user in enumerate(users):
        past = histories.get(user)
        if past is None or not len(past.positions):
            fused[user] = nearest[user] = fill([], set(), popular, DEPTH)
            continue
        scores = sources.scores(past)
        seen = set(past.positions.tolist())
        total = {}
        for name in SOURCES:
            values = np.asarray(scores[name], dtype=np.float64).copy()
            values[past.positions] = -np.inf
            for place, item in enumerate(ranked(values, sources.per_source)):
                total[int(item)] = total.get(int(item), 0.0) + 1 / (
                    RRF_CONSTANT + place + 1)
            if name == "recent":
                nearest[user] = fill(ranked(values, DEPTH), seen, popular, DEPTH)
        best = sorted(total, key=lambda i: (-total[i], i))
        fused[user] = fill(best, seen, popular, DEPTH)
        if done % 2000 == 1999:
            print(f"  {done + 1:,}/{len(users):,} người", flush=True)

    saved = np.load(args.work / "per_user.npz")
    fusion = {}
    for name in SLICES:
        ordered = sorted(answers[name])
        values = np.array([metrics.ndcg_at_k(fused[u], answers[name][u], 10)
                           for u in ordered])
        ours = saved[f"rerank|{name}"]
        assert len(ours) == len(values), (name, len(ours), len(values))
        test = paired_bootstrap(ours, values)
        fusion[name] = {
            "n_users": len(values), "rrf": float(values.mean()),
            "rerank": float(ours.mean()),
            "recent": float(np.mean([metrics.ndcg_at_k(
                nearest[u], answers[name][u], 10) for u in ordered])),
            "diff": float(test["diff"]), "ci_low": float(test["ci_low"]),
            "ci_high": float(test["ci_high"])}
        print(name, fusion[name], flush=True)
    args.fusion_out.write_text(json.dumps(fusion, ensure_ascii=False, indent=2))

    if not args.series_out:
        return
    table = pd.read_parquet(args.data / "series_map.parquet",
                            columns=["media_id", "series_title"])
    series = {item_index[m]: str(t).strip()
              for m, t in zip(table["media_id"], table["series_title"])
              if m in item_index and pd.notna(t) and str(t).strip()}
    stored = np.load(args.work / "recs.npz")
    ours = {str(u): row.tolist() for u, row in zip(stored["users"], stored["items"])}

    report = {"catalog_with_series": len(series) / len(item_index), "slices": {}}
    for name in SLICES:
        mine, repeated = {}, {}
        for user, wanted in answers[name].items():
            past = histories.get(user)
            seen = past.positions.tolist() if past is not None else []
            mine[user] = {series[i] for i in seen if i in series}
            repeated[user] = {i for i in wanted if series.get(i) in mine[user]}
        kept = sorted(u for u in answers[name] if answers[name][u] - repeated[u])
        row = report["slices"][name] = {
            "n_users": len(answers[name]), "n_users_kept": len(kept),
            "answer_share": sum(map(len, repeated.values()))
            / sum(map(len, answers[name].values()))}
        for label, lists in (("rerank", ours), ("recent", nearest)):
            hits = sum(len(set(lists[str(u)][:10]) & answers[name][u])
                       for u in answers[name])
            same = sum(len(set(lists[str(u)][:10]) & repeated[u])
                       for u in answers[name])
            row[label] = {
                "ndcg": float(np.mean([metrics.ndcg_at_k(
                    lists[str(u)][:10], answers[name][u], 10)
                    for u in answers[name]])),
                "hit_share": same / max(hits, 1),
                "ndcg_without": float(np.mean([metrics.ndcg_at_k(
                    [i for i in lists[str(u)] if series.get(i) not in mine[u]][:10],
                    answers[name][u] - repeated[u], 10) for u in kept]))}
        print(name, row, flush=True)
    args.series_out.write_text(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
