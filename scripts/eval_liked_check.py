"""Vì sao đáp án "chấm từ 70 điểm" đảo thứ hạng: cùng nhóm người, đổi tập đáp án.

    python scripts/eval_liked_check.py

Thăm dò trên test, chỉ ghi số gộp.
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_metrics_suite import Data, recommend_all

from truyen_reco.evaluation import metrics
from truyen_reco.evaluation.bootstrap import paired_bootstrap

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True,
                        help="gói của train_rerank, cho danh sách EASE")
    parser.add_argument("--recs", type=Path, required=True,
                        help="recs.npz của bộ xếp hạng cuối")
    args = parser.parse_args()
    data = Data(args.data)
    with open(args.base, "rb") as handle:
        blob = pickle.load(handle)
    test = pd.read_parquet(args.data / "test.parquet",
                           columns=["user", "media_id", "score", "status"])
    group = set(data.variants["cham_tu_70_diem"])
    test = test[test["user"].isin(group)]
    rated, status = test["score"].notna(), test["status"]
    variants = {
        "moi_dap_an": test,
        "co_cham_diem": test[rated],
        "cham_tu_70": test[test["score"] >= 70],
        "cham_duoi_70": test[test["score"] < 70],
        "khong_cham": test[~rated],
        "da_doc_xong": test[status == "COMPLETED"],
        "dang_doc": test[status == "CURRENT"],
    }
    lists = recommend_all(data, sorted(group), blob["sources"], {})
    stored = np.load(args.recs)
    lists["rerank"] = {u: [int(i) for i in row] for u, row in
                       zip(stored["users"].tolist(), stored["items"])}
    report = {"note": "thăm dò; cùng nhóm người có ít nhất một đáp án chấm từ 70"}
    for label, frame in variants.items():
        answers = data.answers(frame)
        users = sorted(answers)
        values = {m: np.array([metrics.ndcg_at_k(lists[m][u], answers[u], 10)
                               for u in users]) for m in ("ease", "rerank")}
        got = paired_bootstrap(values["rerank"], values["ease"])
        report[label] = {"n_users": len(users), "rerank": got["mean_a"],
                         "ease": got["mean_b"], "diff": got["diff"],
                         "ci": [got["ci_low"], got["ci_high"]]}
        print(f"{label:14s} n={len(users):5d} rerank={got['mean_a']:.4f} "
              f"ease={got['mean_b']:.4f} [{got['ci_low']:+.4f},{got['ci_high']:+.4f}]")
    Path("docs/report/ket-qua/anilist_chi_so_diem_cham.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
