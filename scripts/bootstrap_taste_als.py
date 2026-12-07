"""L3: ALS đã lưu so với ALS học đúng train của nhánh `taste`.

    python scripts/bootstrap_taste_als.py --out-dir data/processed_v2 \
        --out docs/report/ket-qua/anilist_taste_als.json

Chỉ đo vế ALS, không huấn luyện hai tháp. Phép chia `taste` tái lập được (seed
cố định) và chấm đúng cỡ mẫu 1.500 người như lần chạy đã công bố.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")

from bootstrap_score import clean, commit
from train_embedding import (
    als_recommender,
    build_histories,
    load_state,
    preprocess_slices,
    taste_split,
)

from truyen_reco.evaluation import bootstrap, metrics
from truyen_reco.evaluation.als_refit import fit_als


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    state = load_state(args.out_dir)
    item_index = state["item_index"]
    reverse = {v: k for k, v in item_index.items()}
    train, test = taste_split(pd.concat([state["train"], state["test"]]))
    history, seed, _ = build_histories(train, state["cold_users"], item_index)
    combined = {**history, **seed}
    positions = train["media_id"].map(item_index).dropna().astype(int)
    counts = np.bincount(positions, minlength=len(item_index))
    slices = preprocess_slices(train, test)

    models = {
        "ALS đã lưu (train theo thời gian)": (
            state["als_user"], state["als_item"], state["als_user_index"]),
        "ALS học lại trên train taste": fit_als(train, item_index),
    }
    report = {"commit": commit(), "slices": {}}
    for name in ("all", "warm"):
        values, row = [], {}
        for label, (users, items, index) in models.items():
            got = metrics.evaluate(
                als_recommender(users, items, index, counts, reverse),
                slices[name], combined, max_users=10**9, return_per_user=True)
            per_user = got.pop("per_user")
            values.append(np.array([per_user[u][0] for u in sorted(per_user)]))
            sampled = metrics.evaluate(
                als_recommender(users, items, index, counts, reverse),
                slices[name], combined, max_users=1500)
            row[label] = {"ndcg_all_users": got["ndcg"],
                          "n_users": len(per_user),
                          "ndcg_1500_users": sampled["ndcg"],
                          "recall_1500_users": sampled["recall"]}
            print(name, label, row[label], flush=True)
        row["refit_minus_saved"] = bootstrap.paired_bootstrap(values[1], values[0])
        report["slices"][name] = row

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(clean(report), ensure_ascii=False, indent=1),
                        encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
