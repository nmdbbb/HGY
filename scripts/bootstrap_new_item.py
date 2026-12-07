"""Lát truyện mới: baseline của O1 cạnh `discover`, bootstrap ghép cặp (họ B).

    python scripts/bootstrap_new_item.py --out-dir data/processed_v2 \
        --out docs/report/ket-qua/anilist_new_item.json

Thêm hai chẩn đoán, KHÔNG thuộc họ phép so đã đóng băng:

- cỡ mẫu: `discover` đổi thế nào khi chỉ chấm một phần người (truy số 0,0173);
- độ nhạy với L2: thay `log_popularity` (chụp lúc crawl) của truyện mới bằng
  giá trị trung tính rồi chiếu lại bằng đúng trọng số đã lưu.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")
torch.set_num_threads(min(4, torch.get_num_threads()))

import baseline_new_item as base
from bootstrap_score import clean, commit
from train_embedding import content_matrix

from truyen_reco.evaluation import bootstrap, metrics
from truyen_reco.features.build_features import PACE_COLUMNS
from truyen_reco.models.two_tower import ServedTwoTower, unit

SIZES = (1000, 1500, 2000)


def without_columns(served, data, columns):
    """Bản sao `served` với vài cột của mặt `pace` ở truyện mới đặt về 0.

    Mặt đã chuẩn hoá theo cột nên 0 là mức trung bình. Truyện mới có vector ID
    bằng 0, nên vector của nó đúng bằng phép chiếu nội dung.
    """
    cold = data["counts"] == 0
    facets = dict(data["facets"])
    facets["pace"] = facets["pace"].copy()
    facets["pace"][np.ix_(cold, columns)] = 0.0
    content = torch.from_numpy(content_matrix(facets))
    copy = ServedTwoTower.__new__(ServedTwoTower)
    copy.__dict__.update(served.__dict__)
    with torch.no_grad():
        mask = torch.from_numpy(cold)
        copy.item_raw = served.item_raw.clone()
        copy.item_raw[mask] = served.model.content(content[mask])
        copy.item_unit = unit(copy.item_raw)
    return copy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--blob", default="two_tower_discover.pt")
    parser.add_argument("--baskets", nargs="+", choices=base.BASKETS,
                        default=list(base.BASKETS),
                        help="rổ phụ `all` chấm chậm hơn nhiều")
    args = parser.parse_args()

    data = base.load_data(args.out_dir)
    frame, history = data["new_item"], data["history"]
    n_items = len(data["counts"])
    scorers = base.make_scorers(data, args.blob)
    ours = Path(args.blob).stem.removeprefix("two_tower_")

    served = ServedTwoTower.load(args.out_dir / args.blob)
    diagnostics = {
        "discover, bỏ log_popularity": [PACE_COLUMNS.index("log_popularity")],
        "discover, bỏ cả mặt pace": list(range(len(PACE_COLUMNS))),
    }
    for name, columns in diagnostics.items():
        changed = without_columns(served, data, columns)
        scorers[name] = lambda u, h, m=changed: m.scores(u, h)

    def run(scorer, basket, seed=0, max_users=10**9):
        got = metrics.evaluate(
            base.make_recommender(scorer, data, basket, args.k, seed), frame,
            history, k=args.k, max_users=max_users, catalog_size=n_items,
            return_per_user=True)
        values = got.pop("per_user")
        return got, np.array([values[u][0] for u in sorted(values)])

    report = {"commit": commit(), "out_dir": args.out_dir.name,
              "new_items": int((data["counts"] == 0).sum()),
              "catalog": n_items, "baskets": {}, "comparisons": {}}
    per_user = {}
    for basket in args.baskets:
        rows = report["baskets"][basket] = {}
        for name, scorer in scorers.items():
            seeds = range(5) if name == base.RANDOM else (0,)
            runs = [run(scorer, basket, seed) for seed in seeds]
            row = {key: float(np.mean([r[0][key] for r in runs]))
                   for key in ("ndcg", "recall", "hit_rate", "coverage")}
            per_user[f"{name}|{basket}"] = np.mean([r[1] for r in runs], axis=0)
            row["n_users"] = len(per_user[f"{name}|{basket}"])
            rows[name] = row
            print(f"{basket:<5}{name:<34}{row['ndcg']:.4f}", flush=True)

        # Họ phép so: discover với từng baseline (không tính hai dòng chẩn đoán).
        compared = []
        for name in scorers:
            if name == ours or name in diagnostics:
                continue
            got = bootstrap.paired_bootstrap(per_user[f"{ours}|{basket}"],
                                             per_user[f"{name}|{basket}"])
            compared.append({"a": ours, "b": name, **got})
        for row, p in zip(compared,
                          bootstrap.holm([r["p"] for r in compared])):
            row["p_holm"] = p
            row["verdict"] = bootstrap.verdict(row)
        report["comparisons"][basket] = compared

    report["sample_size"] = {}
    for size in (*SIZES, 10**9) if "all" in args.baskets else ():
        got, values = run(scorers[ours], "all", max_users=size)
        report["sample_size"][str(len(values))] = {
            "ndcg": got["ndcg"], "coverage": got["coverage"]}
        print(f"cỡ mẫu {len(values):>5}: {got['ndcg']:.4f} "
              f"phủ {got['coverage']:.3f}")

    (args.out_dir / "per_user").mkdir(exist_ok=True)
    np.savez_compressed(args.out_dir / "per_user" / "new_item.npz", **per_user)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(clean(report), ensure_ascii=False, indent=1),
                        encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
