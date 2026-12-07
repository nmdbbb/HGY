"""T4/T5: tháp `discover` ở rổ truyện mới, có và không có bìa của truyện mới.

    python scripts/eval_discover_clean.py --out-dir data/processed_v3

Bìa AniList chỉ tải cho truyện phổ biến lúc thu thập, nên việc CÓ bìa rò rỉ độ
phổ biến. Bản "sạch" đặt khối bìa của mọi truyện mới về 0 (giữ nguyên trọng số),
và các đối thủ cũng không dùng bìa. Phán quyết lấy theo bản sạch. NDCG từng
người được trung bình qua các seed trước khi bootstrap (quy tắc đã chốt).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from baseline_new_item import (
    content_matrix,
    load_data,
    make_recommender,
    make_scorers,
    metrics,
)
from train_newitem import ablated

from truyen_reco.evaluation.bootstrap import holm, paired_bootstrap, verdict
from truyen_reco.models.two_tower import ServedTwoTower


def evaluate(data, scorer):
    got = metrics.evaluate(
        make_recommender(scorer, data, "new", 10), data["new_item"],
        data["history"], k=10, max_users=10**9,
        catalog_size=len(data["counts"]), return_per_user=True)
    per_user = got.pop("per_user")
    values = np.array([per_user[u][0] for u in sorted(per_user)])
    row = {k: got[k] for k in ("ndcg", "recall", "hit_rate")}
    row["n_users"] = len(values)
    return row, values


def tower_scorer(data, path, drop_new_art):
    served = ServedTwoTower.load(path)
    facets = data["facets"]
    base = content_matrix(facets)
    new = data["counts"] == 0
    ids = torch.arange(len(new))
    cold = torch.from_numpy(new.astype(np.float32)).unsqueeze(1)

    def vectors(content):
        raw = served.model.item_vectors(torch.from_numpy(content), ids)
        return raw - cold * served.model.item_id(ids)

    with torch.no_grad():
        error = float((vectors(base) - served.item_raw).abs().max())
        if error > 1e-4:
            raise SystemExit(f"dữ liệu và trọng số lệch nhau: {error}")
        if drop_new_art:
            content = base.copy()
            width = facets["art"].shape[1]  # khối bìa nằm cuối
            content[new, -width:] = 0.0
            served.item_unit = torch.nn.functional.normalize(vectors(content),
                                                             dim=1)
    return lambda user, history: served.scores(user, history)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data/processed_v3", type=Path)
    parser.add_argument("--out", type=Path,
                        default=ROOT / "docs/report/ket-qua/anilist_discover.json")
    args = parser.parse_args()
    data = load_data(args.out_dir)
    blobs = sorted(args.out_dir.glob("two_tower_discover_seed*.pt"))

    report = {"seeds": len(blobs), "methods": {}}
    per_user = {}
    clean_data = ablated(data, "không bìa")
    for name, scorer in make_scorers(clean_data, blob=None).items():
        report["methods"][name], per_user[name] = evaluate(clean_data, scorer)
    for label, drop in (("discover", True), ("discover, còn bìa", False)):
        rows, tables = [], []
        for path in blobs:
            row, values = evaluate(data, tower_scorer(data, path, drop))
            rows.append(row)
            tables.append(values)
        per_user[label] = np.mean(tables, axis=0)
        report["methods"][label] = {
            **{k: float(np.mean([r[k] for r in rows]))
               for k in ("ndcg", "recall", "hit_rate")},
            "n_users": rows[0]["n_users"],
            "per_seed_ndcg": [r["ndcg"] for r in rows]}

    rivals = [n for n in report["methods"] if not n.startswith("discover")]
    comparisons = [{"b": n, **paired_bootstrap(per_user["discover"], per_user[n])}
                   for n in rivals]
    for row, adjusted in zip(comparisons, holm([r["p"] for r in comparisons])):
        row["p_holm"] = adjusted
        row["verdict"] = verdict(row)
    report["comparisons"] = comparisons

    by_name = {r["b"]: r for r in comparisons}
    best = max(rivals, key=lambda n: report["methods"][n]["ndcg"])
    rules = [n for n in rivals
             if n not in ("tag TF-IDF", "hồi quy nội dung -> ALS")]
    relative = (report["methods"]["discover"]["ndcg"]
                / report["methods"][best]["ndcg"] - 1)
    report["criteria"] = {
        "T4": bool(by_name["tag TF-IDF"]["verdict"] == "hơn"
                   and all(by_name[n]["verdict"] != "kém" for n in rules)),
        "T5": bool(all(r["verdict"] == "hơn" for r in comparisons)
                   and relative >= 0.2),
        "best_rival": best, "relative_to_best": float(relative)}

    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    for name, row in report["methods"].items():
        print(f"{name:<28}NDCG {row['ndcg']:.4f}  HR {row['hit_rate']:.4f}  "
              f"người {row['n_users']}")
    for r in comparisons:
        print(f"discover - {r['b']:<26}{r['diff']:+.4f} "
              f"[{r['ci_low']:+.4f}; {r['ci_high']:+.4f}] {r['verdict']}")
    print(json.dumps(report["criteria"], ensure_ascii=False), report["seeds"],
          "seed")


if __name__ == "__main__":
    main()
