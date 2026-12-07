"""So hai tháp huấn luyện lại (M1+M2 đã sửa, pace sạch) với baseline và hệ mới.

    python scripts/bootstrap_retrain.py [anilist|goodreads]

Đọc NDCG từng người (ngoài git), ghi số tổng hợp vào docs/report/ket-qua/.
Nhiều seed thì lấy trung bình NDCG theo người trước khi bootstrap (tiêu chí đã
chốt), và ghi thêm điểm từng seed.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from truyen_reco.evaluation.bootstrap import holm, paired_bootstrap, verdict

SLICES = ("all", "warm", "sparse_user", "new_user")
BASELINES = ("popularity", "als", "itemknn", "sessionknn10")
DATA = ROOT / "data"
# (NDCG từng người của đối thủ, của hệ nhiều nguồn, thư mục hai tháp huấn luyện lại)
SOURCES = {
    "anilist": ("processed_v2/per_user/nen.npz",
                "processed_v3/rerank/per_user.npz", "processed_v3/per_user"),
    "goodreads": ("processed_gr_v2/per_user/nen.npz",
                  "processed_v3/rerank_gr/per_user.npz",
                  "processed_v3/gr/per_user"),
}


def family(pairs):
    rows = [{"a": a, "b": b, "slice": s, **paired_bootstrap(x, y)}
            for a, b, s, x, y in pairs]
    for row, adjusted in zip(rows, holm([r["p"] for r in rows])):
        row["p_holm"] = adjusted
        row["verdict"] = verdict(row)
        row["relative"] = row["diff"] / row["mean_b"] if row["mean_b"] else None
    return rows


def main():
    dataset = sys.argv[1] if len(sys.argv) > 1 else "anilist"
    baselines, reranked, towers = SOURCES[dataset]
    base = np.load(DATA / baselines)
    ours = np.load(DATA / reranked)
    # hai hệ phải được chấm trên cùng người, cùng thứ tự
    for name in SLICES:
        assert np.allclose(base[f"popularity|{name}"], ours[f"pop|{name}"])
    runs = sorted((DATA / towers).glob("retrain*.npz"))
    seeds = [np.load(path) for path in runs]

    def values(model, name):
        """Mảng [seed, người] của một engine trên một lát."""
        found = []
        for index, blob in enumerate(seeds):
            for key in blob.files:
                label, part = key.split("|")
                if part == name and (label == model
                                     or label.startswith(f"{model}_seed")):
                    found.append(blob[key])
        return np.array(found)

    report = {"n_seeds": {}, "methods": {}}
    mean = {}
    for model in ("feed", "gated", "auto"):
        report["methods"][model] = {}
        for name in SLICES:
            table = values(model, name)
            mean[model, name] = table.mean(axis=0)
            per_seed = table.mean(axis=1)
            report["methods"][model][name] = {
                "ndcg": float(per_seed.mean()), "seeds": per_seed.tolist(),
                "n_users": int(table.shape[1])}
            report["n_seeds"][model] = len(per_seed)

    report["vs_baselines"] = family(
        [(m, b, s, mean[m, s], base[f"{b}|{s}"])
         for s in SLICES for m in ("feed", "gated", "auto") for b in BASELINES])
    report["rerank_vs_two_tower"] = family(
        [("rerank", m, s, ours[f"rerank|{s}"], mean[m, s])
         for s in SLICES for m in ("feed", "gated", "auto")])

    criteria = {}
    for name in ("all", "warm"):
        best = max(BASELINES, key=lambda b: base[f"{b}|{name}"].mean())
        row = paired_bootstrap(base[f"{best}|{name}"], mean["auto", name])
        margin = 0.03 * row["mean_a"]
        criteria[f"T1_{name}"] = {"best_baseline": best, "upper": row["ci_high"],
                                  "margin": margin,
                                  "pass": bool(row["ci_high"] <= margin)}
    for tag, b in (("T6", "popularity"), ("T7", "itemknn")):
        row = paired_bootstrap(mean["auto", "new_user"], base[f"{b}|new_user"])
        relative = row["diff"] / row["mean_b"]
        criteria[tag] = {"relative": relative, "ci_low": row["ci_low"],
                         "pass": bool(relative >= 0.2 and row["ci_low"] > 0)}
    report["criteria"] = criteria

    out = ROOT / f"docs/report/ket-qua/{dataset}_retrain.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print("seed:", report["n_seeds"])
    for r in report["vs_baselines"]:
        if r["a"] == "auto" or (r["a"] == "feed" and r["slice"] == "all"):
            print(f"{r['a']:>5} - {r['b']:<13}{r['slice']:<12}{r['diff']:+.4f} "
                  f"[{r['ci_low']:+.4f}; {r['ci_high']:+.4f}] {r['verdict']}")
    for r in report["rerank_vs_two_tower"]:
        if r["b"] == "auto":
            print(f"rerank - auto {r['slice']:<12}{r['diff']:+.4f} {r['verdict']}")
    print(json.dumps(criteria))


if __name__ == "__main__":
    main()
