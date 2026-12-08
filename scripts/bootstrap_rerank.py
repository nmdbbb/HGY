"""Bootstrap ghép cặp + Holm cho hệ xếp hạng hai tầng nhiều nguồn.

    python scripts/bootstrap_rerank.py --rerank data/processed_v3/rerank \\
        --baselines data/processed_v2/per_user/nen.npz \\
        --out docs/report/ket-qua/anilist_rerank.json

Hai tệp NDCG từng người được xếp theo cùng danh sách người (sorted). Điều đó
được KIỂM bằng cách so mảng của baseline phổ biến, vốn tính ở cả hai bên.
Tệp ra chỉ chứa số tổng hợp, không có mã người đọc.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from truyen_reco.evaluation.bootstrap import holm, paired_bootstrap, verdict

SLICES = ("all", "warm", "sparse_user", "new_user")
EXTERNAL = ("trending60", "itemknn", "sessionknn10")
INTERNAL = ("pop", "als", "ease", "rp3")


def compare(pairs):
    rows = []
    for a, b, name, x, y in pairs:
        row = {"a": a, "b": b, "slice": name, **paired_bootstrap(x, y)}
        row["relative"] = row["diff"] / row["mean_b"] if row["mean_b"] else None
        rows.append(row)
    for row, adjusted in zip(rows, holm([r["p"] for r in rows])):
        row["p_holm"] = adjusted
        row["verdict"] = verdict(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rerank", required=True, type=Path)
    parser.add_argument("--baselines", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    ours = np.load(args.rerank / "per_user.npz")
    theirs = np.load(args.baselines)
    for name in SLICES:
        if not np.allclose(ours[f"pop|{name}"], theirs[f"popularity|{name}"]):
            raise SystemExit(f"lát {name}: hai tệp không cùng thứ tự người")

    report = json.loads((args.rerank / "rerank.json").read_text("utf-8"))
    main_family = [("rerank", b, s, ours[f"rerank|{s}"], ours[f"{b}|{s}"])
                   for s in SLICES for b in INTERNAL]
    main_family += [("rerank", b, s, ours[f"rerank|{s}"], theirs[f"{b}|{s}"])
                    for s in SLICES for b in EXTERNAL]
    report["comparisons"] = compare(main_family)
    report["simple_methods"] = compare(
        [(a, b, s, ours[f"{a}|{s}"], theirs[f"{b}|{s}"])
         for s in SLICES for a, b in (("ease", "als"), ("rp3", "itemknn"),
                                      ("rp3", "sessionknn10"))])
    for key, other in (("content", "rerank_no_content"),
                       ("art", "rerank_no_art")):
        if f"{other}|{SLICES[0]}" in ours:
            report[key] = compare(
                [("rerank", other, s, ours[f"rerank|{s}"],
                  ours[f"{other}|{s}"]) for s in SLICES])
    for name in EXTERNAL:
        report["methods"][name] = {
            s: {"ndcg": float(theirs[f"{name}|{s}"].mean()),
                "n_users": len(theirs[f"{name}|{s}"])} for s in SLICES}
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    for key in ("comparisons", "simple_methods", "content"):
        for r in report.get(key, []):
            print(f"{r['a']:>7} - {r['b']:<18} {r['slice']:<12} "
                  f"{r['diff']:+.4f} [{r['ci_low']:+.4f}; {r['ci_high']:+.4f}] "
                  f"{r['relative']:+.1%}  {r['verdict']}")


if __name__ == "__main__":
    main()
