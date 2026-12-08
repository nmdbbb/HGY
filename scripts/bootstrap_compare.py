"""Các họ phép so đã đóng băng, từ NDCG từng người đã lưu.

    python scripts/bootstrap_compare.py --out-dir data/processed_v2 \
        --dataset anilist --out docs/report/ket-qua/anilist_so_sanh.json

Đọc `<out-dir>/per_user/{nen,truoc,sau,hybrid}.npz` (do `bootstrap_score.py` và
`evaluate.py` ghi). Chỉ xuất số tổng hợp. Giao thức và luật đọc:
`docs/report/tieu-chi-danh-gia.md`.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from truyen_reco.evaluation import bootstrap

SLICES = ("all", "warm", "sparse_user", "new_user")
OURS = ("feed", "gated", "auto")
BASELINES = ("popularity", "trending60", "als", "itemknn", "sessionknn2",
             "sessionknn5", "sessionknn10")


def family(pairs):
    """`pairs`: (nhãn, lát, a, b, vector a, vector b). Holm trong cả họ."""
    rows = []
    for a_name, b_name, slice_name, a, b in pairs:
        rows.append({"a": a_name, "b": b_name, "slice": slice_name,
                     **bootstrap.paired_bootstrap(a, b)})
    for row, p in zip(rows, bootstrap.holm([r["p"] for r in rows])):
        row["p_holm"] = p
        row["verdict"] = bootstrap.verdict(row)
        row["relative"] = row["diff"] / row["mean_b"] if row["mean_b"] else None
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--dataset", required=True,
                        choices=("anilist", "goodreads"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--after-dir", type=Path,
                        help="thư mục chứa bản huấn luyện lại (vd processed_v3)")
    parser.add_argument("--after", default="sau",
                        help="tên tệp per_user của bản được chấm")
    args = parser.parse_args()

    folder = args.out_dir / "per_user"
    base = np.load(folder / "nen.npz")
    before = np.load(folder / "truoc.npz")
    after = np.load((args.after_dir or args.out_dir) / "per_user"
                    / f"{args.after}.npz")
    retrained = args.after != "sau"

    main_pairs = []
    for slice_name in SLICES:
        for ours in OURS:
            main_pairs += [
                (ours, other, slice_name, after[f"{ours}|{slice_name}"],
                 base[f"{other}|{slice_name}"]) for other in BASELINES]
        main_pairs += [
            (ours, "feed", slice_name, after[f"{ours}|{slice_name}"],
             after[f"feed|{slice_name}"]) for ours in ("gated", "auto")]
    report = {"after": args.after, "main": family(main_pairs)}

    if retrained:
        # Bản huấn luyện lại so với hai bản trọng số cũ (ngoài tiêu chí, mô tả).
        old = np.load(folder / "sau.npz")
        for label, other in (("vs_old_fixed", old), ("vs_old_before", before)):
            report[label] = family([
                (f"{name} mới", f"{name} cũ", s, after[f"{name}|{s}"],
                 other[f"{name}|{s}"]) for s in SLICES for name in OURS])
    else:
        report["m2"] = family([
            (f"{name} sau", f"{name} trước", s, after[f"{name}|{s}"],
             before[f"{name}|{s}"]) for s in SLICES for name in OURS])
        # Kiểm chéo ghi trước: discover không có đầu thời điểm, không được đổi.
        keys = [k for k in before.files if k.startswith("discover")]
        report["discover_unchanged"] = all(
            np.array_equal(before[k], after[k]) for k in keys)

    hybrid_path = folder / "hybrid.npz"
    if hybrid_path.exists():
        hybrid = np.load(hybrid_path)
        full = "tất cả mặt"
        report["hybrid"] = family([
            (full, other, s, hybrid[f"hybrid|{full}|{s}"],
             hybrid[f"hybrid|{other}|{s}"])
            for s in SLICES for other in ("popularity", "CF")])

    # Tiêu chí T1/T3, T2, T6, T7.
    lookup = {(r["a"], r["b"], r["slice"]): r for r in report["main"]}
    verdicts = {}
    for slice_name in ("all", "warm"):
        best = max(BASELINES,
                   key=lambda b: base[f"{b}|{slice_name}"].mean())
        row = lookup[("auto", best, slice_name)]
        margin = 0.03 * row["mean_b"]
        verdicts[f"khong_kem_{slice_name}"] = {
            "best_baseline": best, "upper_baseline_minus_auto": -row["ci_low"],
            "margin": margin, "pass": -row["ci_low"] <= margin}
        for other in ("als", "itemknn"):
            row = lookup[("auto", other, slice_name)]
            verdicts[f"hon_{other}_{slice_name}"] = {
                "pass": row["verdict"] == "hơn"}
    for other in ("popularity", "itemknn"):
        row = lookup[("auto", other, "new_user")]
        verdicts[f"nguoi_moi_vs_{other}"] = {
            "relative": row["relative"],
            "ci_low": row["ci_low"],
            "pass": row["relative"] >= 0.2
            and (other == "popularity" or row["ci_low"] > 0)}
    report["criteria"] = verdicts

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    for name, value in verdicts.items():
        print(name, value)
    if not retrained:
        print("discover không đổi sau M2:", report["discover_unchanged"])
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
