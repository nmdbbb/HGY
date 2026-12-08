"""Ghép kết quả: phương pháp đơn lẻ (train_rerank) + bộ xếp hạng cuối (v2).

    python scripts/merge_final.py --base <thư mục train_rerank> \
        --final <thư mục train_rerank_v2> --out <thư mục ghép>

Đầu ra có cùng dạng với train_rerank nên bootstrap_rerank.py đọc được.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--final", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    report = json.loads((args.base / "rerank.json").read_text("utf-8"))
    final = json.loads((args.final / "rerank_v2.json").read_text("utf-8"))
    report["methods"].pop("rerank_no_content", None)
    report["methods"].update(final["methods"])
    report["rankers"] = final["rankers"]
    report.pop("feature_gain", None)

    with np.load(args.base / "per_user.npz") as old:
        per_user = {k: old[k] for k in old.files
                    if not k.startswith("rerank")}
    with np.load(args.final / "per_user.npz") as new:
        for key in new.files:
            name = key.split("|")[1]
            if len(new[key]) != len(per_user[f"pop|{name}"]):
                raise SystemExit(f"{key}: khác số người với bản gốc")
            per_user[key] = new[key]
    np.savez_compressed(args.out / "per_user.npz", **per_user)
    (args.out / "rerank.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
