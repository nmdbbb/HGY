"""Dựng lại riêng mặt `pace` (sửa lỗi L1 và L2) mà KHÔNG chạy lại `train.py`.

    python scripts/rebuild_pace.py --src data/processed --out data/processed_v3

`train.py` sẽ chia lại tập (interactions.parquet đã lớn hơn bản tạo ra
train/test), nên ở đây chỉ thay `facet_pace` trong `facets.npz` và ghi lại
`pace_table.parquet`. Mọi mảng khác và thứ tự truyện giữ nguyên.

Thư mục nguồn chỉ được đọc. Nếu thư mục đích chưa có file nào thì được chép từ
nguồn. Trọng số `two_tower_*.pt` chép sang vẫn học trên `pace` CŨ cho tới khi
huấn luyện lại vào chính thư mục đích.
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from truyen_reco.features.build_features import (
    build_pace,
    dropped_before_cutoff,
)

COLUMNS = ["user", "media_id", "status", "score", "progress", "updated_at"]


def replace_arrays(path, **updates):
    """Ghi lại npz, giữ đủ mọi mảng cũ; chỉ thay những mảng được truyền vào."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as blob:
        arrays = {key: blob[key] for key in blob.files}
    for key, value in updates.items():
        if key not in arrays:
            raise KeyError(f"{path.name} không có mảng {key}")
        if value.shape != arrays[key].shape:
            raise ValueError(f"{key}: cỡ mới {value.shape} khác cỡ cũ "
                             f"{arrays[key].shape}")
        arrays[key] = value.astype(arrays[key].dtype)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def rebuild(src, out):
    src, out = Path(src), Path(out)
    if src.resolve() == out.resolve():
        raise ValueError("--out phải khác --src: không ghi đè dữ liệu gốc")
    out.mkdir(parents=True, exist_ok=True)
    for source in src.iterdir():
        target = out / source.name
        if source.is_file() and not target.exists():
            shutil.copy2(source, target)

    index = json.loads((src / "index.json").read_text(encoding="utf-8"))
    media = pd.read_parquet(src / "media_core.parquet")
    positions = media["media_id"].map(lambda m: index["item_index"][str(m)])
    if not np.array_equal(positions.to_numpy(), np.arange(len(media))):
        raise ValueError("thứ tự media_core.parquet không khớp item_index")

    train = pd.read_parquet(src / "train.parquet", columns=COLUMNS)
    # Chỉ đọc dòng DROPPED: bảng gốc hơn chục triệu dòng
    interactions = pd.read_parquet(src / "interactions.parquet", columns=COLUMNS,
                                   filters=[("status", "==", "DROPPED")])
    dropped = dropped_before_cutoff(interactions, train, media, index["cutoff"])

    vectors, table = build_pace(media, train, dropped=dropped)
    replace_arrays(out / "facets.npz", facet_pace=vectors)
    table.to_parquet(out / "pace_table.parquet", index=False)

    report = {
        "source": src.name,
        "cutoff": index["cutoff"],
        "train_rows": len(train),
        "dropped_rows_added": len(dropped),
        "items": len(media),
        "items_with_drop": int(dropped["media_id"].nunique()),
        "distinct_values": {
            column: int(table[column].nunique())
            for column in ("drop_rate", "mean_drop_position", "log_popularity")
        },
    }
    (out / "rebuild_pace.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="data/processed", type=Path)
    parser.add_argument("--out", default="data/processed_v3", type=Path)
    args = parser.parse_args()
    print(json.dumps(rebuild(args.src, args.out), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
