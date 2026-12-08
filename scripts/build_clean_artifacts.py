"""Dựng thư mục dữ liệu đã làm sạch cho thí nghiệm và demo (nguồn chỉ đọc).

    python scripts/build_clean_artifacts.py data/processed_v3 data/processed_v3/fix/ani --no-art
    python scripts/build_clean_artifacts.py data/processed_v3/gr data/processed_v3/fix/gr

Ba việc:

1. Độ tin cậy của một dòng học chỉ dùng thông tin có trước mốc chia. Dòng được
   cập nhật sau mốc mang trạng thái, tiến độ và điểm của tương lai nên nhận mức
   trung tính; số chương của mỗi truyện cũng chỉ suy từ các dòng trước mốc.
2. Mặt nét vẽ được chuẩn hoá lại từ 13 thống kê. `--no-art` để trống mặt này:
   trên AniList, bìa chỉ được tải cho truyện phổ biến lúc thu thập, nên việc có
   bìa đã tiết lộ độ phổ biến.
3. Vector ALS lưu kèm được học lại trên độ tin cậy đã làm sạch.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from truyen_reco.data import preprocess
from truyen_reco.evaluation.als_refit import fit_als
from truyen_reco.features.art import FEATURE_NAMES

LINKED = ("test.parquet", "cold_users.parquet", "interactions.parquet",
          "media.parquet", "media_core.parquet", "pace_table.parquet",
          "series_map.parquet")


def clean_confidence(train, history, media, cutoff):
    """history: mọi tương tác, để suy số chương từ các dòng trước mốc."""
    end = int(cutoff.timestamp())
    frontier = preprocess.chapter_frontier(
        history[history["updated_at"] <= end], media)
    known = preprocess.label(train, media=media, frontier=frontier)["confidence"]
    # mức trung tính: "đang đọc" nếu bộ dữ liệu có tiến độ, ngược lại "đã đọc"
    neutral = preprocess.CONFIDENCE[
        "CURRENT" if (train["progress"] > 0).any() else "COMPLETED"]
    late = (train["updated_at"] > end).to_numpy()
    return np.where(late, neutral, known.to_numpy()), float(late.mean())


def art_facet(raw, ids, item_index):
    scaled = StandardScaler().fit_transform(np.nan_to_num(raw))
    scaled /= np.maximum(np.linalg.norm(scaled, axis=1, keepdims=True), 1e-9)
    facet = np.zeros((len(item_index), raw.shape[1]), np.float32)
    for row, media_id in enumerate(ids):
        position = item_index.get(int(media_id))
        if position is not None:
            facet[position] = scaled[row]
    return facet


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--no-art", action="store_true")
    args = parser.parse_args()
    if args.out.resolve() == args.source.resolve():
        raise SystemExit("thư mục ra phải khác nguồn")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in LINKED:
        target = args.out / name
        if (args.source / name).exists() and not target.exists():
            target.symlink_to((args.source / name).resolve())

    index = json.loads((args.source / "index.json").read_text("utf-8"))
    item_index = {int(k): v for k, v in index["item_index"].items()}
    cutoff = pd.Timestamp(index["cutoff"])
    train = pd.read_parquet(args.source / "train.parquet")
    media = pd.read_parquet(args.source / "media_core.parquet")
    history = pd.read_parquet(args.source / "interactions.parquet",
                              columns=["media_id", "progress", "updated_at"])
    train["confidence"], late = clean_confidence(train, history, media, cutoff)
    train.to_parquet(args.out / "train.parquet")

    with np.load(args.source / "facets.npz") as blob:
        arrays = {k: blob[k] for k in blob.files}
    old_names = index.get("art_feature_names") or []
    keep = [old_names.index(n) for n in FEATURE_NAMES]
    if args.no_art:
        arrays["facet_art"] = np.zeros((len(item_index), len(keep)), np.float32)
        arrays["art_raw"] = np.zeros((0, 0))
        arrays["art_ids"] = np.zeros(0)
    else:
        arrays["art_raw"] = arrays["art_raw"][:, keep]
        arrays["facet_art"] = art_facet(arrays["art_raw"], arrays["art_ids"],
                                        item_index)
    users, items, user_index = fit_als(train, item_index)
    if {str(u): i for u, i in user_index.items()} != index["user_index"]:
        raise SystemExit("thứ tự người dùng khác index.json")
    arrays["user_factors"], arrays["item_factors"] = users, items
    np.savez_compressed(args.out / "facets.npz", **arrays)
    index["art_feature_names"] = list(FEATURE_NAMES)
    (args.out / "index.json").write_text(
        json.dumps(index, ensure_ascii=False), encoding="utf-8")
    covered = int((np.abs(arrays["facet_art"]).sum(axis=1) > 0).sum())
    print(f"{args.out}: {len(train):,} dòng học, {late:.1%} cập nhật sau mốc, "
          f"mặt nét vẽ phủ {covered:,} truyện")


if __name__ == "__main__":
    main()
