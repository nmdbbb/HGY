"""Thống kê dữ liệu cho Hình 1.1, 1.2. Chỉ đọc data/processed, chỉ ghi số tổng hợp.

Chạy từ gốc repo:  .venv/bin/python docs/report/latex/figures/thong_ke_ch1.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

train = pd.read_parquet("data/processed/train.parquet", columns=["user", "media_id"])
test = pd.read_parquet("data/processed/test.parquet", columns=["media_id"])
media = pd.read_parquet("data/processed/media_core.parquet", columns=["media_id", "country"])

reads = train.media_id.value_counts().reindex(media.media_id, fill_value=0)
desc = np.sort(reads.values)[::-1]
n, total = len(desc), desc.sum()
cum = desc.cumsum() / total
asc = desc[::-1]
joined = train.merge(media, on="media_id")
new_items = set(test.media_id) - set(train.media_id)

out = {
    "nguon": "data/processed (train, test, media_core); lượt đọc trong train",
    "moc_cat": json.load(open("data/processed/index.json"))["cutoff"],
    "so_truyen": int(n),
    "so_luot_train": int(total),
    "so_nguoi_train": int(train.user.nunique()),
    "ty_trong_luot_cua_top": {str(p): float(cum[int(n * p) - 1]) for p in (0.01, 0.1, 0.2)},
    "gini": float((2 * np.arange(1, n + 1) - n - 1).dot(asc) / (n * total)),
    "trung_vi_luot_moi_truyen": float(np.median(desc)),
    "ty_le_truyen_toi_da_5_luot": float((desc <= 5).mean()),
    "ty_trong_theo_nuoc": {
        "danh_muc": media.country.value_counts(normalize=True).to_dict(),
        "luot_doc": joined.country.value_counts(normalize=True).to_dict(),
    },
    "truyen_khong_co_trong_train": len(new_items),
    "ty_le_luot_test_vao_truyen_moi": float(test.media_id.isin(new_items).mean()),
    "lorenz_top_phan_tram_vs_luot": [
        [round(100 * i / n, 3), round(100 * float(cum[i - 1]), 1)]
        for i in sorted({int(round(x * n)) for x in np.logspace(-4, 0, 30)} - {0})
    ],
}
Path("docs/report/ket-qua/thong_ke_du_lieu.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
)
print(json.dumps({k: v for k, v in out.items() if k != "lorenz_top_phan_tram_vs_luot"}, ensure_ascii=False))
