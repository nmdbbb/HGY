"""Trần của tầng lấy ứng viên trên validation (chỉ ghi số gộp).

    python scripts/diag_ceiling.py data/processed
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ["src", "scripts"]
from train_rerank import MultiSource, item_content, load_state, log, validation_split

report = {}

out = sys.argv[1]
state = load_state(Path(out))
ix = state["item_index"]
content = item_content(state["facets"], state["media"], ix, state["cutoff"].year)
fit, cut, cases, fresh = validation_split(state["train"], ix)
m = MultiSource().fit(fit, ix, cut, content, log=log)
rng = np.random.default_rng(1)
for label, group in (("known", cases), ("new", fresh)):
    pick = [group[i] for i in rng.choice(len(group), min(1500, len(group)), replace=False)]
    pick = [(h, t - set(h.positions.tolist())) for h, t in pick]
    pick = [(h, t) for h, t in pick if t]
    for n in (50, 150, 500, 1000):
        m.per_source = n
        rec, orc, hit, size = [], [], [], []
        for h, t in pick:
            ids, _, raw = m.candidates(h)
            found = t & set(ids.tolist())
            k = min(len(found), 10)
            ideal = sum(1 / np.log2(i + 2) for i in range(min(len(t), 10)))
            orc.append(sum(1 / np.log2(i + 2) for i in range(k)) / ideal)
            rec.append(len(found) / len(t))
            hit.append(bool(found))
            size.append(len(ids))
        report.setdefault(label, {})[n] = {
            "candidates": float(np.mean(size)), "recall": float(np.mean(rec)),
            "hit": float(np.mean(hit)), "oracle_ndcg": float(np.mean(orc)),
            "n_users": len(pick)}
        log(f"{label} per_source={n}: cand={np.mean(size):.0f} recall={np.mean(rec):.3f} "
            f"hit={np.mean(hit):.3f} oracle_ndcg10={np.mean(orc):.3f} n={len(pick)}")
    log(f"{label} so dich trung vi={np.median([len(t) for _, t in pick]):.0f} "
        f"lich su trung vi={np.median([len(h.positions) for h, _ in pick]):.0f}")
Path("docs/report/ket-qua/anilist_tran_ung_vien.json").write_text(
    json.dumps(report, indent=1) + "\n", encoding="utf-8")
