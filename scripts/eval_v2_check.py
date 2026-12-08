"""Chạy phép thử của agent 2 lên top-10 của mô hình mới. Chỉ in và ghi số gộp."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = ["src", "scripts"]
from eval_metrics_suite import Data, recommend_all, per_user, summary, log
from truyen_reco.evaluation.bootstrap import paired_bootstrap

data = Data(Path("data/processed"))
users = sorted(data.slices["all"])
top = pickle.load(open("data/processed_v3/rerank_v2/top10.pkl", "rb"))["all"]
assert len(top) == len(users)
v2 = {u: [data.item_index[m] for m in row] for u, row in zip(users, top)}
blob = pickle.load(open("data/processed/rerank/model.pkl", "rb"))
lists = recommend_all(data, users, blob["sources"], {"rerank": (blob["sources"], blob["ranker"])})
lists = {"ease": lists["ease"], "rerank": lists["rerank"], "v2": v2}

report = {"note": "thăm dò; chỉ tính ở K=10"}
store, rows = {}, {}
for m, chosen in lists.items():
    store[m], extra = per_user(data, chosen, data.slices["all"])
    rows[m] = summary(store[m], extra)
saved = np.load("data/processed_v3/rerank_v2/per_user.npz")["rerank_v2|all"]
assert np.allclose(store["v2"]["ndcg@10"], saved), "thứ tự người không khớp"
keys = ("ndcg@10", "hr@10", "coverage@10", "tail_share@10", "ild@10", "dropped_before@10", "planned_new@10", "hr_read_or_planned@10")
report["all"] = {m: {k: rows[m][k] for k in keys} for m in lists}
for k in keys:
    log(f"{k:22s} " + "  ".join(f"{m}={rows[m][k]:.4f}" for m in lists))

test = pd.read_parquet("data/processed/test.parquet", columns=["user", "media_id", "score", "status"])
group = set(data.variants["cham_tu_70_diem"])
sub = test[test["user"].isin(group)]
variants = {"moi_dap_an": sub, "cham_tu_70": sub[sub["score"] >= 70], "da_doc_xong": sub[sub.status == "COMPLETED"],
            "dang_doc": sub[sub.status == "CURRENT"],
            "bo_dot_nhap_hang_loat": None, "bat_dau_doc_sau_moc": None}
for label, frame in variants.items():
    answers = data.variants[label] if frame is None else data.answers(frame)
    values = {m: per_user(data, l, answers)[0]["ndcg@10"] for m, l in lists.items()}
    out = report[label] = {"n_users": len(answers), **{m: float(v.mean()) for m, v in values.items()}}
    for rival in ("ease", "rerank"):
        got = paired_bootstrap(values["v2"], values[rival])
        out[f"v2_tru_{rival}"] = [got["diff"], got["ci_low"], got["ci_high"]]
    log(f"{label:22s} n={len(answers)} " + "  ".join(f"{m}={out[m]:.4f}" for m in lists)
        + "  v2-ease[%+.4f,%+.4f]" % tuple(out["v2_tru_ease"][1:]) + "  v2-cu[%+.4f,%+.4f]" % tuple(out["v2_tru_rerank"][1:]))
Path("docs/report/ket-qua/anilist_bo_chi_so_v2.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
