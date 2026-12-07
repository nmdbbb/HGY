"""Baseline cho truyện mới (truyện không có dòng nào trong train).

    python scripts/baseline_new_item.py --out-dir data/processed --out kq.json

Mọi baseline cộng tác bằng 0 trên lát này do cấu trúc, nên "thắng 0" không nói
gì. Ở đây là các đối thủ thật sự xếp được truyện chưa ai đọc, cùng `discover`.

Hai rổ ứng viên, mọi phương pháp dùng chung một rổ trong mỗi lần so:
  new  chỉ truyện không có trong train (rổ chính, theo tiêu chí đánh giá)
  all  toàn danh mục (đúng hành vi sản phẩm)

Không dùng `popularity` lấy lúc crawl: đó là thông tin sau mốc cắt (L2). Vì thế
baseline hồi quy cũng bỏ khối `pace`, khối có chứa cột đó.

Quy ước: điểm bằng nhau thì xếp ngẫu nhiên (cố định theo seed và người), nên
người không khớp người sáng tác/tag nào vẫn được chấm. Người không có lịch sử
thì rơi về phổ biến trong train; ở rổ `new` phổ biến đều bằng 0 nên thực chất
là ngẫu nhiên.

Dùng lại từ chỗ khác:
    data = load_data("data/processed")
    for name, recommend in build_recommenders(data, basket="new").items():
        recommend(user, history)   # -> list media_id
"""

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import TfidfTransformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_embedding import (
    build_histories,
    content_matrix,
    load_state,
    preprocess_slices,
)

from truyen_reco.evaluation import metrics
from truyen_reco.models.two_tower import ServedTwoTower, unit

BASKETS = ("new", "all")
RANDOM = "ngẫu nhiên"


def load_data(out_dir):
    """Dữ liệu dùng chung cho mọi phương pháp, cùng cách dựng với eval_saved."""
    state = load_state(out_dir)
    item_index = state["item_index"]
    train, test = state["train"], state["test"]
    history, seed_history, _ = build_histories(train, state["cold_users"],
                                               item_index)
    history.update(seed_history)

    positions = train["media_id"].map(item_index).dropna().astype(int)
    counts = np.bincount(positions, minlength=len(item_index))

    # Xếp metadata theo đúng thứ tự vị trí truyện
    order = sorted(item_index, key=item_index.get)
    media = state["media"].set_index("media_id").loc[order].reset_index()

    return {
        "out_dir": Path(out_dir),
        "item_index": item_index,
        "reverse": {v: k for k, v in item_index.items()},
        "media": media,
        "counts": counts,
        "history": history,
        "new_item": dict(preprocess_slices(train, test))["new_item"],
        "facets": state["facets"],
        "als_user": state["als_user"],
        "als_item": state["als_item"],
        "als_user_index": state["als_user_index"],
    }


# ------------------------------------------------------------- đặc trưng
def creator_matrix(media):
    """Truyện × người sáng tác (gộp người viết và người vẽ), nhị phân."""
    vocab, rows, cols = {}, [], []
    for row, (story, art) in enumerate(
            zip(media["staff_story_ids"], media["staff_art_ids"])):
        for staff in set(story) | set(art):
            rows.append(row)
            cols.append(vocab.setdefault(staff, len(vocab)))
    return sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                         shape=(len(media), max(len(vocab), 1)))


def tag_matrix(media):
    """TF-IDF của tag (trọng số = rank) và thể loại, mỗi hàng chuẩn L2.

    Cùng cách đếm với `features.build_theme` nhưng không nén SVD.
    """
    vocab, rows, cols, values = {}, [], [], []
    for row, record in enumerate(media.itertuples(index=False)):
        for name, rank in zip(record.tag_names, record.tag_ranks):
            rows.append(row)
            cols.append(vocab.setdefault(f"tag:{name}", len(vocab)))
            values.append(max(float(rank), 1.0) / 100.0)
        for genre in record.genres:
            rows.append(row)
            cols.append(vocab.setdefault(f"genre:{genre}", len(vocab)))
            values.append(1.0)
    matrix = sp.csr_matrix((values, (rows, cols)),
                           shape=(len(media), max(len(vocab), 1)))
    return TfidfTransformer().fit_transform(matrix).tocsr()


def ridge_content_to_als(content, als_item, counts, seed=0,
                         lambdas=(0.1, 1.0, 10.0, 100.0)):
    """Hồi quy ridge: nội dung -> vector ALS, học trên truyện có trong train.

    Chọn λ bằng sai số bình phương trên 20% TRUYỆN train giữ lại, không nhìn
    test. Trả về (vector dự đoán cho mọi truyện, λ đã chọn).
    """
    known = np.flatnonzero(counts > 0)
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(known)
    n_held = max(1, len(known) // 5)
    held, fit = shuffled[:n_held], shuffled[n_held:]
    design = np.hstack([content, np.ones((len(content), 1), np.float32)])

    def solve(rows, lam):
        x, y = design[rows], als_item[rows]
        gram = x.T @ x + lam * np.eye(x.shape[1], dtype=np.float32)
        return np.linalg.solve(gram, x.T @ y)

    errors = {lam: float(((design[held] @ solve(fit, lam) - als_item[held]) ** 2)
                         .mean()) for lam in lambdas}
    best = min(errors, key=errors.get)
    return design @ solve(known, best), best


# --------------------------------------------------------------- xếp hạng
def user_rng(seed, user):
    return np.random.default_rng([seed, zlib.crc32(str(user).encode())])


def top_items(scores, candidates, history, k, rng):
    """Top-k vị trí trong `candidates`, bỏ mục đã đọc, hoà thì xếp ngẫu nhiên."""
    if len(history):
        candidates = np.setdiff1d(candidates, np.asarray(history, dtype=int))
    values = np.asarray(scores, dtype=np.float64)[candidates]
    order = np.lexsort((rng.random(len(candidates)), -values))
    return candidates[order[:k]]


def make_scorers(data, blob="two_tower_discover.pt"):
    """name -> hàm (user, history) -> điểm toàn danh mục, hoặc None."""
    media, counts = data["media"], data["counts"]
    n_items = len(media)
    creators = creator_matrix(media)
    tags = tag_matrix(media)
    years = media["start_year"].astype(float).fillna(-np.inf).to_numpy()

    content = content_matrix(data["facets"], names=("theme", "creator", "art"))
    predicted, lam = ridge_content_to_als(content, data["als_item"], counts)
    print(f"hồi quy nội dung -> ALS: {content.shape[1]} chiều, λ = {lam}")

    zeros = np.zeros(n_items)

    def by_creator(_user, history):
        if not len(history):
            return None
        read = np.asarray(creators[history].sum(axis=0)).ravel()
        return creators @ read

    def by_tag(_user, history):
        if not len(history):
            return None
        profile = np.asarray(tags[history].mean(axis=0)).ravel()
        return tags @ (profile / max(np.linalg.norm(profile), 1e-9))

    def by_als(user, history):
        position = data["als_user_index"].get(user)
        if position is not None:
            vector = data["als_user"][position]
        elif len(history):
            vector = predicted[history].mean(axis=0)
        else:
            return None
        return predicted @ vector

    scorers = {
        RANDOM: lambda _user, _history: zeros,
        "mới ra trước": lambda _user, _history: years,
        "cùng người sáng tác": by_creator,
        "tag TF-IDF": by_tag,
        "hồi quy nội dung -> ALS": by_als,
    }
    if blob:
        served = ServedTwoTower.load(data["out_dir"] / blob)
        scorers[Path(blob).stem.removeprefix("two_tower_")] = (
            lambda user, history: served.scores(user, history))
    return scorers


def make_recommender(scorer, data, basket="new", k=10, seed=0):
    if basket not in BASKETS:
        raise ValueError(f"rổ phải là một trong {BASKETS}, nhận {basket!r}")
    counts, reverse = data["counts"], data["reverse"]
    candidates = (np.flatnonzero(counts == 0) if basket == "new"
                  else np.arange(len(counts)))
    popular = np.log1p(counts)

    def recommend(user, history):
        scores = scorer(user, list(history))
        if scores is None:
            scores = popular
        top = top_items(scores, candidates, history, k, user_rng(seed, user))
        return [reverse[int(i)] for i in top]

    return recommend


def build_recommenders(data, basket="new", k=10, seed=0,
                       blob="two_tower_discover.pt", scorers=None):
    scorers = scorers or make_scorers(data, blob)
    return {name: make_recommender(scorer, data, basket, k, seed)
            for name, scorer in scorers.items()}


# ------------------------------------------------- chẩn đoán khối pace
@torch.no_grad()
def pace_diagnostic(data, blob, clean_facets, k=10, max_users=1_000_000):
    """THĂM DÒ: mô hình đã lưu dựa bao nhiêu vào khối `pace` của truyện mới.

    Khối đó chứa độ phổ biến lúc crawl (L2). Giữ nguyên trọng số, chỉ thay khối
    `pace` của truyện mới ở phía ứng viên rồi chấm lại rổ `new`. Đây KHÔNG phải
    mô hình huấn luyện trên đặc trưng sạch và không thuộc họ phép so đã chốt.
    """
    served = ServedTwoTower.load(data["out_dir"] / blob)
    facets, counts = data["facets"], data["counts"]
    names = [n for n in ("theme", "creator", "pace", "art") if n in facets]
    start = sum(facets[n].shape[1] for n in names[:names.index("pace")])
    block = slice(start, start + facets["pace"].shape[1])
    ids = torch.arange(len(counts))
    new = counts == 0
    cold = torch.from_numpy(new.astype(np.float32)).unsqueeze(1)

    def vectors(content):
        raw = served.model.item_vectors(torch.from_numpy(content), ids)
        return raw - cold * served.model.item_id(ids)

    base = content_matrix(facets)
    # Phải dựng lại đúng bảng đã lưu, nếu không thì dữ liệu và trọng số lệch nhau
    error = float((vectors(base) - served.item_raw).abs().max())
    clean = content_matrix({"pace": np.load(clean_facets)["facet_pace"]},
                           names=("pace",))
    report = {"rebuild_max_abs_error": error}
    for label, values in (("pace như đã lưu", base[:, block]),
                          ("pace truyện mới = 0", np.zeros_like(base[:, block])),
                          ("pace truyện mới = bản sạch", clean)):
        content = base.copy()
        content[new, block] = values[new]
        served.item_unit = unit(vectors(content))
        scored = metrics.evaluate(
            make_recommender(served.scores, data, "new", k), data["new_item"],
            data["history"], k=k, max_users=max_users,
            catalog_size=len(counts))
        report[label] = {key: scored[key]
                         for key in ("ndcg", "recall", "users_evaluated")}
        print(f"{label:<30} NDCG {scored['ndcg']:.4f}  Recall "
              f"{scored['recall']:.4f}  người {scored['users_evaluated']:,}",
              flush=True)
    return report


# ------------------------------------------------------------------ chạy
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data/processed", type=Path,
                        help="thư mục dữ liệu, chỉ đọc")
    parser.add_argument("--out", required=True, type=Path,
                        help="tệp JSON kết quả (chỉ số tổng hợp)")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--max-users", type=int, default=1_000_000,
                        help="mặc định chấm toàn bộ người")
    parser.add_argument("--random-seeds", type=int, default=5,
                        help="số seed lấy trung bình cho dòng ngẫu nhiên")
    parser.add_argument("--blob", default="two_tower_discover.pt")
    parser.add_argument("--pace-diag", type=Path, metavar="FACETS_NPZ",
                        help="chỉ chạy chẩn đoán khối pace, với facets.npz đã "
                             "dựng pace sạch (data/processed_v3/facets.npz)")
    args = parser.parse_args()

    started = time.monotonic()
    data = load_data(args.out_dir)
    frame = data["new_item"]
    n_new = int((data["counts"] == 0).sum())
    print(f"lát new_item: {frame['user'].nunique():,} người, {len(frame):,} "
          f"tương tác | truyện ngoài train: {n_new:,} / {len(data['counts']):,}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.pace_diag:
        report = pace_diagnostic(data, args.blob, args.pace_diag, args.k,
                                 args.max_users)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                            encoding="utf-8")
        print(f"-> {args.out}")
        return
    scorers = make_scorers(data, args.blob)

    report = {"_meta": {
        "data_dir": args.out_dir.name, "blob": args.blob, "k": args.k,
        "users_in_slice": int(frame["user"].nunique()),
        "rows_in_slice": len(frame), "new_items": n_new,
        "catalog": len(data["counts"]), "random_seeds": args.random_seeds,
    }}
    for basket in BASKETS:
        report[basket] = {}
        print(f"\nrổ '{basket}'\n{'phương pháp':<28}{'NDCG':>9}{'Recall':>9}"
              f"{'HR':>9}{'phủ':>9}{'người':>8}")
        for name, scorer in scorers.items():
            seeds = range(args.random_seeds) if name == RANDOM else (0,)
            runs = [metrics.evaluate(
                make_recommender(scorer, data, basket, args.k, seed), frame,
                data["history"], k=args.k, max_users=args.max_users,
                catalog_size=len(data["counts"])) for seed in seeds]
            row = {key: float(np.mean([r[key] for r in runs]))
                   for key in ("ndcg", "recall", "hit_rate", "coverage")}
            row["users_evaluated"] = runs[0]["users_evaluated"]
            report[basket][name] = row
            print(f"{name:<28}{row['ndcg']:>9.4f}{row['recall']:>9.4f}"
                  f"{row['hit_rate']:>9.4f}{row['coverage']:>9.4f}"
                  f"{row['users_evaluated']:>8,}", flush=True)
            args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                encoding="utf-8")
    print(f"\n-> {args.out}   ({(time.monotonic() - started) / 60:.1f} phút)")


if __name__ == "__main__":
    main()
