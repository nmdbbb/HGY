"""Sinh các bảng của Chương Đánh giá từ docs/report/ket-qua/*.json.

    python scripts/make_report_tables.py

Không chép tay con số nào: chạy lại script là bảng cập nhật. Đầu ra ở
docs/report/latex/chapters/gen/.
"""

import json
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1] / "docs" / "report"
OUT = REPORT / "latex" / "chapters" / "gen"
SLICES = ("all", "warm", "sparse_user", "new_user")
HEAD = ("all", "warm", r"sparse\_user", r"new\_user")


def load(name):
    path = REPORT / "ket-qua" / f"{name}.json"
    return json.loads(path.read_text("utf-8")) if path.exists() else None


def num(x, digits=4):
    return f"{x:.{digits}f}".replace(".", "{,}")


def signed(x):
    return ("+" if x >= 0 else "-") + num(abs(x))


def table(name, caption, label, spec, head, rows):
    body = []
    for row in rows:
        body.append(r"    \midrule" if row is None else
                    "    " + " & ".join(row) + r"\\")
    text = "\n".join([
        r"\begin{table}[H]", r"  \centering\small",
        rf"  \caption{{{caption}}}", rf"  \label{{{label}}}",
        rf"  \begin{{tabularx}}{{\textwidth}}{{{spec}}}", r"    \toprule",
        "    " + " & ".join(rf"\textbf{{{h}}}" for h in head) + r"\\",
        r"    \midrule", *body, r"    \bottomrule", r"  \end{tabularx}",
        r"\end{table}", ""])
    (OUT / f"{name}.tex").write_text(text, encoding="utf-8")


def main_table(ds, title):
    nen, sau, ours = (load(f"{ds}_{x}") for x in ("nen", "sau", "rerank"))
    retrain = load(f"{ds}_retrain")
    blocks = []

    def row(label, source):
        return (label, [source[s]["ndcg"] for s in SLICES])

    names = (("popularity", "Phổ biến"), ("trending60", "Đang nổi 60 ngày"),
             ("als", "ALS"), ("itemknn", "Item-KNN"),
             ("sessionknn10", "Session-KNN ($L=10$)"))
    # ALS trong bảng là bản gấp vector người (dùng được cho người mới), đúng bản
    # được so trong bảng khoảng tin cậy; bản trong *_nen.json rơi về phổ biến.
    blocks.append([row("ALS (gấp vector người)", ours["methods"]["als"])
                   if k == "als" else row(label, nen["methods"][k])
                   for k, label in names])
    blocks.append([row("EASE", ours["methods"]["ease"]),
                   row("RP3beta", ours["methods"]["rp3"])])
    two = [row("auto, trọng số cũ", sau["methods"]["auto"])]
    if retrain:
        two.append(row("auto, huấn luyện lại", retrain["methods"]["auto"]))
    blocks.append(two)
    blocks.append([row("Xếp hạng nhiều nguồn", ours["methods"]["rerank"])])

    best = [max(v[i] for block in blocks for _, v in block) for i in range(4)]
    rows = []
    for block in blocks:
        if rows:
            rows.append(None)
        for label, values in block:
            rows.append([label] + [
                rf"\textbf{{{num(v)}}}" if v == best[i] else num(v)
                for i, v in enumerate(values)])
    counts = [nen["methods"]["popularity"][s]["n_users"] for s in SLICES]
    people = ", ".join(f"{n:,}".replace(",", ".") for n in counts)
    table(f"{ds}_chinh",
          f"NDCG@10 trên {title}, giao thức A, chấm toàn bộ người "
          f"({people} người theo thứ tự cột)",
          f"tab:{ds}-main", "Y C{2.1cm} C{2.1cm} C{2.3cm} C{2.1cm}",
          ["Phương pháp", *HEAD], rows)


def comparison_table(ds, title):
    data = load(f"{ds}_rerank")
    labels = {"als": "ALS", "ease": "EASE", "rp3": "RP3beta",
              "itemknn": "Item-KNN", "sessionknn10": "Session-KNN"}
    found = {(r["b"], r["slice"]): r for r in data["comparisons"]}
    rows = []
    for key, label in labels.items():
        cells = [label]
        for s in SLICES:
            r = found[key, s]
            mark = {"hơn": "", "kém": "", "chưa khác biệt": r"$^{\circ}$"}
            cells.append(f"${signed(r['diff'])}${mark[r['verdict']]}")
        rows.append(cells)
    table(f"{ds}_so_sanh",
          f"Hiệu NDCG@10 của hệ xếp hạng nhiều nguồn trừ từng đối thủ, {title}. "
          r"Dấu $^{\circ}$: chưa khác biệt sau hiệu chỉnh Holm; không dấu: "
          "khác biệt có ý nghĩa theo chiều của dấu",
          f"tab:{ds}-ci", "Y C{2.2cm} C{2.2cm} C{2.4cm} C{2.2cm}",
          ["Trừ đi", *HEAD], rows)


def new_item_table(name, file, caption):
    data = load(file)
    compare = {r["b"]: r for r in data["comparisons"]}
    labels = {"mới ra trước": "Mới ra trước",
              "cùng người sáng tác": "Cùng người sáng tác",
              "tag TF-IDF": "Tag TF-IDF",
              "hồi quy nội dung -> ALS": "Hồi quy nội dung sang ALS",
              "học trộn": "Học trộn (đề xuất)",
              "không bìa": "Học trộn, bỏ bìa",
              "bìa ngẫu nhiên": "Học trộn, bìa xáo ngẫu nhiên",
              "không người sáng tác": "Học trộn, bỏ người sáng tác",
              "không tag/chủ đề": "Học trộn, bỏ tag và chủ đề"}
    rows = []
    for key, label in labels.items():
        if key not in data["methods"]:
            continue
        m = data["methods"][key]
        if key == "không bìa" or (key == "không người sáng tác" and
                                  "không bìa" not in data["methods"]):
            rows.append(None)
        r = compare.get(key)
        interval = (f"$[{signed(r['ci_low'])};\\ {signed(r['ci_high'])}]$"
                    if r else "---")
        rows.append([label, num(m["ndcg"]), num(m["hit_rate"]), interval])
    table(name, caption, f"tab:{name}", "Y C{2.2cm} C{2.2cm} C{4.2cm}",
          ["Phương pháp", "NDCG@10", "HR@10", "KTC của (học trộn $-$ dòng)"],
          rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    main_table("anilist", "AniList")
    main_table("goodreads", "Goodreads khớp quy mô")
    comparison_table("anilist", "AniList")
    comparison_table("goodreads", "Goodreads")
    new_item_table("moi_anilist", "anilist_newitem_sach",
                   "Truyện mới trên AniList, bản sạch (không dùng bìa), "
                   "$572$ truyện, $3.331$ người")
    new_item_table("moi_goodreads", "goodreads_newitem_hoc",
                   "Truyện mới trên Goodreads, $2.872$ truyện, $8.791$ người")
    print("đã sinh:", sorted(p.name for p in OUT.glob("*.tex")))


if __name__ == "__main__":
    main()
