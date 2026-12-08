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


def pct(x, digits=1):
    return f"{100 * x:.{digits}f}".replace(".", "{,}") + r"\%"


def business_table():
    """Cùng kết quả, nói theo người đọc: bao nhiêu người thấy ít nhất một bộ họ
    thật sự đọc trong 10 gợi ý, và danh sách trải trên bao nhiêu danh mục."""
    rows = []
    for ds, title in (("anilist", "AniList"), ("goodreads", "Goodreads")):
        methods = load(f"{ds}_rerank")["methods"]
        if rows:
            rows.append(None)
        for key, label in (("pop", "Phổ biến"), ("als", "ALS"),
                           ("recent", "Láng giềng 10 bộ gần nhất"),
                           ("ease", "EASE"), ("rerank", "Nhiều nguồn")):
            m = methods[key]
            rows.append([title if key == "pop" else "", label,
                         pct(m["all"]["hit_rate"]),
                         pct(m["new_user"]["hit_rate"]),
                         pct(m["all"]["coverage"])])
    table("nghiep_vu", "HR@10 (tỉ lệ người có ít nhất một gợi ý trúng) và độ "
          "phủ danh mục", "tab:business",
          "L{2.2cm} Y C{2.2cm} C{2.2cm} C{2.2cm}",
          ["Dữ liệu", "Phương pháp", "HR@10 all", r"HR@10 new\_user",
           "Độ phủ"], rows)


def seed_table():
    data = load("anilist_rerank_seed")
    rows = [[str(r["seed"]), str(r["trees"]), *[num(r[s]) for s in SLICES]]
            for r in data["rows"]]
    table("seed", "NDCG@10 của hệ nhiều nguồn trên AniList khi đổi hạt giống "
          "lấy mẫu và học bộ xếp hạng", "tab:seeds",
          "C{1.2cm} C{1.6cm} Y Y C{2.4cm} Y", ["Seed", "Số cây", *HEAD], rows)


def discover_table():
    """Tháp discover (trung bình các seed) ở rổ truyện mới, so đối thủ."""
    data = load("anilist_discover")
    compare = {r["b"]: r for r in data["comparisons"]}
    labels = (("ngẫu nhiên", "Ngẫu nhiên"), ("mới ra trước", "Mới ra trước"),
              ("cùng người sáng tác", "Cùng người sáng tác"),
              ("tag TF-IDF", "Tag TF-IDF"),
              ("hồi quy nội dung -> ALS", "Hồi quy nội dung sang ALS"),
              ("discover", "discover, bỏ bìa truyện mới"),
              ("discover, còn bìa", "discover, còn bìa (có rò rỉ)"))
    rows = []
    for key, label in labels:
        if key == "discover":
            rows.append(None)
        m, r = data["methods"][key], compare.get(key)
        interval = (f"$[{signed(r['ci_low'])};\\ {signed(r['ci_high'])}]$"
                    if r else "---")
        rows.append([label, num(m["ndcg"]), num(m["hit_rate"]), interval])
    table("discover", f"Tháp discover ({data['seeds']} seed) trên rổ truyện mới "
          "của AniList, $3.331$ người", "tab:discover",
          "Y C{2.2cm} C{2.2cm} C{4.4cm}",
          ["Phương pháp", "NDCG@10", "HR@10", r"KTC của (discover $-$ dòng)"],
          rows)


def discovery_table():
    rows = []
    for ds, title in (("anilist", "AniList"), ("goodreads", "Goodreads")):
        if rows:
            rows.append(None)
        for index, r in enumerate(load(f"{ds}_kham_pha")["rows"]):
            rows.append([title if not index else "", num(r["lambda"], 1),
                         num(r["ndcg"]), pct(r["hit_rate"]),
                         pct(r["coverage"]), pct(r["tail_share"])])
    table("kham_pha", "Đánh đổi giữa độ chính xác và khám phá khi tăng mức ưu "
          r"tiên truyện ít người đọc $\lambda$ (lát all)", "tab:discovery",
          "L{2.2cm} C{1.1cm} Y Y Y C{2.6cm}",
          ["Dữ liệu", r"$\lambda$", "NDCG@10", "HR@10", "Độ phủ",
           "Tỉ lệ đuôi dài"], rows)


def content_table():
    rows = []
    for ds, title in (("anilist", "AniList"), ("goodreads", "Goodreads")):
        found = {r["slice"]: r for r in load(f"{ds}_rerank")["content"]
                 if r["b"] == "rerank_no_content"}
        cells = [title]
        for s in SLICES:
            r = found[s]
            mark = r"$^{\circ}$" if r["verdict"] == "chưa khác biệt" else ""
            cells.append(f"${signed(r['diff'])}${mark}")
        rows.append(cells)
    table("noi_dung", "Hiệu NDCG@10 giữa bộ xếp hạng có và không có đặc trưng "
          r"nội dung. Dấu $^{\circ}$: chưa khác biệt", "tab:content",
          "Y C{2.2cm} C{2.2cm} C{2.4cm} C{2.2cm}", ["Dữ liệu", *HEAD], rows)


def criteria_table():
    """T1, T2, T3, T6, T7 cho ba hệ. Cùng luật: không kém quá 3% (T1, T3),
    hơn ALS và Item-KNN (T2), +20% ở người mới (T6, T7)."""
    old_a = load("anilist_so_sanh")["criteria"]
    old_g = load("goodreads_so_sanh")["criteria"]
    new = load("anilist_retrain")
    ours_a, ours_g = load("anilist_rerank"), load("goodreads_rerank")

    def word(flag):
        return "đạt" if flag else r"\textbf{không đạt}"

    def ours_row(data, nen):
        found = {(r["b"], r["slice"]): r for r in data["comparisons"]}
        rank = data["methods"]["rerank"]
        best_ok = all(
            found[max(("popularity", "als", "itemknn", "sessionknn10"),
                      key=lambda b: nen[b][s]["ndcg"])
                  .replace("popularity", "pop"), s]["verdict"] == "hơn"
            for s in ("all", "warm"))
        beats = all(found[b, s]["verdict"] == "hơn"
                    for b in ("als", "itemknn") for s in ("all", "warm"))
        gains = []
        for b in ("pop", "itemknn"):
            base = (data["methods"][b]["new_user"]["ndcg"]
                    if b in data["methods"] and "new_user" in data["methods"][b]
                    else nen[b]["new_user"]["ndcg"])
            gains.append(rank["new_user"]["ndcg"] / base - 1 >= 0.2
                         and found[b, "new_user"]["ci_low"] > 0)
        return best_ok, beats, gains[0], gains[1]

    nen_a = load("anilist_nen")["methods"]
    nen_g = load("goodreads_nen")["methods"]
    a, g = ours_row(ours_a, nen_a), ours_row(ours_g, nen_g)
    retrain = new["criteria"]
    t2_new = all(r["verdict"] == "hơn" for r in new["vs_baselines"]
                 if r["a"] == "auto" and r["b"] in ("als", "itemknn")
                 and r["slice"] in ("all", "warm"))
    old1 = old_a["khong_kem_all"]["pass"] and old_a["khong_kem_warm"]["pass"]
    old2 = all(old_a[k]["pass"] for k in old_a if k.startswith("hon_"))
    old3 = old_g["khong_kem_all"]["pass"] and old_g["khong_kem_warm"]["pass"]
    retrain_g = load("goodreads_retrain")
    t3_new = "chưa huấn luyện lại"
    if retrain_g:
        t3_new = word(retrain_g["criteria"]["T1_all"]["pass"]
                      and retrain_g["criteria"]["T1_warm"]["pass"])
    rows = [
        ["T1", word(old1),
         word(retrain["T1_all"]["pass"] and retrain["T1_warm"]["pass"]),
         word(a[0])],
        ["T2", word(old2), word(t2_new), word(a[1])],
        ["T3", word(old3), t3_new, word(g[0])],
        ["T4", "---", word(load("anilist_discover")["criteria"]["T4"]), "---"],
        ["T5", "---", word(load("anilist_discover")["criteria"]["T5"]), "---"],
        ["T6", word(old_a["nguoi_moi_vs_popularity"]["pass"]),
         word(retrain["T6"]["pass"]), word(a[2])],
        ["T7", word(old_a["nguoi_moi_vs_itemknn"]["pass"]),
         word(retrain["T7"]["pass"]), word(a[3])],
    ]
    table("tieu_chi", "Phán quyết theo tiêu chí đã chốt. Cột cuối áp cùng "
          "ngưỡng cho phương pháp đề xuất sau, nên chỉ có giá trị thăm dò",
          "tab:verdicts", "C{1.2cm} Y Y Y",
          ["Mã", "Hai tháp, trọng số cũ", "Hai tháp, huấn luyện lại",
           "Nhiều nguồn"], rows)


def beyond_table():
    data = load("anilist_bo_chi_so")
    if not data:
        return
    got = data["slices"]["all"]
    methods = ("pop", "als", "ease", "rp3", "rerank")
    rows = []
    for label, key, kind, best in (
            ("NDCG@10", "ndcg@10", "num", max), ("HR@10", "hr@10", "pct", max),
            ("Recall@50", "recall@50", "num", max),
            ("Độ phủ danh mục", "coverage@10", "pct", max),
            ("Tỉ lệ đuôi dài", "tail_share@10", "pct", max),
            ("Đa dạng trong danh sách", "ild@10", "num", max),
            ("Gợi ý truyện đã bỏ dở", "dropped_before@10", "pct", min)):
        values = [got[m][key] for m in methods]
        top = best(values)
        cells = [num(v) if kind == "num" else pct(v) for v in values]
        rows.append([label] + [rf"\textbf{{{c}}}" if v == top else c
                               for c, v in zip(cells, values)])
    table("chi_so_bo_sung",
          "Các chỉ số bổ sung trên AniList, lát all (thăm dò)", "tab:beyond",
          "Y C{1.9cm} C{1.7cm} C{1.7cm} C{1.8cm} C{2.1cm}",
          ["Chỉ số", "Phổ biến", "ALS", "EASE", "RP3beta", "Nhiều nguồn"], rows)


def relevance_table():
    data, same = load("anilist_bo_chi_so"), load("anilist_chi_so_diem_cham")
    if not data or not same:
        return

    def row(label, n, ours, rival, low, high):
        return [label, f"{n:,}".replace(",", "."), num(rival), num(ours),
                rf"$[{signed(low)};\ {signed(high)}]$"]

    rows = []
    for label, key in (("Mọi truyện thêm sau mốc", "all"),
                       ("Bỏ các đợt thêm hàng loạt", "bo_dot_nhap_hang_loat"),
                       ("Có ngày bắt đầu đọc sau mốc", "bat_dau_doc_sau_moc"),
                       ("Chấm từ 70 điểm", "cham_tu_70_diem")):
        block = data["slices" if key == "all" else "relevance"][key]
        test = next(t for t in data["tests"][key] if t["a"] == "rerank"
                    and t["b"] == "ease" and t["metric"] == "ndcg@10")
        rows.append(row(label, block["ease"]["n_users"],
                        block["rerank"]["ndcg@10"], block["ease"]["ndcg@10"],
                        test["ci_low"], test["ci_high"]))
    rows.append(None)
    for label, key in (("Nhóm chấm cao: truyện đang đọc", "dang_doc"),
                       ("Nhóm chấm cao: truyện đã đọc xong", "da_doc_xong")):
        got = same[key]
        rows.append(row(label, got["n_users"], got["rerank"], got["ease"],
                        *got["ci"]))
    table("doi_dap_an",
          "NDCG@10 khi đổi định nghĩa đáp án (AniList, thăm dò)",
          "tab:relevance", "Y C{1.4cm} C{1.5cm} C{1.8cm} C{3.6cm}",
          ["Đáp án", "Người", "EASE", "Nhiều nguồn", "KTC 95\\% của hiệu"], rows)


def ceiling_table():
    data = load("anilist_tran_ung_vien")
    if not data:
        return
    rows = [[n, f"{round(v['candidates']):,}".replace(",", "."), pct(v["recall"]),
             pct(v["hit"]), num(v["oracle_ndcg"], 3)]
            for n, v in data["known"].items()]
    table("tran_ung_vien",
          "Trần của tầng lấy ứng viên (AniList, validation, người đã có lịch sử)",
          "tab:ceiling", "Y C{2.8cm} C{2.2cm} C{2.2cm} C{3.0cm}",
          ["Ứng viên mỗi nguồn", "Tổng ứng viên", "Recall", "HR",
           "NDCG@10 tối đa"], rows)


def lever_table():
    data = load("anilist_v2_validation")
    if not data:
        return

    def cell(got):
        if got["diff"] == 0 and got["ci"] == [0, 0]:
            return "---"
        low, high = got["ci"]
        return rf"${signed(got['diff'])}$ $[{signed(low)};\ {signed(high)}]$"

    rows = []
    for label, key in (("Chặn truyện đã bỏ dở", "+drop"),
                       ("Học từ ba mốc thời gian", "+windows"),
                       ("Đặc trưng xu hướng của truyện", "+item"),
                       ("Đặc trưng người đọc so với truyện", "+user"),
                       ("Điểm theo lịch sử gần", "+recent"),
                       ("500 mẫu âm thay vì 200", "+neg500"),
                       ("63 lá thay vì 31 (loại)", "+leaves63")):
        rows.append([label, cell(data[key]["held_known"]),
                     cell(data[key]["held_new"])])
    rows.append(None)
    final = data["combo500"]
    only = data["base"]
    rows.append(["Chỉ lấy trung bình 3 bộ, không đổi gì khác",
                 cell(only["held_known"]["ensemble"]),
                 cell(only["held_new"]["ensemble"])])
    rows.append(["Bản ghép, trung bình 3 bộ xếp hạng",
                 cell(final["held_known"]["ensemble"]),
                 cell(final["held_new"]["ensemble"])])
    table("cai_tien",
          "Thay đổi NDCG@10 của từng cải tiến so với cấu hình hiện tại "
          "(AniList, validation, KTC 95\\%)", "tab:levers",
          "Y C{4.6cm} C{4.6cm}",
          ["Cải tiến", "Người đã có lịch sử", "Người mới"], rows)


def extended_table():
    rows = []
    for name, title in (("anilist", "AniList"), ("goodreads", "Goodreads")):
        data = load(f"{name}_v2")
        if not data:
            return
        if rows:
            rows.append(None)
        for i, (key, head) in enumerate(zip(SLICES, HEAD)):
            got = data["slices"][key]
            low, high = got["vs_cu"]["ci"]
            rows.append([title if i == 0 else "", head, num(got["vs_cu"]["cu"]),
                         num(got["ndcg"]),
                         rf"$[{signed(low)};\ {signed(high)}]$"])
    table("mo_rong",
          "Bộ xếp hạng mở rộng so với bản hiện tại (NDCG@10, thăm dò)",
          "tab:extended", "Y C{2.4cm} C{1.8cm} C{1.8cm} C{3.8cm}",
          ["Bộ", "Lát", "Hiện tại", "Mở rộng", "KTC 95\\% của hiệu"], rows)


def figure():
    """Biểu đồ thanh vẽ bằng \\rule, không cần gói ngoài."""
    lines = [r"\begin{figure}[H]", r"  \centering\small",
             r"  \begin{tabular}{@{}l@{\hspace{6pt}}l@{}}"]
    for ds, title in (("anilist", "AniList"), ("goodreads", "Goodreads")):
        methods = load(f"{ds}_rerank")["methods"]
        two = load(f"{ds}_retrain") or load(f"{ds}_sau")
        values = [(label, methods[key]["all"]["ndcg"], "black!35") for key, label
                  in (("pop", "Phổ biến"), ("als", "ALS"),
                      ("recent", "Láng giềng gần nhất"),
                      ("rp3", "RP3beta"), ("ease", "EASE"))]
        values.insert(1, ("Hai tháp" + ("" if load(f"{ds}_retrain")
                                        else " (trọng số cũ)"),
                          two["methods"]["auto"]["all"]["ndcg"], "black!35"))
        values.sort(key=lambda v: v[1])
        values.append(("Nhiều nguồn", methods["rerank"]["all"]["ndcg"],
                       "blue!70!black"))
        lines.append(rf"    \multicolumn{{2}}{{@{{}}l}}{{\textbf{{{title}}}}}\\")
        for label, value, color in values:
            lines.append(rf"    {label} & \textcolor{{{color}}}{{\rule{{"
                         rf"{value / 0.16 * 8:.2f}cm}}{{7pt}}}}~{num(value, 3)}\\")
        lines.append(r"    \addlinespace")
    lines += [r"  \end{tabular}",
              r"  \caption{NDCG@10 trên lát all của hai bộ dữ liệu}",
              r"  \label{fig:ndcg-all}", r"\end{figure}", ""]
    (OUT / "hinh_ndcg.tex").write_text("\n".join(lines), encoding="utf-8")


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
    business_table()
    discovery_table()
    discover_table()
    seed_table()
    content_table()
    criteria_table()
    figure()
    beyond_table()
    relevance_table()
    ceiling_table()
    lever_table()
    extended_table()
    print("đã sinh:", sorted(p.name for p in OUT.glob("*.tex")))


if __name__ == "__main__":
    main()
