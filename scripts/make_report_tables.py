"""Sinh các bảng của Chương Kết quả từ docs/report/ket-qua/*.json.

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
    nen, ours, tower = (load(f"{ds}_{x}") for x in ("nen", "rerank", "retrain"))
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
    blocks.append([row("Hai tháp", tower["methods"]["auto"])])
    blocks.append([row("Xếp hạng nhiều nguồn (đề xuất)", ours["methods"]["rerank"])])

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
          f"NDCG@10 trên {title}, chấm toàn bộ người "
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
                           ("ease", "EASE"), ("rerank", "Đề xuất")):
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
          r"tiên truyện ít người đọc $\lambda$ (nhóm all)", "tab:discovery",
          "L{2.2cm} C{1.1cm} Y Y Y C{2.6cm}",
          ["Dữ liệu", r"$\lambda$", "NDCG@10", "HR@10", "Độ phủ",
           "Tỉ lệ đuôi dài"], rows)


def content_table():
    rows = []
    for ds, title, key, other, label in (
            ("anilist", "AniList", "content", "rerank_no_content", "Cả bốn đặc trưng"),
            ("goodreads", "Goodreads", "content", "rerank_no_content", "Cả bốn đặc trưng"),
            ("goodreads", "Goodreads", "art", "rerank_no_art", "Riêng nét vẽ")):
        found = {r["slice"]: r for r in load(f"{ds}_rerank")[key] if r["b"] == other}
        cells = [title, label]
        for s in SLICES:
            r = found[s]
            mark = r"$^{\circ}$" if r["verdict"] == "chưa khác biệt" else ""
            cells.append(f"${signed(r['diff'])}${mark}")
        rows.append(cells)
    table("noi_dung", "NDCG@10 của phương pháp đề xuất trừ đi bản học không có "
          r"đặc trưng nội dung. Dấu $^{\circ}$: chưa khác biệt sau hiệu chỉnh Holm",
          "tab:content", "L{1.9cm} Y C{1.9cm} C{1.9cm} C{2.3cm} C{1.9cm}",
          ["Dữ liệu", "Phần bị bỏ", *HEAD], rows)


GROUPS = (
    ("Điểm của bảy nguồn", lambda n: n.endswith("_score")),
    ("Thứ hạng ở bảy nguồn", lambda n: n.endswith("_rank")),
    ("So nội dung", lambda n: n in ("theme_sim", "creator_sim", "art_sim",
                                    "country_share")),
    ("Bối cảnh", lambda n: n in ("age", "log_count", "trend_ratio",
                                 "history_len")),
    ("Xu hướng của truyện", lambda n: n in (
        "trend7", "trend30", "trend180", "ratio30", "growth", "first_seen",
        "median_lag")),
    ("Người đọc so với truyện", lambda n: n in (
        "u_idle", "u_recent_n", "u_pop", "pop_gap", "u_item_age", "age_gap")),
    ("Lịch sử gần", lambda n: n in (
        "knn_last1", "knn_last3", "ease_decay", "rp3_decay", "session",
        "ease_recent")),
)


def gain_table():
    gains = [load(f"{ds}_rerank")["rankers"]["rerank"]["gain"]
             for ds in ("anilist", "goodreads")]
    for gain in gains:
        for name in gain:
            if sum(test(name) for _, test in GROUPS) != 1:
                raise SystemExit(f"đặc trưng {name} không thuộc đúng một nhóm")
    rows = []
    for label, test in GROUPS:
        cells = [label]
        for gain in gains:
            names = [n for n in gain if test(n)]
            cells.append(pct(sum(gain[n] for n in names)))
        rows.append(cells)
    table("dong_gop",
          "Tỉ phần độ lợi (gain) của từng nhóm đặc trưng trong mô hình cây",
          "tab:gain", "Y C{2.8cm} C{2.8cm}",
          ["Nhóm đặc trưng", "AniList", "Goodreads"], rows)


def fusion_table():
    slices = ("all", "warm", "sparse_user", "new_user")
    rows = []
    for ds, title in (("anilist", "AniList"), ("goodreads", "Goodreads")):
        fused = load(f"{ds}_gop_nguon")
        methods = load(f"{ds}_rerank")["methods"]
        best = [max(m[s]["ndcg"] for name, m in methods.items()
                    if not name.startswith("rerank") and s in m) for s in slices]
        if rows:
            rows.append(None)
        rows.append([title, "Phương pháp đơn tốt nhất của nhóm"]
                    + [num(v) for v in best])
        rows.append(["", "Gộp RRF, không học"]
                    + [num(fused[s]["rrf"]) for s in slices])
        rows.append(["", "Tầng xếp hạng đề xuất"]
                    + [num(fused[s]["rerank"]) for s in slices])
    table("gop_nguon",
          "NDCG@10 khi gộp bảy nguồn không học và khi dùng tầng xếp hạng, "
          "trên cùng bảy nguồn ứng viên",
          "tab:fusion", "L{1.9cm} Y C{1.5cm} C{1.5cm} C{2.3cm} C{1.8cm}",
          ["Dữ liệu", "Cách xếp", "all", "warm", r"sparse\_user", r"new\_user"],
          rows)


def series_table():
    data = load("goodreads_cung_bo")["slices"]
    rows = []
    for key, label in (("all", "all"), ("warm", "warm"),
                       ("sparse_user", r"sparse\_user"),
                       ("new_user", r"new\_user")):
        got = data[key]
        rows.append([label, pct(got["answer_share"]),
                     pct(got["rerank"]["hit_share"]),
                     num(got["rerank"]["ndcg"]),
                     num(got["rerank"]["ndcg_without"]),
                     num(got["recent"]["ndcg_without"])])
    table("cung_bo",
          "Ảnh hưởng của truyện cùng bộ trên Goodreads. Hai cột cuối bỏ truyện "
          "cùng bộ khỏi cả danh sách và truyện đích, chỉ tính người còn truyện đích",
          "tab:series", "L{2.3cm} Y Y C{1.8cm} C{2.1cm} C{2.1cm}",
          ["Nhóm", "Truyện đích cùng bộ", "Lượt trúng cùng bộ", "Đề xuất",
           "Đề xuất, bỏ cùng bộ", "Session-KNN, bỏ cùng bộ"], rows)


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
          "Các chỉ số bổ sung trên AniList, nhóm all", "tab:beyond",
          "Y C{1.9cm} C{1.7cm} C{1.7cm} C{1.8cm} C{2.1cm}",
          ["Chỉ số", "Phổ biến", "ALS", "EASE", "RP3beta", "Đề xuất"], rows)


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
    for label, key in (("Nhóm chấm cao: mọi truyện", "moi_dap_an"),
                       ("Nhóm chấm cao: truyện đang đọc", "dang_doc"),
                       ("Nhóm chấm cao: truyện đã đọc xong", "da_doc_xong")):
        got = same[key]
        rows.append(row(label, got["n_users"], got["rerank"], got["ease"],
                        *got["ci"]))
    table("doi_dap_an",
          "NDCG@10 khi đổi định nghĩa truyện đích (AniList)",
          "tab:relevance", "Y C{1.4cm} C{1.5cm} C{1.8cm} C{3.6cm}",
          ["Truyện đích", "Người", "EASE", "Đề xuất", "KTC 95\\% của hiệu"], rows)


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

    def cell(got):
        low, high = got["ci"]
        return rf"${signed(got['diff'])}$ $[{signed(low)};\ {signed(high)}]$"

    base = data["base"]
    rows = [["Cấu hình cơ sở (NDCG@10)", num(base["held_known"]["ndcg"]),
             num(base["held_new"]["ndcg"])], None]
    for label, key in (("Chặn truyện đã bỏ dở", "+drop"),
                       ("Học từ ba mốc thời gian", "+windows"),
                       ("Đặc trưng xu hướng của truyện", "+item"),
                       ("Đặc trưng người đọc so với truyện", "+user"),
                       ("Đặc trưng lịch sử gần", "+recent"),
                       ("500 mẫu âm thay vì 200", "+neg500")):
        rows.append([label, cell(data[key]["held_known"]),
                     cell(data[key]["held_new"])])
    rows.append(None)
    for label, key in (("Tổng ba mô hình, không đổi gì khác", "base"),
                       ("Đủ mọi thành phần (đề xuất)", "combo500")):
        rows.append([label, cell(data[key]["held_known"]["ensemble"]),
                     cell(data[key]["held_new"]["ensemble"])])
    table("cai_tien",
          "Thay đổi NDCG@10 khi thêm từng thành phần vào cấu hình cơ sở "
          "($22$ đặc trưng, một mốc, một mô hình), kèm KTC 95\\% "
          "(AniList, tập validation)", "tab:levers",
          "Y C{4.6cm} C{4.6cm}",
          ["Thành phần", "Người đã có lịch sử", "Người mới"], rows)


def figure():
    """Biểu đồ thanh vẽ bằng \\rule, không cần gói ngoài."""
    lines = [r"\begin{figure}[H]", r"  \centering\small",
             r"  \begin{tabular}{@{}l@{\hspace{6pt}}l@{}}"]
    for ds, title in (("anilist", "AniList"), ("goodreads", "Goodreads")):
        methods = load(f"{ds}_rerank")["methods"]
        two = load(f"{ds}_retrain")
        values = [(label, methods[key]["all"]["ndcg"], "black!35") for key, label
                  in (("pop", "Phổ biến"), ("als", "ALS"),
                      ("recent", "Láng giềng gần nhất"),
                      ("rp3", "RP3beta"), ("ease", "EASE"))]
        values.insert(1, ("Hai tháp", two["methods"]["auto"]["all"]["ndcg"],
                          "black!35"))
        values.sort(key=lambda v: v[1])
        values.append(("Đề xuất", methods["rerank"]["all"]["ndcg"],
                       "blue!70!black"))
        lines.append(rf"    \multicolumn{{2}}{{@{{}}l}}{{\textbf{{{title}}}}}\\")
        for label, value, color in values:
            lines.append(rf"    {label} & \textcolor{{{color}}}{{\rule{{"
                         rf"{value / 0.16 * 8:.2f}cm}}{{7pt}}}}~{num(value, 3)}\\")
        lines.append(r"    \addlinespace")
    lines += [r"  \end{tabular}",
              r"  \caption{NDCG@10 trên nhóm all của hai bộ dữ liệu}",
              r"  \label{fig:ndcg-all}", r"\end{figure}", ""]
    (OUT / "hinh_ndcg.tex").write_text("\n".join(lines), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    main_table("anilist", "AniList")
    main_table("goodreads", "Goodreads khớp quy mô")
    comparison_table("anilist", "AniList")
    comparison_table("goodreads", "Goodreads")
    new_item_table("moi_anilist", "anilist_newitem_sach",
                   "Truyện mới trên AniList (không dùng bìa), $572$ truyện, "
                   "$3.331$ người")
    new_item_table("moi_goodreads", "goodreads_newitem_hoc",
                   "Truyện mới trên Goodreads, $2.872$ truyện, $8.791$ người")
    business_table()
    discovery_table()
    content_table()
    gain_table()
    fusion_table()
    series_table()
    figure()
    beyond_table()
    relevance_table()
    ceiling_table()
    lever_table()
    print("đã sinh:", sorted(p.name for p in OUT.glob("*.tex")))


if __name__ == "__main__":
    main()
