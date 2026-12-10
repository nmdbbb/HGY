# Báo cáo tổng kết đợt làm việc đêm 07–08/12/2026

Nhánh `feat/sua-loi-o1-o2-o3`, đã push, chưa gộp vào `main`.

## Kết luận ngắn

Mô hình hai tháp của đồ án thua các phương pháp đơn giản. Thay vào đó là hệ gom bảy nguồn ứng viên rồi học cách xếp hạng: đứng đầu ở người đã có lịch sử trên cả hai bộ dữ liệu, và ở người mới trên AniList. Hệ này đã là mặc định của API và demo. Đây là kết quả **thăm dò**: tập test đã được xem nhiều lần trước đó.

| NDCG@10, mọi người đọc | AniList | Goodreads |
|---|---|---|
| ALS | 0,110 | 0,071 |
| Đối thủ đơn lẻ tốt nhất | 0,137 (EASE) | 0,102 (Session-KNN) |
| **Hệ nhiều nguồn** | **0,150** | **0,137** |

Nói theo người đọc (AniList): tỉ lệ người có ít nhất một gợi ý trúng trong 10 tăng từ 41,9% (ALS) lên 53,7%. Cái giá là độ phủ danh mục giảm từ 18,6% xuống 7,4%; hệ số `discovery` = 0,2 kéo truyện ít người biết từ 12% lên 21% danh sách mà gần như không mất người có gợi ý trúng. Trên Goodreads mức này còn không làm giảm NDCG.

## Phán quyết theo tiêu chí đã chốt

| Tiêu chí | Hai tháp huấn luyện lại | Hệ nhiều nguồn (thăm dò) |
|---|---|---|
| T1, T2 (người có lịch sử, AniList) | đạt, nhưng vẫn thua EASE và RP3beta | đạt |
| T3 (Goodreads) | **không đạt** (0,086 so với Session-KNN 0,102) | đạt |
| T4, T5 (truyện mới, `discover` 3 seed) | **không đạt** | — |
| T6 (người mới, +20% so phổ biến) | không đạt | đạt |
| T7 (người mới, +20% so Item-KNN) | không đạt | **không đạt** (+16,5%) |

## Những điều phải biết trước khi bảo vệ

1. **Rò rỉ qua ảnh bìa (mới phát hiện).** Bìa AniList chỉ được tải cho truyện phổ biến lúc crawl, nên việc *có bìa* đã lộ độ phổ biến sau mốc cắt. Con số truyện mới 0,166 đã bị rút; bản sạch là 0,105. Hai tháp trên truyện cũ vẫn còn đầu vào bìa, chưa tách được phần này.
2. **Nét vẽ bìa chỉ giúp rất ít, và chỉ ở truyện mới**: khoảng 5% ở truyện mới trên Goodreads (so bìa thật với bìa xáo). Với truyện đã có người đọc, bìa thật và bìa xáo cho điểm như nhau.
3. **Test AniList được chấm hai lần cho hệ mới**: lần đầu mô hình dừng sau một cây do lỗi thứ tự mẫu (0,126), sửa rồi chấm lại (0,150). Cả hai tệp được giữ.
4. **Người mới trên Goodreads không thắng** (0,348 so với 0,352).
5. Mọi số là offline, chưa nói được gì về giữ chân hay doanh thu.
6. **Tôi đã ghi vào một thư mục thuộc danh sách chỉ đọc:** tạo mới `data/processed/rerank/` (chứa `model.pkl` và bản gốc `model.pkl.lgbm`) để demo chạy từ đường dẫn mặc định. Không tệp nào có sẵn bị sửa hay xoá. README cũng hướng dẫn huấn luyện vào đúng chỗ đó. Nếu không muốn vậy, chuyển thư mục đi và đặt biến `TRUYEN_RECO_RERANK` trỏ tới tệp mô hình.

## Bổ sung ngày 08/12: đo lại và thử cải tiến

Báo cáo đã đổi bố cục thành 7 chương (Giới thiệu, Dữ liệu, Đề xuất phương pháp, Thiết lập thí nghiệm và độ đo, Kết quả, Hệ thống và sản phẩm, Kết luận). Mục 5.4 (chỉ số bổ sung, đổi định nghĩa đáp án) và 5.5 (trần ứng viên, bộ xếp hạng mở rộng) là phần mới. Điểm yếu mới: khi đáp án chỉ gồm truyện chấm từ 70 điểm, hệ nhiều nguồn (0,093) và bản mở rộng (0,098) đều **thua EASE** (0,111). Bản mở rộng đạt 0,156 (AniList) và 0,144 (Goodreads), chỉ là thử nghiệm: API, demo, slide và số chính vẫn dùng bản cũ.

## Đã làm trong đợt này

| Nhóm | Việc |
|---|---|
| Mô hình | Hệ nhiều nguồn (EASE, RP3beta, LambdaRank), chọn tham số trên validation theo thời gian; bộ xếp truyện mới; sửa tiếp M1; huấn luyện lại `feed`, `gated` trên cả hai bộ (1 seed) và `discover` trên AniList (3 seed) |
| Đánh giá | Chạy cả hai bộ dữ liệu, bootstrap ghép cặp + Holm, 3 seed cho hệ mới, các phép bỏ từng mặt và xáo bìa, đo đánh đổi chính xác – khám phá |
| Sản phẩm | API và demo dùng hệ mới; lý do "nhiều người đọc X cũng đọc bộ này"; làn truyện mới; hệ số khám phá; lọc 18+ và nước |
| Tài liệu | Viết lại Chương 4 và 6, sửa Chương 1, 2, 3, 5, tóm tắt, phụ lục; bảng sinh tự động từ JSON; slide 14 trang; README |

## Việc bạn cần làm (tôi không làm thay được)

1. Điền tên học phần, giảng viên, họ tên, MSSV và cột đánh giá trong `latex/main.tex` và `slides/slides.tex`.
2. Quyết định và gửi thư xin phép AniList (Chương 6 còn `\pending`).
3. Đối chiếu cấu hình tinh chỉnh của bảng chia theo mốc từng người (Phụ lục B còn `\pending`).
4. Đọc lại toàn văn; mở PR vào `main` nếu đồng ý.
5. Chạy thử demo trên máy dùng để thuyết trình (xem lệnh bên dưới).

## Nơi lấy sản phẩm

| Thứ | Đường dẫn |
|---|---|
| Báo cáo PDF (có ảnh demo, chỉ cục bộ) | `data/processed_v3/ban-giao/bao-cao.pdf` |
| Slide PDF (chỉ cục bộ) | `data/processed_v3/ban-giao/slides.pdf` |
| Mã nguồn báo cáo, slide | `docs/report/latex/`, `docs/report/slides/` |
| Báo cáo PDF trong repo (không ảnh demo) | `docs/report/latex/main.pdf` (đã thay bản cũ ngày 07/12) |
| Số liệu gốc | `docs/report/ket-qua/*.json` |
| Câu hỏi phản biện và kịch bản demo | `docs/report/chuan-bi-bao-ve.md` |

Ảnh chụp demo (`docs/report/latex/assets/demo-*.png`) không đưa vào git vì chứa bìa có bản quyền mà repo đang public. Ai clone về sẽ thấy khung trống ở các hình đó.

## Chạy demo

```bash
PYTHONPATH=src .venv/bin/streamlit run frontend/app.py
```

Demo cần `data/processed/rerank/model.pkl` (đã có trên máy này). Dựng lại bằng `scripts/train_rerank.py --out-dir data/processed --work data/processed/rerank`, mất khoảng 10 phút.
