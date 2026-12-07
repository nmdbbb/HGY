# Tiêu chí và giao thức đánh giá (đóng băng 07/12/2026)

Văn bản này được commit **trước** khi chấm bất kỳ số mới nào sau đợt phản biện. Sau khi commit, không đổi ngưỡng, tập người, danh sách phép so hay luật đọc kết quả. Nếu buộc phải đổi thì thêm mục "Sửa đổi" ở cuối, ghi lý do và lúc sửa so với lúc đã xem số.

## 0. Điều phải nói trước

- **Test đã bị xem nhiều lần (M6).** Biến thể, cổng và luật định tuyến `auto` được chọn sau khi xem điểm test. Chưa có tập validation theo thời gian cho giao thức A. Vì vậy không được gọi là "test đọc một lần"; mọi số ở giao thức A là số **thăm dò**, có thể lạc quan.
- Phương án đã chốt: lùi 2 (không làm FacetRec). Các dòng tiêu chí cần FacetRec bị bỏ.
- Bootstrap theo người dùng chỉ đo nhiễu do chọn người; trọng số đã lưu là **một lượt huấn luyện**, nên không đo nhiễu seed. Nếu có huấn luyện lại nhiều seed thì lấy trung bình NDCG theo người qua các seed rồi mới bootstrap, và báo thêm độ lệch giữa seed.
- 9,7% dòng train AniList mang ngày 1970 (thiếu mốc thời gian), luôn rơi vào train.
- Chỉ đánh giá offline.

## 1. Dữ liệu, lát và số người

Giao thức A (cắt theo mốc thời gian toàn cục, loại mục đã đọc, chấm toàn danh mục). **Mọi mô hình chấm trên toàn bộ người của mỗi lát** (`--max-users 100000`, không lấy mẫu).

| Lát | AniList (`processed`) | Goodreads khớp quy mô (`processed_gr`) |
|---|---|---|
| all | 7.510 | 22.892 |
| warm | 5.518 | 11.492 |
| sparse_user | 398 | 7.471 |
| new_user (3 mục mồi) | 893 | 4.441 |
| new_item | 3.331 | 8.791 |

- Chỉ số chính: **NDCG@10**. Phụ: Recall@10, HR@10, độ phủ danh mục. Độ phủ luôn ghi kèm số người (độ phủ đổi theo cỡ mẫu).
- Người mà một phương pháp không chấm được (không có lịch sử, không có láng giềng) **không bị bỏ**: phương pháp đó rơi về phổ biến trong train; nếu vẫn rỗng thì tính 0. Mọi phương pháp phải có cùng số người được chấm.

## 2. Phương pháp so

| Nhóm | Phương pháp |
|---|---|
| Của dự án | `feed`, `gated`, `auto` (feed cho người chưa có lịch sử, gated cho người đã có), `discover` (trọng số đã lưu) |
| Baseline người dùng | phổ biến (đếm trong train), đang nổi 60 ngày trước mốc cắt, ALS (trọng số đã lưu), Item-KNN (k=500), Session-KNN L=2, 5, 10 (giảm 0,7) |
| Baseline truyện mới (O1 viết) | ngẫu nhiên, mới ra trước, theo người sáng tác, theo tag TF-IDF, hồi quy nội dung → ALS (nếu kịp) |

- `feed`, `gated`, `auto` báo **cả hai bản**: trước và sau khi sửa M2. Không chọn bản nào đẹp hơn: bản sau sửa là số chính vì đúng công thức huấn luyện, bản trước ghi để đối chiếu.
- Kiểm chéo ghi trước: `discover` không có đầu thời điểm, nên sửa M2 **không được** làm đổi bất kỳ số nào của nó.
- **Lát new_item, rổ ứng viên.** Rổ chính để so: **chỉ truyện không có trong train**, mọi phương pháp cùng rổ. Rổ phụ: toàn danh mục (hành vi sản phẩm). Câu "hơn baseline" chỉ được viết dựa trên rổ chính.

## 3. Thế nào là "hơn"

- Bootstrap **ghép cặp theo người dùng**: 10.000 lần, seed 0, KTC 95% phân vị cho hiệu trung bình NDCG@10; p hai phía từ phân phối bootstrap.
- Hiệu chỉnh **Holm** trong từng họ phép so (α = 0,05). "A hơn B" chỉ được viết khi hiệu dương **và** qua Holm. Không qua thì viết "chưa khác biệt". Phần trăm tương đối luôn kèm KTC của hiệu tuyệt đối.
- "Hơn Session-KNN" nghĩa là hơn cả ba biến thể L (tức hơn biến thể mạnh nhất của lát, chọn theo hướng bất lợi cho mình).

Các họ phép so, cố định:

| Họ | Phép so | Lát |
|---|---|---|
| A (AniList) | {feed, gated, auto} × {phổ biến, đang nổi, ALS, Item-KNN, Session-KNN ×3}; gated − feed; auto − feed | all, warm, sparse_user, new_user |
| B (truyện mới, AniList) | discover × từng baseline truyện mới, rổ chỉ truyện mới | new_item |
| C (Goodreads) | như họ A, và discover ở new_item nếu có baseline cùng rổ (tính vào họ này) | all, warm, sparse_user, new_user |
| D (M2) | sau − trước, cho feed, gated, auto, trên từng bộ | all, warm, sparse_user, new_user |
| E (hai tầng, sau sửa M3a) | đủ mặt − phổ biến thật; đủ mặt − chỉ CF | all, warm, sparse_user, new_user |

## 4. Tiêu chí đạt (giữ khung §4 masterplan, bỏ phần FacetRec)

| # | Lát | Đạt khi |
|---|---|---|
| T1 | AniList, có lịch sử (all, warm) | Engine mặc định `auto` **không kém** baseline mạnh nhất: cận trên KTC 95% của (baseline − auto) ≤ 3% NDCG của baseline đó |
| T2 | AniList, có lịch sử | (mức tốt) `auto` hơn ALS và Item-KNN, qua Holm |
| T3 | Goodreads, có lịch sử | Như T1 (đối chứng) |
| T4 | Truyện mới | `discover` hơn baseline theo tag (content-based chuẩn), qua Holm, **và** không thua có ý nghĩa baseline luật nào (ngẫu nhiên, mới ra, người sáng tác) |
| T5 | Truyện mới | (mức tốt) hơn mọi baseline qua Holm và ≥ +20% so baseline tốt nhất |
| T6 | Người mới | `auto` ≥ +20% tương đối so phổ biến (ngưỡng đã chốt 06/11) |
| T7 | Người mới | (mức tốt) ≥ +20% so Item-KNN từ cùng 3 mục mồi và cận dưới KTC > 0 |

Không đạt thì ghi "không đạt" kèm nguyên nhân đã biết hoặc "chưa rõ". Tiêu chí cũ ngày 06/11 (`docs/success-criteria.md`) không bị hạ; chỗ nào số cũ dựa vào lỗi thì ghi "đã rút".

## 5. Điều kiện để một con số được trích

Có file JSON nguồn, mã commit, số người chấm, và (nếu là phép so) KTC. Số phụ thuộc nhánh `taste` chỉ được trích sau khi ALS học lại đúng train của nhánh đó (L3); chưa làm thì rút "+48% so ALS". So AniList với Goodreads ở giao thức B phải ghi chú hai bộ khác định nghĩa "thích" (L4).

## Bổ sung (07/12, **sau** khi đã xem số truyện mới; không đổi ngưỡng hay phép so)

- Phát hiện: `discover` đã lưu dùng mặt `pace` có `log_popularity` chụp lúc crawl (L2), còn các baseline truyện mới thì không. Người dùng quyết định huấn luyện lại riêng `discover` trên `data/processed_v3` (pace đã sửa), seed 0, 1, 2.
- Phán quyết T4, T5 **chờ** bản huấn luyện lại. Khi chấm lại giữ nguyên: rổ chính chỉ gồm truyện không có trong train (AniList: 572 truyện), toàn bộ 3.331 người, cùng 5 baseline và họ phép so B; NDCG từng người lấy trung bình qua 3 seed rồi mới bootstrap.

## Bổ sung 2 (08/12, 00:50, **trước** khi có bất kỳ số nào của trọng số huấn luyện lại)

Luật quyết định, ghi trước để không sa vào chỉnh mãi một hướng:

1. `feed`/`gated` huấn luyện lại mà vẫn không đạt T1 so ALS/KNN: dừng phát triển hai tháp cho người đã có lịch sử, báo cáo là **kết quả âm**.
2. `discover` (trung bình 3 seed) không đạt T4 so tag TF-IDF: gợi ý truyện mới dùng baseline nội dung tốt nhất.
3. Phương pháp mới nào (tổ hợp điểm...) chỉ được **chọn tham số trên tập validation cắt từ cuối train** (theo thời gian), rồi mới chấm test một lần. Không chỉnh theo test. Vì test đã bị xem trước đó (M6), kết quả vẫn ghi là thăm dò.
4. Sửa M1 lần hai trước khi huấn luyện `feed`/`gated`: hiệu chỉnh log q ở cả cột dương (Yi 2019). `discover` tắt logQ nên không bị ảnh hưởng; cả 3 seed của nó cùng một công thức.
