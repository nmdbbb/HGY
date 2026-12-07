# Tóm tắt tiến độ (cập nhật 00:35 ngày 08/12/2026)

> **Cập nhật 08/12:** đã viết `muc-danh-gia.md` (O2.10), thêm ghi chú trạng thái vào `hien-trang-du-an.html`, đọc lại `api/service.py` và bộ lọc L1 (không thấy lỗi), chạy thử API (5 engine, lọc 18+ và nước đúng) và giao diện Streamlit (nạp được, không lỗi).
> Huấn luyện **chậm vì máy chạy pin và ngủ**: 00:34 mới tới epoch 4/30 của lượt đầu.

Nhánh: `feat/sua-loi-o1-o2-o3` (đã gộp O1, O2, O3). Kiểm sau gộp: 128 test qua, ruff sạch. CI trên GitHub: chưa kiểm.
**Chưa duyệt:** supervisor mới duyệt M1 và M2. Phần còn lại gộp thẳng vì hết usage, cần đọc lại trước khi mở PR.

## 1. Đã làm

| Việc | Nội dung | Commit |
|---|---|---|
| Báo cáo | Gộp thành `hien-trang-du-an.html`, phân công `phan-cong-O1-O2-O3.md` | 1317f0c |
| O1.1 M2 | Phục vụ đúng công thức lúc học `(cos + g·bias)/0,07` (đã duyệt) | 838096e |
| O1.2 B1, O1.3 M1 | Trọng số taste không ghi đè; trừ log q sau khi chia nhiệt độ (M1 đã duyệt) | fff011c |
| L3 | Học lại ALS đúng train của nhánh taste | 94355c5, e1e13e2 |
| O1.7 | Baseline truyện mới (`scripts/baseline_new_item.py`) | 1e94cfa |
| O1.6 | `muc-phuong-phap.md` | 982eea9, eb73202 |
| O2.1 | Đóng băng tiêu chí (`tieu-chi-danh-gia.md`) | 46d7406, 7de54c4 |
| O2.3 M3a, O2.6 | Sửa M3a, bootstrap ghép cặp + Holm | 051b8a8, 0167369 |
| O3.1 L1/L2 | Đặc trưng `pace` sạch ở `data/processed_v3` (109.393 lượt bỏ dở) | 88e562f |
| O3.2–O3.7 | Lọc 18+ và nước trước top-k, người đọc mẫu, giới hạn đầu vào, sửa lời giải thích, torch/CI | 725974e |
| O3.9 | README: bản quyền, trích dẫn, 18+ | 7da553e |
| Demo | `auto` tạm đi hệ hai tầng/ALS; đổi lại bằng `TRUYEN_RECO_AUTO_ENGINE=routed` | 902a8d6 |
| O3.11 | `muc-du-lieu.md` | 4add2b9 |

## 2. Kết quả quan trọng

### Sửa M2 làm feed/gated (trọng số cũ) kém đi
AniList, 7.510 người, NDCG@10:

| Mô hình | Trước sửa | Sau sửa |
|---|---|---|
| feed (all) | 0,1131 | 0,0892 |
| feed (warm) | 0,0992 | 0,0682 |
| feed (new_user) | 0,3771 | 0,3561 |
| gated (all) | 0,1161 | 0,0892 |

Mốc so (all): ALS 0,1097, Session-KNN 0,1096, Item-KNN 0,1077, phổ biến 0,0769.
Giả thuyết có bằng chứng: M1 và M2 bù trừ nhau. Sau sửa, top-10 trùng top phổ biến 47% → 83%. Cần huấn luyện lại mới kết luận được.
**Không viết "feed tốt nhất" hay "sửa M2 cải thiện".**

### Truyện mới (3.331 người, trọng số cũ, rổ chỉ truyện mới)

| Phương pháp | NDCG@10 |
|---|---|
| ngẫu nhiên | 0,0131 |
| mới ra trước | 0,0190 |
| cùng người sáng tác | 0,0711 |
| tag TF-IDF | 0,0801 |
| nội dung → ALS | 0,1146 |
| discover (dính rò rỉ L2) | 0,1864 |
| discover, thay pace bằng bản sạch (thăm dò) | 0,0924 |

**Không viết "discover hơn baseline"** trước khi huấn luyện lại. Số 0,0173 cũ không tái lập (toàn danh mục: 0,0127–0,0128).

## 3. Đang làm: huấn luyện lại (chạy nền, không cần Claude)

- Thứ tự: discover seed 0 → feed + feed_gated seed 0 → discover seed 1, 2 → chấm truyện mới.
- Thời gian: discover khoảng 42–47 phút mỗi seed (đo được); feed/gated chưa đo. Tổng ước chừng 3–4 giờ, có thể hơn.
- Xem tiến độ: `tail -f data/processed_v3/train.log` (xong khi thấy `XONG TẤT CẢ`).
- Kết quả: `data/processed_v3/embedding_v3_*.json`, `new_item_discover_seed*.json`, `two_tower_*_seed*.pt`.
- Cắm sạc, đừng tắt máy. Script và code huấn luyện nằm trong `/private/tmp/claude-502/s/927018674477/scratchpad`, khởi động lại máy có thể mất.

## 4. Chưa làm

### Phải làm trước khi nộp
1. **Chấm trọng số mới** (sau khi train xong), từ gốc repo:
   ```bash
   PYTHONPATH=src .venv/bin/python scripts/eval_saved.py two_tower_feed_seed0.pt two_tower_gated_seed0.pt \
     --out-dir data/processed_v3 --max-users 100000
   ```
   Truyện mới của discover: đọc `new_item_discover_seed*.json`. Muốn có khoảng tin cậy thì chạy `scripts/bootstrap_compare.py` và `bootstrap_new_item.py` (xem `--help`).
2. Điền các chỗ "chờ huấn luyện lại" trong `muc-phuong-phap.md`, `tieu-chi-danh-gia.md`.
3. Bổ sung mục 9 của `muc-danh-gia.md` bằng số sau huấn luyện lại.
4. Đánh dấu việc xong trong `phan-cong-O1-O2-O3.md`.
5. Bấm thử demo bằng tay trên trình duyệt (mới kiểm tự động).
6. Duyệt diff phần đánh giá của O2 (bootstrap, M3a); M1, M2, L1, `api/service.py` đã đọc.
7. Slide thuyết trình.
8. Nếu muốn dùng trọng số mới cho demo: chép vào thư mục demo đọc, rồi đặt `TRUYEN_RECO_AUTO_ENGINE=routed`, chỉ khi điểm thắng ALS.

### Việc chỉ bạn làm được
- Gửi email xin phép AniList (xem `muc-du-lieu.md`).
- Quyết định xử lý `usernames.json` và `salt.txt`.
- Repo đang **public**: cân nhắc chuyển private.

### Để sau hoặc bỏ
- O1.5 (bảng 2×2), O3.8 (ablation từng mặt), O3.10 (bộ mã hoá ảnh), FacetRec.

## 5. Hạn chế phải ghi trong báo cáo
- Đầu thời điểm của feed/gated vẫn dùng `is_finished` lấy lúc crawl.
- M1 chỉ hiệu chỉnh log q ở mẫu âm (Yi 2019 hiệu chỉnh cả mẫu dương). Nếu kết quả train xấu thì kiểm chỗ này.
- feed/gated chỉ có 1 seed; số epoch của discover cũ không được ghi lại.
- Khoảng 9,7% dòng train có ngày 1970.

## 6. Mốc
Báo cáo khoảng thứ Tư 09/12, thuyết trình thứ Sáu 11/12.
