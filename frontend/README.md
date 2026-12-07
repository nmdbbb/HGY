# Frontend demo

```bash
streamlit run frontend/app.py
```

Chạy từ thư mục gốc của repo. Demo đọc `data/processed` (đổi bằng biến môi
trường `TRUYEN_RECO_ARTIFACTS`) và gọi thẳng `RecommenderService`, không cần bật
API. Ảnh bìa tải từ máy chủ AniList nên cần mạng.

Hai chế độ: người đọc mới (chọn bìa) và người đọc mẫu lấy từ train (giao diện chỉ
hiện số thứ tự, không hiện mã người dùng). Truyện gắn nhãn 18+ được lọc ở lưới
chọn bìa, ở gợi ý và ở tên truyện nêu trong lời giải thích.
