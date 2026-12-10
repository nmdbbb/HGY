# Phân công O1 / O2 / O3: breakdown chi tiết

Lập 07/12/2026. Dựa trên masterplan (Phần 3 của `hien-trang-du-an.html`), code hiện tại và kết quả kiểm dữ liệu tối 07/12.
Hạn nộp báo cáo ≈ **thứ Tư 09/12**, thuyết trình **thứ Sáu 11/12**.

Thời lượng ghi ở từng việc là **ước lượng**, chưa đo. Mã lỗi (M1, M2, L1, B3…) xem Phần 2 của `hien-trang-du-an.html`.

---

## 0. Ba owner là gì

| Owner | Vai trò nói đơn giản | Câu hỏi phải trả lời được khi bảo vệ | Giao ra |
|---|---|---|---|
| **O1: Mô hình** | Người làm cho mô hình **đúng** | "Mô hình học cái gì, chấm điểm thế nào, lỗi nào đã sửa?" | Code mô hình đã sửa, trọng số mới, mục *Phương pháp* |
| **O2: Đánh giá** | Trọng tài: đặt luật chơi và **đo** | "Hơn baseline nào, bao nhiêu, chắc đến đâu?" | Bảng kết quả có khoảng tin cậy, mục *Đánh giá* và *Kết quả* |
| **O3: Dữ liệu, đặc trưng, sản phẩm** | Người làm cho dữ liệu **sạch** và demo **chạy** | "Dữ liệu từ đâu, đặc trưng nào có ích, demo có an toàn không?" | Demo, ablation đặc trưng, mục *Dữ liệu*, *Giải thích*, *Đạo đức*, slide |

Quan hệ: O3 đưa đặc trưng → O1 huấn luyện → O2 chấm → cả nhóm viết. O2 **không** sửa mô hình để số đẹp hơn; O1 **không** tự chấm rồi tự công bố.

### Nên đi phương án nào

Trong repo trên máy này chưa thấy code **FacetRec** (mô hình mới tách điểm theo bốn mặt), và đã tới mốc "giờ 24". Đề xuất **phương án lùi 2**: sửa mô hình hiện có, chấm lại, ghi FacetRec là hướng phát triển. Các việc dưới đây xếp theo đó. Nếu nhóm đã làm FacetRec ở nơi khác, xem mục 5.

### Mức ưu tiên

- **P0**: không làm thì không nộp được hoặc báo cáo sai.
- **P1**: làm nếu kịp trước khi nộp; tăng điểm rõ.
- **P2**: ghi vào "hướng phát triển".

---

## 1. Tình trạng dữ liệu (đã kiểm tối 07/12)

### Dùng được

| Thư mục trong `data/` | Dùng cho | Quy mô train | Có trọng số `.pt` |
|---|---|---|---|
| `processed/` | AniList, giao thức A (chính) | 1.520.121 dòng · 6.535 người | feed, gated, discover |
| `processed_gr/` | Goodreads khớp quy mô | 1.462.766 · 40.855 | feed, gated, discover |
| `processed_gr_full/` | Goodreads đầy đủ | 3.150.196 · 88.204 | feed, gated |
| `processed_anilist_b/` | Giao thức B, AniList | 5.142.142 · 33.754 | không |
| `processed_hgn_none/`, `_volume/` | Giao thức B, Goodreads | 1,92 và 1,34 triệu | không |
| `raw/`, `external/` | Dữ liệu gốc | AniList: 37.282 người, 14,66 triệu mục | |

- Không có dòng trùng, không có cặp (người, truyện) nằm cả ở train lẫn test/val, người "mới" không lọt vào train.
- File JSON thô đọc được hết; 5 file Goodreads `.gz` không hỏng.
- Chấm lại `feed`, `gated`, `auto` ra **đúng từng số** đã công bố. Goodreads `feed` 0,0625 và `discover` truyện mới 0,0330 cũng khớp.
- 83 test đều qua (Python 3.12, có `torch`, `PYTHONPATH=src`).

### Vấn đề phải xử lý

| # | Phát hiện | Ảnh hưởng | Giao cho |
|---|---|---|---|
| D1 | `discover` AniList, truyện mới: chấm từ trọng số đã lưu ra **0,0158** (1.000 người), 0,0112 (2.000), **0,0127** (toàn bộ). Tài liệu ghi **0,0173** | Con số cold-start chính không tái lập được; chưa rõ nguyên nhân | O2 |
| D2 | Độ phủ `discover` đổi theo cỡ mẫu: 0,16 (1.000) → 0,26 (2.000) → 0,48 (toàn bộ) | Không được ghi độ phủ mà không kèm số người | O2 |
| D3 | Không thấy file kết quả của thang bốn mặt AniList (0,0055 → 0,0165) | Phải chạy lại mới được trích | O1 + O3 |
| D4 | Train không còn dòng `DROPPED`; `drop_rate`, `mean_drop_position` là hằng số (**xác nhận L1 trên dữ liệu thật**). Có **109.393** lượt bỏ dở cập nhật trước mốc cắt để đưa lại | Sửa được ngay | O3 |
| D5 | **148.176 dòng train (≈ 9,7%)** có ngày 1970 (thiếu cả `created_at` lẫn `updated_at`) | Luôn rơi vào train; phải ghi vào hạn chế | O3 |
| D6 | Truyện 18+: **6.688 / 34.608 truyện (19,3%)**, 13,6% số dòng test | Lỗi B3 nặng hơn tưởng: demo rất dễ hiện bìa 18+ | O3 |
| D7 | `processed/interactions.parquet` là bản crawl mở rộng (36.837 người), lớn hơn dữ liệu đã tạo ra train/test | Chạy lại `train.py` vào `data/processed` sẽ **đổi và ghi đè** tập chia | Cả nhóm |
| D8 | `data/raw/anilist/` có `usernames.json` (tên thô) và `salt.txt` | Không gửi nguyên thư mục này cho ai | O3 |

---

## 2. Việc chung, làm trước tiên (P0, tối 07/12)

- [ ] **C1. Sao lưu `data/processed*`** ra ổ khác. (~15 phút)
- [ ] **C2. Quy tắc không ghi đè:** không chạy `train.py`, `train_embedding.py --save` hay `eval_saved.py` thẳng vào `data/processed`. Làm trên bản sao: `cp -R data/processed data/processed_v2`. `eval_saved.py` ghi đè `eval_saved.json` trong thư mục `--out-dir`.
- [ ] **C3. Môi trường:** `python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev,demo]" torch`. (~20 phút)
- [ ] **C4. Nhận owner**, chốt giờ nộp và rubric của giảng viên.
- [ ] **C5. Đóng băng tiêu chí** (O2 soạn, cả nhóm đồng ý, commit) **trước khi** ai nhìn số mới.

---

## 3. O1: Mô hình

**Mục tiêu:** mô hình lúc phục vụ chính là mô hình lúc học, và các lỗi huấn luyện được sửa.

### O1.1 Sửa M2: công thức chấm lúc phục vụ (P0, ~2 giờ)

- **Vì sao:** khi học, điểm là `(cos + g·bias) / 0,07`. Khi phục vụ lại là `cos / 0,07 + g·bias`. Phần độ phổ biến bị yếu đi khoảng 14 lần.
- **Làm:**
  1. `src/truyen_reco/models/two_tower.py` dòng 390–392: cộng `g·bias` **trước** rồi mới chia 0,07.
  2. Thêm test trong `tests/test_serving.py`: blob **có** đầu thời điểm, điểm phục vụ phải bằng điểm tính theo công thức train. Test hiện có không bắt được vì dùng blob không có đầu thời điểm.
- **Xong khi:** test mới thất bại với code cũ, qua với code mới.
- **Lưu ý:** sửa xong, số `feed`/`gated`/`auto` sẽ đổi, có thể tốt hơn hoặc xấu đi. Ghi cả hai bản.
- **Giao tiếp:** báo O2 chấm lại ngay (không cần huấn luyện).

### O1.2 Sửa B1: lưu trọng số không ghi đè nhau (P0, ~30 phút)

- **Làm:** `scripts/train_embedding.py`, chỗ `two_tower_{SAVE_AS[label]}.pt`: thêm `args.split` vào tên khi split khác `temporal`. Sửa lệnh trong `README.md`.
- **Xong khi:** chạy `--split taste --save` không đụng `two_tower_feed.pt`.

### O1.3 Sửa M1: hiệu chỉnh logQ (P1, ~1 giờ code)

- **Vì sao:** `log q` bị trừ trước khi chia 0,07, nên mạnh gấp khoảng 14 lần công thức chuẩn.
- **Làm:** trong vòng lặp train: tính `logits / 0.07` trước, sau đó mới trừ `correction` ở cột mẫu âm.
- **Xong khi:** có test nhỏ cho hàm tính logits.
- **Chỉ có giá trị nếu làm O1.4.**

### O1.4 Huấn luyện lại (P1, 6–9 giờ máy, chạy nền)

- **Phụ thuộc:** O1.1, O1.3, O3.1 (đặc trưng `pace` đã sửa), C5.
- **Làm:** trên `data/processed_v3/` (do O3.1 tạo, để không đè trọng số cũ mà O2.2 đang dùng):
  ```bash
  python scripts/train_embedding.py --out-dir data/processed_v3 \
      --variants gu feed discover feed_gated --seeds 0 1 2 \
      --save --out-name embedding_v2.json
  ```
  ~44 phút mỗi lượt theo tài liệu, chưa đo trên máy này.
- **Xong khi:** có trọng số và JSON; ghi commit, seed, giờ chạy. O2 chấm lại trên `processed_v3`.
- **Cổng quyết định (trưa 08/12):** nếu O1.3 và O3.1 chưa xong thì **bỏ O1.4**, báo cáo theo trọng số cũ đã sửa M2.

### O1.5 Bảng 2×2: logQ × đầu thời điểm (P2)

Bốn cấu hình có/không logQ, có/không đầu thời điểm, để biết mỗi phần góp gì.

### O1.6 Viết mục Phương pháp (P0, ~3 giờ)

- Kiến trúc hai tháp, công thức điểm và hàm mất mát, bốn engine.
- Bảng lỗi đã tự soát: lỗi → ảnh hưởng → đã sửa / chưa.
- Dropout đúng: ID truyện 20%, ID người 20%, `delta_u` của cổng 30%.
- Trích dẫn DropoutNet (Volkovs 2017), logQ (Yi 2019).
- FacetRec là hướng phát triển.
- **Không viết** "lời giải thích đúng cơ chế mô hình": hiện là hậu kiểm.

### O1.7 Baseline cho truyện mới (P0, ~4 giờ, chuyển từ O2)

- **Vì sao:** hiện mọi baseline bằng 0 do cấu trúc, "thắng 0" không chứng minh gì (M4).
- **Làm:** một script mới, ví dụ `scripts/baseline_new_item.py`, chỉ xếp các truyện chưa có trong train:
  1. Ngẫu nhiên (mốc sàn).
  2. Mới ra trước.
  3. Theo người sáng tác: ưu tiên truyện cùng người viết/vẽ với bộ đã đọc.
  4. Theo tag: cosine TF-IDF `theme` giữa lịch sử và truyện.
  5. (nếu kịp) Hồi quy nội dung → vector ALS.
- **Lưu ý:** không dùng `popularity` lấy lúc crawl (chính là rò rỉ L2).
- **Cần chốt:** `discover` xếp toàn danh mục, nên so cả hai kiểu rổ (toàn danh mục và chỉ truyện mới) hoặc ép mọi phương pháp cùng một rổ.
- **Xong khi:** bảng 5 dòng cạnh `discover`.

---

## 4. O2: Đánh giá và baseline

**Mục tiêu:** mỗi con số trong báo cáo có file nguồn, có baseline đúng loại, có độ chắc chắn.

### O2.1 Văn bản tiêu chí và giao thức (P0, ~1 giờ, tối nay)

- **Làm:** một trang ghi: lát nào, baseline nào, số người chấm (**cố định một số cho mọi mô hình**, nên chấm toàn bộ người nếu chạy kịp), seed, thế nào là "hơn". Lấy khung ở §4 masterplan, bỏ các dòng cần FacetRec.
- **Phải nói thẳng:** test đã bị xem nhiều lần (M6). Nếu không kịp tạo validation theo thời gian, ghi là hạn chế, không gọi là "test đọc một lần".
- **Xong khi:** đã commit trước khi có số mới.

### O2.2 Chấm lại sau khi sửa M2 (P0, ~1 giờ, phụ thuộc O1.1)

- **Làm:** trên bản sao thư mục:
  ```bash
  python scripts/eval_saved.py two_tower_feed.pt two_tower_gated.pt two_tower_discover.pt \
      --route two_tower_feed.pt two_tower_gated.pt --out-dir data/processed_v2 --max-users 100000
  ```
  Với Goodreads: `cp -R data/processed_gr data/processed_gr_v2` rồi chạy với `--out-dir data/processed_gr_v2`.
- Chạy thêm `--gate-sweep` nếu muốn giữ phần quét cổng.
- **Xong khi:** bảng "trước sửa / sau sửa" cho 5 lát. Chấm baseline (phổ biến, ALS, KNN) trên **cùng số người**.

### O2.3 Sửa M3a và chạy lại ablation hệ hai tầng (P0, ~1 giờ)

- **Vì sao:** `{}` bị hiểu thành "đủ bốn mặt", nên dòng "phổ biến" và "CF" chạy sai.
- **Làm:** `src/truyen_reco/models/hybrid.py` dòng 38: dùng mặc định chỉ khi `facet_weights is None`. Thêm một dòng "phổ biến" thật trong `scripts/evaluate.py`. Thêm test.
- **Xong khi:** `evaluate.py` chạy lại trên bản sao, bảng mới thay số "+90%".

### O2.4 Truy nguyên số `discover` 0,0173 (P0, ~1 giờ)

- **Quy tắc bắt buộc:** lát truyện mới luôn chấm trên **toàn bộ 3.331 người**. Chỉ đổi mẫu mà số đã chạy từ 0,0108 đến 0,0158, lớn hơn cả mức tăng của `art` (+0,002).
- **Làm:** thử cỡ mẫu 1.000/1.500/2.000/toàn bộ; xem `git log` và hỏi người huấn luyện xem trọng số đã lưu có phải đúng lượt đó không.
- **Xong khi:** hoặc giải thích được, hoặc báo cáo dùng số tái lập được (**0,0127 trên toàn bộ người**) và ghi rõ. Nếu sửa O1/O3 và huấn luyện lại thì dùng số mới.

### O2.5 (đã chuyển sang O1.7)

O1 viết baseline truyện mới; O2 chấm bằng cùng số người và đưa vào O2.6.

### O2.6 Khoảng tin cậy theo người dùng (P0, ~3 giờ)

- **Vì sao:** kiểm định hiện chỉ đo nhiễu do seed, không đo nhiễu giữa người dùng (M5).
- **Làm:** cho `metrics.evaluate` trả thêm NDCG **từng người**; viết hàm bootstrap ghép cặp (lấy mẫu lại người, 10.000 lần), ra KTC 95% cho hiệu hai mô hình. Nhiều phép so thì hiệu chỉnh Holm.
- **Xong khi:** mọi câu "hơn X%" trong báo cáo có KTC. KTC chứa 0 thì viết "chưa khác biệt".

### O2.7 Item-KNN và Session-KNN trên AniList (P0, ~1 giờ)

- **Làm:** `python scripts/crossarm_knn.py --out-dir data/processed_v2 --max-users <số đã chốt>`.
- **Xong khi:** cùng bảng, cùng tập người với hai tháp.

### O2.8 Sửa L3: ALS học đúng train của nhánh taste (P1, ~2 giờ)

- **Làm:** trong `train_embedding.py`, khi `--split taste` thì fit lại ALS trên `train` mới thay vì dùng `als_user`/`als_item` đã lưu. `log_pop_60d` cũng không được đếm sau mốc cắt.
- **Không kịp:** bỏ hẳn "+48% so ALS" khỏi báo cáo.

### O2.9 L4: hai bộ khác định nghĩa "thích" (P1, ghi chú)

Ghi rõ dưới mọi bảng so AniList với Goodreads ở giao thức B. Chạy lại cho đồng nhất là P2.

### O2.10 Bảng số chuẩn và mục Đánh giá / Kết quả (P0, ~4 giờ)

- Một bảng duy nhất: số, file JSON nguồn, commit, số người chấm.
- Bảng "đã rút": cổng +1,9%/−5,2%, "auto lấy max", logQ là hệ số đánh đổi, "+90% so phổ biến", "+48% so ALS".
- Phán quyết từng tiêu chí: đạt / không đạt / lý do.
- **Xong khi:** O1 soát chéo xong.

---

## 5. O3: Dữ liệu, đặc trưng, giải thích, sản phẩm

**Mục tiêu:** đặc trưng không chứa thông tin tương lai, demo trình diễn được và an toàn.

### O3.1 Sửa L1 và L2 trong đặc trưng `pace` (P1, ~3 giờ, **gấp vì O1.4 chờ**)

- **L1:** viết script dựng lại `pace`, **không** chạy lại `train.py`:
  1. Đọc `train.parquet`, `media_core.parquet`, `interactions.parquet`.
  2. Lấy dòng `DROPPED` của người trong train, truyện trong lõi, có `0 < updated_at ≤` mốc cắt trong `index.json` (109.393 dòng). **Phải lọc theo `updated_at`**, không theo `created_at`/`event_time`: truyện thêm trước mốc cắt nhưng bỏ sau mốc cắt là thông tin tương lai.
  3. Gọi `build_pace(media, train + dropped)`. Chỉ đưa vào đặc trưng, **không** làm mẫu dương.
- **L2:** trong `features/build_features.py`, thay `log_popularity` bằng số lượt đếm trong train; bỏ hoặc ghi rõ `is_finished`, `chapters` là trạng thái lúc crawl.
- Tạo `cp -R data/processed data/processed_v3`, ghi `facet_pace` mới vào `data/processed_v3/facets.npz`, giữ nguyên thứ tự truyện.
- `np.savez_compressed` chỉ ghi những gì được truyền vào: phải giữ đủ các mảng khác (`facet_*`, `user_factors`, `item_factors`, `popularity`, `art_raw`, `art_ids`).
- Chưa sửa ở đây: các dòng train hiện có vẫn mang trạng thái lúc crawl (M7). Ghi vào hạn chế.
- **Xong khi:** `drop_rate` có nhiều hơn một giá trị; có test.

### O3.2 Lọc truyện 18+ (P0, ~1 giờ)

- **Làm:** `api/service.py`: loại `is_adult` ở cả `onboarding()` (`models/cold_start.py::onboarding_grid`) và `recommend()`, **trước** khi cắt top-k.
- **Xong khi:** có test; mở demo không thấy bìa 18+.

### O3.3 Sửa lọc nước (P0, ~1 giờ)

- **Vì sao:** hiện lấy `3×k` rồi mới lọc, chọn riêng manhua dễ ra rất ít.
- **Làm:** lọc trên toàn bộ điểm rồi mới lấy top-k (cần thêm tham số mặt nạ vào `top_k`). Làm chung với O3.2.
- **Xong khi:** chọn CN vẫn ra đủ 10 truyện.

### O3.4 Sửa hoặc bỏ nút nhịp "ngắn/dài" (P0, ~30 phút)

`service.py` không truyền `pace_table` vào `profile_from_picks`, và hai tháp cũng không dùng hồ sơ đó. **Bỏ nút** trong `frontend/app.py` là cách nhanh và trung thực nhất.

### O3.5 Chế độ người dùng mẫu trong demo (P1, ~1 giờ)

Demo hiện không gửi `user_id` nên `auto` luôn đi nhánh người mới. Thêm ô chọn vài người dùng (mã đã băm) từ train.

### O3.6 Cài đặt, CI, giới hạn đầu vào (P0, ~2 giờ)

- Thêm `torch` vào `pyproject.toml`; kiểm Dockerfile.
- `ruff check .`: sửa hoặc cấu hình loại trừ.
- `api/schemas.py`: `top_k: int = Field(10, ge=1, le=50)`; giới hạn `n` của `/onboarding`.
- **Xong khi:** máy sạch `pip install -e .` rồi chạy được API; CI xanh.

### O3.7 Sửa câu chữ lời giải thích (P0, ~1 giờ)

- Đổi thành "giống những gì bạn đã chọn ở…", không nói "hệ ưu tiên mặt X" (trọng số đó hai tháp không dùng).
- Sửa các câu "+48%", "lấy max ở mọi lát" trong mô tả API (`schemas.py`, `service.py`) và `README.md`.

### O3.8 Ablation bỏ từng mặt (P1, vài giờ máy, phụ thuộc O3.1)

- **Làm:** `train_embedding.py --facet-ablation` hiện chỉ cộng dồn theo một thứ tự. Thêm cấu hình **bỏ từng mặt**, và một đối chứng **vector ngẫu nhiên cùng số chiều**. Ít nhất 3 seed.
- **Không kịp:** giữ kết quả `art` (t = 4,10) với ghi chú, không trích "gấp 3 lần" và "+104%".

### O3.9 Tuân thủ (P0, ~1 giờ)

- Xoá hoặc tách `usernames.json` và `salt.txt` khỏi thư mục chia sẻ.
- Gửi email xin phép AniList, lưu lại; ngừng crawl thêm.
- Ghi nguồn ảnh bìa, giấy phép và hai trích dẫn Goodreads (Wan & McAuley 2018; Wan và cộng sự 2019).

### O3.10 Nét vẽ: so với encoder học sẵn (P2)

CLIP/DINOv2 trên bìa, so với 15 thống kê thủ công và vector ngẫu nhiên; truy hồi cùng hoạ sĩ so với chỉ dùng metadata (M10).

### O3.11 Viết mục Dữ liệu, Giải thích, Demo, Đạo đức; ghép slide (P0, ~5 giờ)

- Phần nghiệp vụ: người dùng đích, tình huống, KPI, phạm vi.
- Hạn chế dữ liệu: D5, D6, manhua 7,0%, chỉ đánh giá offline, bìa không phải nét vẽ trang trong.
- **Quay video demo dự phòng.**

---

## 6. Nếu nhóm vẫn làm FacetRec

Chỉ làm khi có người đã viết được phần lõi. Thêm cho O1:

- [ ] Bốn vector mặt cho truyện và người; điểm = tổng có trọng số của bốn mặt + ID + độ phổ biến.
- [ ] Bỏ ngẫu nhiên cả mặt (facet dropout).
- [ ] Test: tổng các mặt bằng điểm tổng (sai số < 1e-5).
- [ ] So với tháp hiện tại cùng ngân sách, 3 seed (O2 chấm).

Không chạy được trước trưa 08/12 thì dừng.

---

## 7. Lịch và phụ thuộc

| Mốc | O1 | O2 | O3 |
|---|---|---|---|
| **Tối T2 07/12** | O1.1, O1.2 | O2.1 | O3.1, O3.9 |
| **Sáng T3 08/12** | O1.3, O1.7 | O2.2, O2.3, O2.4 | O3.2, O3.3, O3.4 |
| **Trưa T3** | **Quyết định: có huấn luyện lại không?** | | |
| **Chiều–tối T3** | O1.4 (nền), O1.6 | O2.6, O2.7 | O3.6, O3.7, O3.8 (nền) |
| **T4 09/12** | Soát số của O2 | O2.10, đóng băng bảng số | O3.11, biên tập, nộp |
| **T5 10/12** | Slide phần mình | Slide phần mình | Ghép slide, video, diễn tập |
| **T6 11/12** | Thuyết trình | Thuyết trình | Thuyết trình |

Chuỗi phụ thuộc cần canh:

```
O1.1 ──► O2.2 ──► O2.6 ──► O2.10 ──► báo cáo
O3.1 ──► O1.4 ──► O2.2 (lần 2)
O1.3 ──┘
```

**Thiếu giờ thì cắt theo thứ tự:** O3.10 → O1.5 → O3.8 → O1.4 (kéo theo O1.3, O3.1) → O2.8 → O3.5.

Bộ tối thiểu để nộp trung thực: C1–C5, O1.1, O1.2, O1.6, O1.7, O2.1–O2.4, O2.6, O2.7, O2.10, O3.2–O3.4, O3.6, O3.7, O3.9, O3.11.

---

## 8. Quy tắc làm chung

- Mỗi owner một nhánh git; gộp ở trưa T3 và sáng T4.
- Không sửa code của owner khác mà không báo.
- Review chéo: O1 soát số của O2, O2 soát số của O3, O3 soát mô tả mô hình của O1.
- Số nào không có file kết quả thì không đưa vào báo cáo.
- Kết quả xấu vẫn ghi; không hạ tiêu chí sau khi xem số.
