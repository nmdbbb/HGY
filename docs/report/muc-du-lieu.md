# Dữ liệu, đặc trưng, giải thích, demo và đạo đức

Phần của O3. Số liệu mô hình (NDCG, độ phủ, khoảng tin cậy) không ghi ở đây mà ở `muc-danh-gia.md`.

Nguồn của các số trong tài liệu: **[A]** đếm lại ngày 07/12/2026 trên `data/processed` (chỉ đọc; chỉ số tổng hợp); **[B]** `data/processed_v3/rebuild_pace.json`; **[C]** `data/processed/evaluation.json` và `docs/research-notes.md`; **[D]** lần chạy thử API ngày 07/12/2026.

## 1. Bài toán nghiệp vụ

**Người dùng đích.** Người đọc manga, manhwa, manhua trên một sổ theo dõi hoặc nền tảng đọc đa nguồn gốc. Đồ án mô phỏng bối cảnh sổ theo dõi (dữ liệu AniList); nó không có dữ liệu mua chương hay thời gian đọc.

**Tình huống.**

| Tình huống | Hệ làm gì |
|---|---|
| Người mới, chưa có lịch sử | Chọn vài bìa trong lưới trải đều theo cụm nét vẽ, nhận gợi ý ngay |
| Người đã có lịch sử | Gợi "đọc gì tiếp theo", có lọc theo nguồn gốc |
| Muốn khám phá | Chế độ `discover`, không dùng đầu độ phổ biến nên chấm được cả truyện chưa ai đọc |

**Giá trị mong đợi** là người đọc tìm được bộ tiếp theo nhanh hơn trong một kho hàng chục nghìn đầu truyện. Đây là giả thuyết, đồ án chưa đo.

**KPI.**

| Tầng | Chỉ số | Trạng thái |
|---|---|---|
| Offline | NDCG@10, Recall@10 theo lát (all, người mới, thưa, warm, truyện mới), độ phủ danh mục | Đo, xem `muc-danh-gia.md` |
| Sản phẩm | Mọi gợi ý có lý do; không hiện truyện gắn nhãn 18+; lọc nguồn gốc vẫn đủ số lượng | Kiểm bằng test và chạy thử (mục 5) |
| Nghiệp vụ (đề xuất) | Tỉ lệ thêm vào danh sách đọc, tỉ lệ đọc tới chương 5, giữ chân 4 tuần | **Chưa đo**; cần người dùng thật và A/B |

Chưa có bằng chứng nối NDCG offline với các KPI nghiệp vụ.

**Phạm vi.** Gợi ý ở cấp đầu truyện. Không gồm: gợi ý chương, đọc nội dung trang truyện, cập nhật mô hình trực tuyến, hệ thống tài khoản.

## 2. Dữ liệu

### 2.1 Nguồn

- **AniList (chính).** Thu bằng `scripts/crawl_anilist.py` qua GraphQL API công khai. Có `countryOfOrigin` (JP/KR/CN), trạng thái đọc năm mức, tiến độ theo chương, vai Story/Art, tag có trọng số, ảnh bìa. Người được lấy mẫu có chủ đích theo nguồn gốc truyện (35% KR, 35% CN, 30% JP).
- **Goodreads Comics & Graphic (đối chứng).** Bộ của McAuley Lab, UC San Diego; chỉ để kiểm phương pháp trên bộ thứ hai (`docs/goodreads-arm.md`).

### 2.2 Quy mô (AniList, giao thức A) [A]

| Tập | Số dòng | Người đọc | Truyện | JP / KR / CN (% lượt) | Truyện 18+ (% lượt) |
|---|---|---|---|---|---|
| train | 1.520.121 | 6.535 | 34.036 | 59,3 / 34,3 / 6,3 | 7,3 |
| test | 380.031 | 7.510 | 28.027 | 44,2 / 48,7 / 7,0 | 13,6 |
| người đọc mới (giữ riêng) | 205.554 | 893 | 26.810 | 56,3 / 37,2 / 6,5 | 8,4 |
| `interactions.parquet` (mọi trạng thái) | 11.783.086 | 36.837 | | | |

- Danh mục lõi: **34.608** truyện: JP 23.654, KR 8.481, CN 2.429, TW 44.
- Mốc cắt: 26/08/2026. Train trải từ 2009 (trừ các dòng thiếu ngày), test từ mốc cắt tới 06/11/2026.
- Trung vị lịch sử trong train: 117 truyện mỗi người.
- Lát truyện mới: 16.121 dòng test, 3.331 người, 572 truyện không có trong train.

`interactions.parquet` là bản crawl mở rộng, lớn hơn bản đã tạo ra train/test. Vì vậy không chạy lại `train.py` vào `data/processed`: tập chia sẽ đổi.

### 2.3 Xử lý

1. Tên người dùng được băm kèm salt trước khi ghi danh sách đọc.
2. Gán tín hiệu: COMPLETED, CURRENT... là dương, PLANNING là "muốn đọc" (không tính là đã đọc), DROPPED là âm.
3. Lọc lõi k-core (người và truyện ≥ 5), giữ riêng 10% người đọc làm "người mới", chia train/test theo mốc thời gian (20% cuối).

### 2.4 Đặc trưng: bốn mặt

| Mặt | Nguồn | Số chiều |
|---|---|---|
| `theme` | tag và thể loại, TF-IDF rồi SVD | 128 |
| `creator` | người viết và người vẽ, hai không gian SVD | 64 |
| `pace` | số chương, thời gian ra, tỉ lệ bỏ dở và vị trí bỏ, điểm | 13 |
| `art` | 15 thống kê mực và tông màu từ ảnh bìa | 15 |

### 2.5 Hai lỗi trong `pace` đã sửa

| Mã | Lỗi | Sửa |
|---|---|---|
| L1 | Train chỉ giữ tín hiệu dương nên không còn DROPPED: `drop_rate`, `mean_drop_position` là hằng số | Lấy lại lượt DROPPED của người trong train, truyện trong lõi, `0 < updated_at ≤` mốc cắt, cặp chưa có trong train. Chỉ dùng tính đặc trưng, không làm mẫu dương |
| L2 | `log_popularity` lấy `popularity` lúc crawl, đã chứa thông tin sau mốc cắt | Đếm số lượt trong train |

Kết quả chạy `scripts/rebuild_pace.py` [B]: thêm **109.393** lượt bỏ dở trên 16.430 truyện; `drop_rate` từ 1 giá trị thành 2.651, `mean_drop_position` từ 1 thành 5.416. Các mảng khác trong `facets.npz` giữ nguyên từng phần tử.

Trong 572 truyện mới của test có 14 truyện mang dấu vết bỏ dở trước mốc cắt (16 lượt trên toàn bộ truyện không có trong train) [A]. Đó là thông tin có trước mốc cắt, nhưng nghĩa là 14 truyện này không hoàn toàn "chưa ai đụng tới".

Bản `pace` mới nằm ở `data/processed_v3`. Trọng số hai tháp đã lưu **vẫn học trên `pace` cũ**; chưa huấn luyện lại thì không được nói việc sửa này làm mô hình tốt hơn. L2 ảnh hưởng lớn tới lát truyện mới của `discover`, nên số truyện mới của mô hình này **chờ huấn luyện lại** trên `data/processed_v3` (xem `muc-danh-gia.md`).

## 3. Giải thích

Hai tháp chấm điểm bằng một vector, không tách theo mặt; hệ hai tầng thì có dùng độ giống từng mặt khi xếp lại. Câu chữ được giữ chung một kiểu và thận trọng. Với hai tháp, lời giải thích là **hậu kiểm**: sau khi mô hình đã chọn truyện, hệ so truyện đó với những gì người đọc đã chọn trên từng mặt và nêu mặt giống nổi nhất, dạng "Giống những gì bạn đã chọn ở chủ đề: gần với *X* (các tag chung)".

- Câu chữ chỉ nói *giống ở đâu*, không nói mô hình chọn *vì* mặt đó.
- Việc chọn mặt nào để nói dùng trọng số của hệ hai tầng cũ như một quy tắc trình bày. API không trả trọng số này cho các engine hai tháp.
- "Chung người sáng tác" chỉ được nói khi hai truyện thật sự có chung mã người sáng tác.
- Tỉ lệ phần trăm hiển thị là độ giống cosine, không phải xác suất người đọc sẽ thích.
- Chưa đánh giá người đọc có thấy lời giải thích đúng hay có ích không.

## 4. Demo

`streamlit run frontend/app.py` hoặc API `uvicorn truyen_reco.api.main:app`.

- Engine mặc định (`auto`) hiện là hệ hai tầng ALS + nội dung: trọng số hai tháp đã lưu được học theo công thức cũ và kém đi sau khi sửa M2 (xem `muc-danh-gia.md`). Ba engine hai tháp vẫn chọn tường minh được. Đổi lại bằng `TRUYEN_RECO_AUTO_ENGINE=routed` sau khi huấn luyện lại và chấm đạt.
- Hai chế độ: người mới (chọn bìa) và người đọc mẫu lấy từ train. Giao diện chỉ hiện số thứ tự, không hiện mã người dùng.
- Lọc 18+ ở lưới bìa, ở gợi ý và ở tên truyện nêu trong lời giải thích; lọc nguồn gốc áp trên toàn bộ điểm trước khi lấy top-k.
- Đã bỏ nút "ngắn/dài" vì nó không có tác dụng lên kết quả.
- Giới hạn đầu vào: `top_k` 1–50, lưới bìa 1–48, tối đa 100 truyện đã chọn.

## 5. Kiểm chạy thật [D]

API khởi động trên `data/processed` (chỉ đọc), gọi thật `/onboarding` và `/recommend`:

| Kiểm | Kết quả |
|---|---|
| Lưới 12 bìa | 12 truyện, 0 truyện 18+ |
| `auto` (đi `hybrid`), top 10 và 50; không lọc, chỉ CN, chỉ KR | đủ số lượng, 0 truyện 18+, 0 sai nguồn gốc |
| `feed`, `discover`, `gated`, `hybrid`, top 10; không lọc, chỉ CN, chỉ KR | như trên |
| `top_k=999`, `n=999` | bị từ chối (422) |
| Không có `user_id` lẫn `picked_ids` | bị từ chối (400) |

Mỗi lần gọi `/recommend` sau khi đã nạp mất cỡ vài chục mili giây trở xuống trên máy chạy thử (một người gọi, không phải phép đo tải); tiến trình API chiếm khoảng 0,9 GB bộ nhớ.

Giao diện Streamlit chạy bằng `streamlit.testing.AppTest` (không mở trình duyệt): khởi động, chọn bìa, lọc chỉ manhua, chuyển sang người đọc mẫu và đổi engine đều không lỗi. Gợi ý top 30 cho 5 người đọc mẫu trên 4 engine (`auto`, `feed`, `discover`, `gated`) không có truyện 18+. Chưa kiểm bằng mắt trên trình duyệt, và chưa thử `docker build` hay cài trên máy sạch.

## 6. Đạo đức và tuân thủ

- **Điều khoản AniList.** Theo rà soát của nhóm (mã B6 trong `hien-trang-du-an.html`, dựa trên một bản mirror của điều khoản), điều khoản cấm thu thập hàng loạt và tích trữ, đồng thời nới tay với dự án thuần giáo dục. Nới tay không phải là cho phép: nhóm **chưa xin phép**. Việc phải làm: gửi email (Phụ lục A), lưu câu trả lời, không crawl thêm.
- **Quyền riêng tư.** Băm kèm salt là *giả danh hoá*, không phải ẩn danh: ai có salt và danh sách tên thì khôi phục được liên kết, và một danh sách đọc đủ dài có thể tự nó nhận ra người. `data/raw/anilist/` còn giữ `usernames.json` (tên thô) và `salt.txt`: không gửi thư mục này cho ai; nên xoá hoặc chuyển hai file ra nơi riêng khi không còn crawl.
- **Không phát tán dữ liệu.** `data/` không nằm trong git; `docker-compose` chỉ gắn `data/processed` ở chế độ chỉ đọc. Lưu ý thư mục này vẫn chứa dữ liệu tương tác đã giả danh.
- **Ảnh bìa.** Tải từ máy chủ AniList; bản quyền thuộc tác giả và nhà phát hành. Dùng cho đồ án học tập, phi thương mại.
- **Goodreads.** Chỉ dùng cho mục đích học thuật, không phát hành lại, không thương mại. Trích dẫn:
  - M. Wan, J. McAuley. *Item Recommendation on Monotonic Behavior Chains.* RecSys 2018.
  - M. Wan, R. Misra, N. Nakashole, J. McAuley. *Fine-Grained Spoiler Detection from Large-Scale Review Corpora.* ACL 2019.
- **Công bằng giữa các nguồn gốc.** Manhua thưa dữ liệu nhất và dễ bị mô hình thiên về phổ biến dìm xuống. Bộ lọc nguồn gốc cho người đọc chủ động chọn, không giải quyết thiên lệch của mô hình.

## 7. Hạn chế của dữ liệu

| Hạn chế | Số đo [A] | Hệ quả |
|---|---|---|
| Dòng train thiếu cả `created_at` lẫn `updated_at`, mang ngày 1970 (D5) | 148.176 dòng, 9,7% train | Luôn rơi vào train; làm sai đặc trưng thời gian của các dòng đó |
| Trạng thái, tiến độ, điểm là giá trị **lúc crawl** (M7) | 208.051 dòng train (13,7%) có `updated_at` sau mốc cắt | Trọng số tin cậy và đặc trưng hành vi của các dòng này chứa thông tin tương lai; L1/L2 chưa giải quyết phần này |
| Metadata truyện lấy lúc crawl | `chapters`, `volumes`, `end_year`, `pub_status` | `pace` và đặc trưng thời điểm biết trạng thái xuất bản sau mốc cắt |
| Lệch giữa train và test | `CURRENT` là 60,8% train, 82,4% test; KR 34,3% so 48,7% | Test đo "sắp bắt đầu đọc gì", không đo "sẽ thích gì" |
| Truyện 18+ (D6) | 6.688 / 34.608 truyện (19,3%); 13,6% dòng test | Demo lọc khi gợi ý, còn đánh giá offline vẫn tính cả các truyện này, nên số offline không phải số của đúng danh sách demo hiển thị |
| Bộ lọc 18+ chỉ dựa vào cờ `isAdult` | 2.574 truyện thể loại Ecchi không gắn cờ | Vẫn có thể hiện bìa gợi cảm |
| Manhua thưa | 2.429 truyện (7,0% danh mục), 6,3% lượt train | Không kết luận được về người đọc thuần manhua; ngưỡng ≥ 8% đã chốt trước là **không đạt** |
| Thiếu ảnh bìa trong mặt `art` | chỉ 20.000 truyện (57,8%) được rút đặc trưng | Truyện còn lại không có mặt `art` |
| Thiếu metadata | 8.815 truyện không có số chương; 961 không có người vẽ | `pace` và `creator` yếu ở nhóm này |
| Lấy mẫu từ hoạt động công khai trên truyện phổ biến | | Người đọc tích cực, không đại diện người đọc nói chung |
| Chỉ đánh giá offline | | Không biết người dùng thật có thấy gợi ý và lời giải thích hữu ích không |
| Ảnh bìa không phải nét vẽ trang trong | | Mặt `art` đo phong cách bìa. Phép kiểm cùng hoạ sĩ cao hơn ngẫu nhiên khoảng 11,8 lần về tỉ số nhưng độ chính xác tuyệt đối chỉ 0,33% [C], và có thể do nguồn gốc, định dạng, thời kỳ (M10) |

## 8. Hướng phát triển (chưa chạy)

**Ablation bỏ từng mặt.** `train_embedding.py --facet-ablation` hiện chỉ cộng dồn theo một thứ tự, nên đóng góp của mỗi mặt phụ thuộc vị trí của nó. Cần thêm hai cấu hình: bỏ từng mặt một, và thay một mặt bằng vector ngẫu nhiên cùng số chiều làm đối chứng; tối thiểu 3 seed ghép cặp. Hai cấu hình này **chưa có trong code**. Lệnh hiện chạy được (cộng dồn, nhiều giờ máy):

```bash
python scripts/train_embedding.py --out-dir data/processed_v3 --facet-ablation \
    --out-name facet_ablation_v3.json
```

Cho tới lúc đó chỉ trích riêng phép kiểm ghép cặp 5 seed của mặt `art` (t = 4,10, `research-notes.md` mục 10), kèm ghi chú rằng nó được đo trước khi sửa M2 và L1/L2; không trích "gấp 3 lần" hay "+104%".

**Nét vẽ bằng encoder học sẵn.** So CLIP hoặc DINOv2 trên ảnh bìa với 15 thống kê thủ công và với vector ngẫu nhiên; đo truy hồi cùng hoạ sĩ trong từng tầng nguồn gốc, định dạng, năm, và so với truy hồi chỉ bằng metadata (M10).

## Phụ lục A. Thư xin phép AniList (người dùng tự gửi)

Địa chỉ nhận: lấy từ trang điều khoản hoặc kênh liên hệ chính thức của AniList. Điền các chỗ trong ngoặc vuông trước khi gửi và lưu lại cả thư đi lẫn thư trả lời.

> **Subject:** Permission request: academic use of AniList API data for a course project
>
> Hello AniList team,
>
> We are students at [university name] working on a non-commercial course project (IT4613, Recommender Systems): a recommender for manga, manhwa and manhua.
>
> What we collected through the public GraphQL API: public manga lists of about [number] users (status, score, progress, dates) and metadata and cover images for the titles on those lists. We stayed within the rate limit. Usernames are replaced with salted hashes in the collected lists and processed data; the username list used for crawling and the salt are still kept privately on our machine and are not shared.
>
> We understand your terms restrict mass collection and storage of data, and we should have asked before collecting. We have stopped collecting new data while waiting for your answer.
>
> We would like to ask:
>
> 1. May we keep and use this data for the course project and its written report?
> 2. May the report and a classroom demo show titles and cover images served from your servers?
> 3. We do not redistribute the data. Are there other conditions you want us to follow, such as attribution wording or a date by which the data must be deleted?
>
> If the answer is no, we will delete the collected data.
>
> Thank you,
> [name, student email, supervisor name]

Trước khi gửi, kiểm lại hai điều thư đang khẳng định: đã ngừng crawl thật, và sẵn sàng xoá dữ liệu nếu bị từ chối.

## Phụ lục B. Việc cần người làm

- Gửi thư ở phụ lục A.
- Quyết định xoá hay chuyển `usernames.json`, `salt.txt` (xoá thì không crawl tiếp với cùng mã băm được).
- Quay video demo dự phòng.
