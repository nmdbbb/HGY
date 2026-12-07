# Phương pháp

Mục này mô tả đúng những gì code đang làm (`src/truyen_reco/models/two_tower.py`, `scripts/train_embedding.py`). Số kết quả nằm ở mục *Đánh giá*; mục này không tự công bố số của mô hình.

## 1. Bài toán và ký hiệu

Phản hồi ngầm: mỗi dòng train là một cặp (người đọc *u*, truyện *i*) có tín hiệu dương, kèm độ tin cậy *c* suy từ trạng thái đọc. Hệ xếp hạng toàn bộ danh mục (AniList: 34.608 truyện) cho mỗi người, không qua bước lấy ứng viên.

Mỗi truyện có vector nội dung *c_i* 220 chiều, nối bốn khối, mỗi khối chuẩn hoá L2 riêng: chủ đề (128), người sáng tác (64), nhịp truyện (13), nét vẽ bìa (15).

## 2. Kiến trúc hai tháp (chiều nhúng 64)

**Tháp truyện**

    v_i = m_i · e_i + P c_i

*e_i* là vector ID, *P* là phép chiếu tuyến tính của nội dung, *m_i* là mặt nạ bỏ ngẫu nhiên. Truyện không có dòng nào trong train bị tắt vector ID lúc suy luận (*m_i* = 0), nên điểm của nó chỉ đến từ nội dung.

**Tháp người đọc**

    h_u = trung bình của v_j trên tối đa 200 mục gần nhất trong lịch sử (trọng số đều)
    q_u = chuẩn_hoá( H h_u + m_u · e_u )

*H* khởi tạo là ma trận đơn vị. Người đọc mới không có *e_u*: hồ sơ chỉ dựng từ các truyện vừa chọn. Khi huấn luyện, mục đang được dự đoán bị trừ khỏi *h_u* để mô hình không đọc được đáp án.

**Đầu thời điểm và cổng**

    b_i = w · t_i                       t_i: 5 đặc trưng đã chuẩn hoá
    g_u = a · log(1 + n_u) + a0 + δ_u   n_u: độ dài lịch sử

*t_i* gồm log lượt đọc trong train, log lượt đọc 60 ngày trước mốc cắt, đang ra, tuổi tác phẩm, đã hoàn. Hai cờ trạng thái phát hành là trạng thái **lúc thu thập**, không phải tại mốc cắt. Người đọc mới nhận *g* không có *δ_u*.

**Bỏ ngẫu nhiên khi huấn luyện** (theo ý tưởng DropoutNet, Volkovs và cộng sự 2017): vector ID truyện ở phía ứng viên 20%, vector ID người đọc 20%, phần riêng *δ_u* của cổng 30%. Mục đích là buộc đường đi không có ID (truyện mới, người mới) được huấn luyện trực tiếp. Phần lịch sử *h_u* không bị bỏ ID.

## 3. Điểm và hàm mất mát

**Điểm** (lúc học và lúc phục vụ là cùng một công thức, T = 0,07):

    s(u, i) = ( ⟨q_u, chuẩn_hoá(v_i)⟩ + g_u · b_i ) / T

Mô hình không có đầu thời điểm thì bỏ số hạng *g_u · b_i*; mô hình không có cổng thì *g_u* = 1.

**Hàm mất mát:** softmax lấy mẫu, có trọng số tin cậy. Với mỗi dòng (u, i⁺) trong lô, tập mẫu âm *N* gồm các mục dương của cả lô (2.048) và 1.024 truyện rút đều; mẫu âm trùng *i⁺* bị chặn.

    ℓ(u, i⁺) = − log  exp(s(u,i⁺)) / [ exp(s(u,i⁺)) + Σ_{j∈N} exp(s(u,j) − log q_j) ]
    L = Σ c · ℓ / Σ c

*q_j* là xác suất truyện *j* xuất hiện làm ứng viên, trộn tần suất lượt đọc (phần trong lô) và phân phối đều. Đây là hiệu chỉnh logQ của Yi và cộng sự (2019), với **một điểm khác bài gốc**: chúng tôi chỉ trừ log q ở mẫu âm, còn bài gốc hiệu chỉnh cả mẫu dương. Chưa đo ảnh hưởng của khác biệt này.

Tối ưu: Adam, tốc độ học 5·10⁻³ giảm theo cosine, lô 2.048.

## 4. Bốn engine

| Engine | Đầu thời điểm | logQ | Cổng | Dùng cho |
|---|---|---|---|---|
| `feed` | có | có | không | gợi ý theo gu và độ phổ biến |
| `gated` | có | có | có | mỗi người một mức thích truyện phổ biến |
| `auto` (mặc định) | — | — | — | không phải mô hình riêng, xem dưới |
| `discover` | không | không | không | khám phá, truyện mới |

`auto` được thiết kế là bộ định tuyến: `feed` cho người chưa có lịch sử, `gated` cho người đã có. Luật này được chọn sau khi đã xem điểm trên test (lỗi M6) và dựa trên số đo trước khi sửa M2. Vì trọng số cũ của `feed`/`gated` kém đi sau khi sửa M2, demo **tạm cho `auto` đi hệ hai tầng** cho tới khi huấn luyện lại và chấm lại.

Khi thiếu tệp trọng số, API dùng hệ hai tầng cũ (ALS lấy ứng viên rồi xếp lại).

## 5. Lỗi đã tự soát

| Mã | Lỗi | Ảnh hưởng | Trạng thái |
|---|---|---|---|
| M2 | Phục vụ tính `cos/T + g·b`, huấn luyện tính `(cos + g·b)/T` | Số hạng độ phổ biến lúc phục vụ yếu đi khoảng 14 lần; mọi số `feed`, `gated`, `auto` cũ đo một hệ khác với hệ đã học | **Đã sửa** (838096e), có test. Với trọng số cũ, sửa xong thì `feed`/`gated` **kém đi** (mục *Đánh giá*); `feed`/`gated` chờ huấn luyện lại |
| M1 | log q bị trừ trước khi chia T | Hiệu chỉnh mạnh gấp khoảng 14 lần công thức dự định | **Đã sửa trong code** (fff011c), có test. **Trọng số đã lưu vẫn học bằng công thức cũ** cho tới khi huấn luyện lại |
| B1 | Chạy `--split taste --save` ghi đè trọng số của `temporal` | Có thể phục vụ nhầm mô hình | **Đã sửa** (fff011c): tệp taste có hậu tố `_taste` |
| L1 | Train không còn dòng DROPPED nên hai cột bỏ dở của khối nhịp là hằng số | Mặt `pace` không chứa tín hiệu bỏ dở như đã mô tả | Đặc trưng đã dựng lại (`data/processed_v3`); `discover` **chờ huấn luyện lại**, `feed`/`gated` vẫn dùng đặc trưng cũ |
| L2 | Khối nhịp chứa độ phổ biến lấy lúc thu thập | Thông tin sau mốc cắt lọt vào nội dung, kể cả của truyện mới; ảnh hưởng đến `discover` (xem mục 6) | Đặc trưng đã dựng lại; `discover` **chờ huấn luyện lại**, `feed`/`gated` vẫn dùng đặc trưng cũ |
| L3 | Nhánh `taste` so với ALS học trên tập chia khác; "60 ngày gần" đếm cả lượt sau mốc cắt | Số "+48% so ALS" không dùng được | **Đã sửa** (e1e13e2); chưa huấn luyện lại hai tháp ở nhánh này |
| M7 | Độ tin cậy và trạng thái dùng giá trị lúc thu thập | Một phần thông tin tương lai trong trọng số mẫu | Chưa sửa |
| M6 | Biến thể, cổng, luật định tuyến chọn sau khi xem test | Số có thể lạc quan | Không sửa được trong kỳ này; ghi là hạn chế |

Hệ quả cần nói rõ:

- Sửa M2 không "cải thiện" mô hình cũ. Giả thuyết, chưa kiểm chứng: M1 và M2 bù trừ nhau, vì trọng số cũ học với hiệu chỉnh logQ quá mạnh còn công thức phục vụ cũ lại thu nhỏ số hạng phổ biến. Kế hoạch: huấn luyện lại `feed`, `gated` (1 seed, 15 epoch) và `discover` (3 seed, 30 epoch) trên `data/processed_v3` với code đã sửa.

- Kết luận "logQ làm hỏng cold-start, là núm đánh đổi đầu–đuôi" (`docs/research-notes.md` mục 6) được đo với logQ mạnh gấp 14 lần. **Đã rút**; chưa biết nó còn đúng sau khi sửa M1 hay không.
- Các số về cổng và quét cổng đo trên thang trước khi sửa M2. **Đã rút**; chỉ dùng số chấm lại.
- `discover` không có đầu thời điểm và không dùng logQ, nên M1 và M2 không đụng tới nó. L2 thì có.

## 6. Baseline cho truyện mới

Lọc cộng tác thuần cho truyện chưa ai đọc điểm bằng 0 do cấu trúc, nên so với nó không chứng minh gì (M4). `scripts/baseline_new_item.py` dựng năm đối thủ xếp được truyện mới:

| Baseline | Điểm của truyện mới |
|---|---|
| Ngẫu nhiên | không có tín hiệu; trung bình 5 seed |
| Mới ra trước | năm bắt đầu phát hành |
| Cùng người sáng tác | số mục trong lịch sử có chung người viết hoặc người vẽ |
| Tag TF-IDF | cosine giữa trung bình TF-IDF (tag, thể loại) của lịch sử và của truyện |
| Hồi quy nội dung → ALS | ridge từ chủ đề, người sáng tác, nét vẽ sang vector truyện của ALS; λ chọn trên 20% truyện train giữ lại |

Không baseline nào dùng độ phổ biến lúc thu thập; vì vậy hồi quy bỏ khối nhịp. Hai rổ ứng viên được chấm: chỉ truyện không có trong train (rổ chính) và toàn danh mục. Điểm bằng nhau xếp ngẫu nhiên. Số của năm baseline: `ket-qua/baseline_new_item_anilist.json` (commit script 1e94cfa) và mục *Đánh giá*.

### Kết quả `discover` trên truyện mới

**Chờ huấn luyện lại.** `discover` sẽ được huấn luyện lại trên đặc trưng nhịp đã sạch (`data/processed_v3`, 30 epoch, seed 0, 1, 2) rồi chấm trên đúng rổ chính. Chỗ này để trống cho tới khi có số đó.

| Cấu hình | NDCG@10, rổ chỉ truyện mới |
|---|---|
| `discover` huấn luyện lại, trung bình 3 seed | *chờ huấn luyện lại* |

**Chẩn đoán thăm dò** (không thuộc các phép so đã chốt, không phải kết quả của hệ). Trọng số `discover` cũ học trên khối nhịp có độ phổ biến lúc thu thập (L2). Giữ nguyên trọng số, chỉ thay khối nhịp của 572 truyện mới, 3.331 người, rổ chỉ truyện mới:

| Khối nhịp của truyện mới | NDCG@10 |
|---|---|
| như đã lưu | 0,1864 |
| đặt bằng 0 | 0,0910 |
| bản sạch (`processed_v3`) | 0,0924 |

Tức khoảng một nửa điểm cũ dựa vào khối chứa thông tin rò rỉ, nên số 0,1864 không dùng để so với baseline. Phép thay này không tương đương huấn luyện lại, vì trọng số vẫn học trên đặc trưng cũ, và việc đặt bằng 0 bỏ luôn cả phần cấu trúc hợp lệ của khối nhịp. Nguồn: `ket-qua/chan_doan_pace_anilist.json`; tái lập bằng `scripts/baseline_new_item.py --pace-diag data/processed_v3/facets.npz`.

## 7. Giới hạn của mô hình

- Lời giải thích hiển thị cho người dùng là **hậu kiểm**: nó chỉ ra điểm giống giữa gợi ý và những gì đã đọc theo từng mặt, không phải phép tính mà hai tháp dùng để xếp hạng.
- Thêm truyện mới vào danh mục phải chiếu lại bảng vector; trọng số lưu sẵn không tự mở rộng.
- Mỗi trọng số đã lưu là một lượt huấn luyện (một seed).

## 8. Hướng phát triển

- **FacetRec:** tách điểm thành bốn phần theo bốn mặt cộng ID và độ phổ biến, để lời giải thích đi thẳng từ phép tính điểm. Chưa cài đặt, không có số nào.
- Bảng 2×2 logQ × đầu thời điểm sau khi sửa M1.
- Thử hiệu chỉnh logQ cả mẫu dương như bài gốc.
- Tập validation theo thời gian để chọn biến thể mà không nhìn test.

## Tài liệu tham khảo

- M. Volkovs, G. Yu, T. Poutanen. *DropoutNet: Addressing Cold Start in Recommender Systems.* NeurIPS 2017.
- X. Yi, J. Yang, L. Hong, D. Z. Cheng, L. Heldt, A. Kumthekar, Z. Zhao, L. Wei, E. Chi. *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations.* RecSys 2019.
