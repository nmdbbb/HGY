# Hệ gợi ý Truyện tranh — Manga · Manhwa · Manhua (IT4613)

Hệ gợi ý lai ghép cho truyện tranh châu Á, gợi ý theo **nét vẽ**, **nhịp truyện**, **chủ đề** và **người sáng tác**, có giải thích lý do và xử lý được người đọc mới.

Dữ liệu tự thu từ [AniList](https://anilist.co) — chọn nguồn này vì nó là nguồn duy nhất tách được manga / manhwa / manhua (`countryOfOrigin`), có tiến độ đọc theo chương, và tách riêng vai tác giả với hoạ sĩ. Lý do đầy đủ: [docs/data-sources.md](docs/data-sources.md).

## Chạy

```bash
pip install -e ".[dev,demo]"   # đã gồm torch; Linux không GPU nên cài torch bản CPU trước

# 1. Thu thập dữ liệu (resume được; lần đầy đủ ~6 tiếng, chạy qua đêm)
# Đang tạm dừng: không crawl thêm khi chưa có phản hồi xin phép từ AniList.
python scripts/crawl_anilist.py discover
python scripts/crawl_anilist.py users --target 10000 --weights "KR=0.35,CN=0.35,JP=0.30"
python scripts/crawl_anilist.py lists
python scripts/crawl_anilist.py media

# 2. Đặc trưng + ALS (gồm tải ảnh bìa và rút đặc trưng nét vẽ)
python scripts/train.py

# 3. Hai tháp: huấn luyện, đánh giá, lưu trọng số cho API
python scripts/train_embedding.py --epochs 30 --save              # mục tiêu "sắp đọc gì"
python scripts/train_embedding.py --split taste --epochs 15 --save  # mục tiêu "gu": lưu *_taste.pt, API không đọc

# 3b. Dựng lại riêng mặt `pace` (đưa lại lượt bỏ dở trước mốc cắt, đếm độ phổ
# biến trong train) vào một thư mục khác, không ghi đè dữ liệu gốc. Muốn mô hình
# dùng mặt mới thì phải huấn luyện lại trên chính thư mục đó.
python scripts/rebuild_pace.py --src data/processed --out data/processed_v3

# 4. Đánh giá sâu
python scripts/train_embedding.py --extra-variants --facet-ablation  # ablation
python scripts/diagnose_data.py && python scripts/analyze_deeper.py  # chẩn đoán
python scripts/measure_product.py                                    # bậc 4
python scripts/diagnose_country.py                                   # vì sao thiếu manhua
python scripts/diagnose_trend_gate.py                                # cổng độ phổ biến
python scripts/diagnose_country_threshold.py                         # ngưỡng "≥2 nước" có đúng không

# Chấm lại trọng số đã lưu mà KHÔNG huấn luyện lại (0,2 phút thay vì 44 phút).
# Dùng cho mọi thay đổi ở vế phục vụ: huấn luyện lại là đổi cả seed, làm phép
# so hết còn ghép cặp.
python scripts/eval_saved.py two_tower_feed.pt two_tower_gated.pt
python scripts/eval_saved.py two_tower_gated.pt --gate-sweep          # quét núm
python scripts/eval_saved.py two_tower_feed.pt two_tower_gated.pt \
       --route two_tower_feed.pt two_tower_gated.pt                   # engine auto

# Phép kiểm ghép cặp theo seed — bắt buộc khi chênh lệch cần kết luận nhỏ hơn
# nhiễu khởi tạo. Mọi biến thể chạy qua CÙNG danh sách seed, biến thể đầu làm mốc.
python scripts/train_embedding.py --epochs 15 --variants feed feed_gated --seeds 0 1 2 3

# 4b. Nhánh đối chứng Goodreads — CÙNG pipeline, chỉ đổi tầng đọc dữ liệu.
# Dùng để kiểm phương pháp có lặp lại trên bộ dữ liệu khác hay không, không
# phải để tìm bộ nào cho điểm cao hơn. Giấy phép học thuật + trích dẫn bắt
# buộc: xem docs/goodreads-arm.md.
JOBS=16 bash scripts/fetch_goodreads.sh                   # tải (resume được)
python scripts/scale_curve_goodreads.py                   # quy mô nào khớp AniList
python scripts/train.py --source goodreads --out-dir data/processed_gr        --cover-dir data/raw/covers_gr --sample-users 160000 --reuse-ingest
python scripts/diagnose_goodreads.py                      # so bản chất hai bộ
python scripts/train_embedding.py --out-dir data/processed_gr --facet-ablation
python scripts/diagnose_trend_gate.py --out-dir data/processed_gr   # cổng học gì trên bộ này

# Nghĩa vụ đã chốt trước: dự đoán nào BỊ BÁC BỎ ở quy mô khớp thì phải chạy lại
# đúng nó ở quy mô đầy đủ, để biết nó bị bác bỏ vì dữ liệu hay vì quy mô (P3 và
# P5, xem docs/goodreads-arm.md mục 7 và 9). Dùng lại parquet thô đã đọc nên
# không phải tải lại dữ liệu nguồn.
mkdir -p data/processed_gr_full
cp data/processed_gr/interactions.parquet data/processed_gr/media.parquet data/processed_gr_full/
python scripts/train.py --source goodreads --out-dir data/processed_gr_full --cover-dir data/raw/covers_gr --reuse-ingest
python scripts/train_embedding.py --out-dir data/processed_gr_full --epochs 15 --variants feed feed_gated --save --out-name embedding_temporal_p3p5.json
# --out-name là bắt buộc trên mọi lần chạy phụ: tên mặc định
# embedding_<split>.json bị GHI ĐÈ mỗi lần, nên chạy một tập biến thể khác
# trên cùng thư mục sẽ xoá kết quả cũ mà không báo gì. Script cũng ghi điểm
# kiểm tra sau MỖI biến thể, nên một lần chạy bị giết giữa chừng vẫn giữ
# được phần đã đánh giá xong (hơn bốn giờ cho hai biến thể ở quy mô này).

# 4c. Nhánh "hướng ban đầu" — CÙNG dữ liệu, đổi GIAO THỨC (đề xuất đồ án):
# dương = rating >= 4, k-core 10/5, chia 70/10/20 theo thời gian của TỪNG người,
# và tuỳ chọn gộp tập thành bộ truyện. Dùng để đối chiếu với mốc HGN và để biết
# phần nào của những con số thấp là tính chất của giao thức, không của mô hình.
# Xem docs/protocol-arm.md.
python scripts/build_series_map.py                  # bản đồ tác phẩm -> bộ
python scripts/prepare_protocol.py                  # dựng cả hai biến thể gộp/không
python scripts/run_protocol_baselines.py --dir data/processed_hgn_none
python scripts/run_protocol_baselines.py --dir data/processed_hgn_volume

# Chọn siêu tham số trên VAL rồi đọc test đúng một lần (mục 12 và 13 của
# docs/protocol-arm.md). Chạy cho CẢ HAI biến thể: con số để nộp là của bản
# gộp tập, vì đó là cấu hình đề xuất yêu cầu.
python scripts/tune_protocol.py --dir data/processed_hgn_none
python scripts/tune_protocol.py --dir data/processed_hgn_volume

# Hai phép đo trả lời "con số vừa chọn có nghĩa không", cả hai CHỈ nhìn val:
#  - tuning_noise.py: sai số của một con số val (±0,007) so với hiệu số ghép
#    cặp theo mẫu (±0,0001) — cho biết lưới phân giải được tới đâu, và cấu
#    hình val chọn có nằm trong một mảng bẹt hay không.
#  - diagnose_shrink.py: vì sao hạ trọng số cặp mỏng làm xấu đi. Nó cũng bác
#    bỏ lời giải thích đầu tiên của chính tôi (mục 14).
python scripts/tuning_noise.py --dir data/processed_hgn_volume
python scripts/diagnose_shrink.py --dir data/processed_hgn_none

# 4d. SO HAI HƯỚNG (docs/so-sanh-hai-huong.md). Con số thô của hai nhánh không
# so thẳng được vì năm thứ khác nhau cùng lúc, nên script này chạy đúng
# Item-KNN/Session-KNN của nhánh giao thức DƯỚI giao thức của nhánh dữ liệu —
# cùng train/test, cùng lát, cùng phép loại "đã đọc". Khác biệt giao thức bị
# triệt tiêu, thứ còn lại chỉ là họ mô hình.
python scripts/crossarm_knn.py --out-dir data/processed            # AniList
python scripts/crossarm_knn.py --out-dir data/processed_gr         # Goodreads khớp quy mô
python scripts/crossarm_knn.py --out-dir data/processed_gr_full --lengths 2 5 10

# `--sample-users 160000` không phải con số tròn cho đẹp: đó là mức ĐO ĐƯỢC để
# khớp AniList cả về số tương tác (0,96x) lẫn cỡ danh mục (0,99x) mà vẫn giữ
# nguyên hình dạng lịch sử riêng của Goodreads (mục 4 docs/goodreads-arm.md).
# `--reuse-ingest` dùng lại parquet đã đọc, và tự từ chối nếu tầng ingest đã
# sửa sau khi cache được ghi.

# 5. Demo
streamlit run frontend/app.py
uvicorn truyen_reco.api.main:app --reload   # hoặc API, xem /docs
```

Phương pháp trong báo cáo (41 đặc trưng, tổng ba mô hình) dựng theo trình tự
sau, chỉ CPU; riêng AniList mất khoảng một giờ. `F` là thư mục làm việc ngoài git.

```bash
export PYTHONPATH=src
F=data/processed_v3/fix
python scripts/build_clean_artifacts.py data/processed $F/ani --no-art
for w in 0.8 0.7 0.6; do
  python scripts/exp_rerank_tables.py --window $w --data $F/ani --out $F/exp_ani --ease-reg 800
done
python scripts/train_rerank_v2.py rank --config combo500 --tables $F/exp_ani --work $F/v2_ani
python scripts/train_rerank_v2.py test --data $F/ani --work $F/v2_ani --ease-reg 800

# demo dùng dữ liệu còn bìa (để hiện lưới bìa) và mô hình vừa học
python scripts/build_clean_artifacts.py data/processed $F/ani_demo
TRUYEN_RECO_ARTIFACTS=$F/ani_demo TRUYEN_RECO_RERANK=$F/v2_ani/model.pkl \
  streamlit run frontend/app.py
```

Trên Goodreads dùng `--ease-reg 200`, thêm `--max-pool 3000` ở bước dựng bảng.
Số gộp của báo cáo nằm ở `docs/report/ket-qua/`; `scripts/make_report_tables.py`
sinh các bảng từ đó, `scripts/eval_fusion_series.py` đo phần gộp không học và
truyện cùng bộ. Không có mô hình xếp hạng thì API rơi về hệ hai tầng cũ và ghi
`engine: "hybrid"` trong phản hồi. Mô hình hai tháp (`two_tower_*.pt`) chỉ dùng
để so sánh. Trên macOS, `lightgbm` cần `libomp` (`brew install libomp`).

## Thiết kế

Mỗi truyện được biểu diễn bằng **bốn vector tách riêng** thay vì một vector nối dài:

| Mặt | Nguồn |
|---|---|
| `art` — nét vẽ | 15 thống kê mực và tông rút từ ảnh bìa: độ dày nét, mật độ screentone, tỉ lệ mực, độ bão hoà |
| `pace` — nhịp truyện | Số chương, thời gian serialize, đã hoàn chưa, **tỉ lệ bỏ dở và bỏ ở chương nào** (hai cột bỏ dở chỉ có giá trị sau `rebuild_pace.py`) |
| `theme` — chủ đề | Tag cộng đồng có trọng số phần trăm, thể loại |
| `creator` — người sáng tác | Hai không gian riêng: người viết truyện và người vẽ |

Tách mặt vì ba lý do: phần **giải thích** cần biết hai truyện giống nhau *ở chỗ nào*; **trọng số từng mặt học riêng cho mỗi người đọc** (có người chọn theo nét vẽ, có người theo cốt); và truyện thiếu dữ liệu ở một mặt vẫn dùng được các mặt còn lại.

Ablation cộng dồn đã chạy trước đây cho thấy thêm mặt nào cũng không làm giảm điểm ở lát truyện mới, nhưng phụ thuộc thứ tự cộng và chưa có phép bỏ từng mặt hay đối chứng vector ngẫu nhiên, nên không dùng để xếp hạng đóng góp của các mặt. Chi tiết: [research-notes.md](docs/research-notes.md) mục 10.

**Hệ mặc định** gom ứng viên từ bảy nguồn đơn giản (ALS, láng giềng, láng giềng của các bộ đọc gần nhất, EASE, RP3beta, đang nổi, phổ biến) rồi dùng LambdaRank xếp lại; tham số chọn trên validation cắt theo thời gian. Truyện chưa ai đọc có làn riêng, xếp theo chủ đề và người sáng tác. Mô hình hai tháp là thiết kế đầu tiên, giữ lại để so sánh vì nó thua các phương pháp đơn giản mạnh.

| `engine` | Là gì |
|---|---|
| **`auto`** (mặc định) | `rerank` nếu đã huấn luyện, nếu chưa thì `hybrid` |
| `rerank` | hệ xếp hạng nhiều nguồn; tham số `discovery` (0–2) đẩy truyện ít người đọc lên |
| `feed`, `discover`, `gated` | ba biến thể hai tháp |
| `hybrid` | hệ hai tầng: ứng viên ALS rồi xếp lại theo bốn mặt |

NDCG@10, mọi người đọc (giao thức theo thời gian, thăm dò):

| | AniList | Goodreads |
|---|---|---|
| ALS | 0,110 | 0,071 |
| Đối thủ đơn lẻ tốt nhất | 0,137 | 0,102 |
| **Nhiều nguồn** | **0,150** | **0,137** |

Số đo hiện hành, khoảng tin cậy và nguồn của chúng: [docs/report/latex/chapters/ch4.tex](docs/report/latex/chapters/ch4.tex) và `docs/report/ket-qua/`. Các con số trong `docs/research-notes.md` được đo trước khi sửa công thức chấm lúc phục vụ (M2), chỉ nên đọc như nhật ký nghiên cứu.

**Người đọc mới** không phải chọn thể loại mà chọn vài ảnh bìa từ lưới trải đều các cụm nét vẽ — vài giây là dựng được hồ sơ về mặt nét vẽ, thứ mà "chọn 3 thể loại" không lấy được.

Một chỉ tiêu chốt trước đã bị **chính dữ liệu bác bỏ cả về giá trị lẫn về dấu**: "ít nhất 2 nước trong top-10". Người đọc thật chỉ đạt **1,94** nước trong 10 bộ gần nhất (29,6% chỉ đọc một nước), nên ngưỡng đó đòi hệ đa dạng *hơn* người nó phục vụ. Nó được thay bằng khoảng cách hiệu chỉnh theo Steck 2018. Chi tiết: [docs/success-criteria.md](docs/success-criteria.md).

Truyện gắn nhãn 18+ (`isAdult` của AniList) bị lọc ở lưới chọn bìa, ở gợi ý và ở tên truyện nêu trong lời giải thích. Lời giải thích nêu truyện trong lịch sử có nhiều người đọc chung nhất với truyện được gợi: một trong nhiều tín hiệu mô hình dùng, không phải toàn bộ phép tính.

## Dữ liệu, bản quyền, trích dẫn

- Dữ liệu tương tác và metadata thu từ AniList API; tên người dùng được băm trước khi lưu. `data/` không nằm trong git và không phát tán lại; riêng `data/raw/anilist/` chứa tên thô và salt, không gửi cho ai.
- Ảnh bìa tải từ máy chủ AniList, bản quyền thuộc tác giả và nhà phát hành; chỉ dùng cho đồ án học tập, phi thương mại.
- Bộ Goodreads (UCSD) chỉ dùng cho mục đích học thuật, không phát hành lại. Trích dẫn: M. Wan, J. McAuley, *Item Recommendation on Monotonic Behavior Chains*, RecSys 2018; M. Wan, R. Misra, N. Nakashole, J. McAuley, *Fine-Grained Spoiler Detection from Large-Scale Review Corpora*, ACL 2019.

## Tài liệu

- [SPEC.md](SPEC.md) — kiến trúc và cấu trúc repo
- [docs/data-sources.md](docs/data-sources.md) — so sánh nguồn dữ liệu, các bẫy xử lý, pipeline
- [docs/goodreads-arm.md](docs/goodreads-arm.md) — **nhánh đối chứng Goodreads**: phương pháp có lặp lại trên bộ dữ liệu khác không; bộ chuyển đổi dùng chung pipeline, bảng kiểm dữ liệu thật, và các dự đoán chốt trước khi chạy mô hình
- [docs/content-features.md](docs/content-features.md) — thiết kế đặc trưng nét vẽ, nhịp truyện, tác giả
- [docs/success-criteria.md](docs/success-criteria.md) — **ngưỡng đạt/không đạt, chốt trước khi có kết quả**, kèm việc phải làm nếu không đạt
- [docs/data-diagnosis.md](docs/data-diagnosis.md) — vì sao ablation phẳng: mổ xẻ bản chất dữ liệu (mục C–G)
- [docs/research-notes.md](docs/research-notes.md) — đối chiếu văn liệu + phân tích sâu: nét vẽ sau khi trừ nhiễu franchise, gu trôi chậm, ALS theo nhóm người đọc, DROPPED (mục 1–5); logQ và `pace` đổi dấu (6–7); **vì sao manhua bị dìm 6,3 lần** (8); cổng độ phổ biến theo người đọc, gồm cả chỗ tôi đọc sai phép đo (9); **mặt `art`: cùng một bộ số, phép kiểm độc lập và phép kiểm ghép cặp cho hai kết luận trái ngược** (10)
