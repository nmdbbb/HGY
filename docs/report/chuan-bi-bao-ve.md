# Chuẩn bị bảo vệ (thuyết trình 11/12)

Câu trả lời chỉ dùng số đã có trong báo cáo (`latex/chapters/`) và `ket-qua/`. Chỗ nào không biết thì nói không biết.

## Ba câu phải thuộc

Gom nhiều phương pháp đơn giản rồi học cách xếp thì hơn từng phương pháp, lặp lại trên hai bộ dữ liệu (AniList 0,158, hơn EASE 15%; Goodreads 0,141, hơn Session-KNN 39%).

"Hơn" ở đây là đoán đúng truyện người đọc sẽ thêm vào danh sách; nếu chỉ tính truyện được chấm từ 70 điểm thì EASE hơn (0,111 so với 0,099).

Nội dung cần cho truyện mới; với truyện đã có người đọc nó gần như không thêm gì, còn nét vẽ bìa không đóng góp đo được.

## Câu hỏi khó và cách trả lời

**Vậy nội dung, điểm nhấn của đề tài, rốt cuộc có ích không?**
Có ở truyện mới, nơi lọc cộng tác được 0 điểm: bỏ nhãn và chủ đề thì AniList rơi từ 0,106 còn 0,080, Goodreads từ 0,109 còn 0,068. Ở truyện đã có người đọc: AniList không khác, Goodreads thêm khoảng 1%. Ảnh bìa: trên Goodreads, bìa thật ngang bìa xáo ngẫu nhiên. Đây là kết quả đo được, không phải điều chúng em mong đợi. Bộ xếp hạng chỉ dùng ba khía cạnh nội dung, không dùng nhịp truyện.

**Gom nhiều nguồn là kỹ thuật cũ, đóng góp ở đâu?**
Không nhận là thuật toán mới. Đóng góp là bộ dữ liệu AniList đã thu, hệ gợi ý chạy được cho cả người mới và truyện mới, và cách đánh giá: chia theo mốc thời gian chung, đối thủ đơn giản nhưng mạnh, kiểm định ghép cặp, hai bộ dữ liệu, nhiều định nghĩa truyện đích.

**Gộp bảy nguồn là đủ rồi, cần gì học?**
Đã thử: gộp thứ hạng đối ứng (RRF) trên cùng bảy nguồn được 0,133 trên AniList và 0,092 trên Goodreads, thấp hơn cả phương pháp đơn tốt nhất (0,137 và 0,102). Tầng học đạt 0,158 và 0,141.

**Có phải điểm cao nhờ đoán tập tiếp theo của bộ đang đọc?**
Một phần, đo trên Goodreads: truyện cùng bộ là 15% truyện đích nhưng gần một nửa lượt trúng. Bỏ chúng đi, điểm còn 0,098 nhưng vẫn hơn Session-KNN (0,059). Chưa đo trên AniList.

**Vì sao đổi định nghĩa truyện đích thì kết luận đảo chiều?**
Mô hình được dạy đoán truyện được thêm vào danh sách và dùng nhiều nhất là lịch sử gần, xu hướng hiện tại. EASE thiên về bộ lâu năm đã nhiều người đọc xong. Điểm chấm lại được chụp lúc thu thập nên truyện mới đọc ít có điểm; chúng em chưa tách được ảnh hưởng này.

**Có rò rỉ thông tin tương lai không?**
Có hai chỗ chưa khử được: lọc phần lõi trước khi chia theo thời gian, và trạng thái đọc chụp lúc thu thập quyết định truyện nào được tính. Những chỗ sửa được (độ tin cậy, vector ALS, phạm vi tải bìa, ngày bị thiếu) đã sửa.

**Các em xem test trong lúc phát triển, sao tin được?**
Đúng, nên báo cáo ghi là kết quả thăm dò. Tham số của phương pháp đề xuất chọn trên validation cắt theo thời gian từ tập train. Muốn xác nhận thì cần dữ liệu mới chưa ai xem.

**Bootstrap đo cái gì?**
Độ bất định theo người đọc, với mô hình đã cố định. Nó không đo độ bất định của việc huấn luyện.

**Vì sao không so với SASRec hay mô hình chuỗi?**
Chưa chạy được trên cách chia chính; đây là một hạn chế đã ghi trong báo cáo.

**Vì sao hai tháp thua EASE?**
AniList 0,115 so với 0,137. Chưa kiểm được nguyên nhân. Cách giải thích khả dĩ: phải học biểu diễn cho hàng chục nghìn truyện, phần lớn rất ít lượt đọc. Văn liệu (Dacrema và cộng sự, 2019) cũng báo cáo hiện tượng tương tự.

**Tầng ứng viên có bỏ sót nhiều không?**
Có: 58% truyện đích không vào được tập ứng viên (validation AniList). Nhưng nếu xếp hoàn hảo phần đã lấy thì NDCG@10 đạt 0,76, nên dư địa ở khâu xếp thứ tự còn lớn hơn.

**EASE chỉ học trên 6.000 truyện phổ biến nhất, thế truyện còn lại?**
Giới hạn do bộ nhớ (ma trận đặc). Truyện ngoài 6.000 vẫn vào được qua các nguồn khác.

**Độ phủ 7,2% chẳng phải rất tệ sao?**
Là cái giá của độ chính xác trên AniList. Hệ số λ điều chỉnh được: ở 0,2 độ phủ lên 10,1% và truyện đuôi dài từ 15% lên 24%, tỉ lệ người có gợi ý trúng gần như giữ nguyên (54,5% so với 55,6%).

**56% người có gợi ý trúng nghĩa là doanh thu tăng bao nhiêu?**
Không biết. Đây là phép đo offline: đoán đúng việc người đọc đã làm. Muốn biết tác động phải thử nghiệm trực tuyến.

**Phục vụ có nhanh không?**
Khoảng 110 ms cho danh sách chính, chỉ dùng CPU, trên máy 8 nhân 8 GB. Đo tuần tự, chưa kiểm thử tải.

**Người mới chọn bìa thật có giống mô phỏng không?**
Chưa chắc. Mô phỏng dùng ba mục cũ nhất của mỗi người, không phải lựa chọn từ lưới bìa.

**Dữ liệu AniList có được phép dùng không?**
Chưa xin phép. Điều khoản nới cho dự án giáo dục nhưng nới không phải cho phép; tên người dùng được giả danh hoá, ảnh bìa không đưa vào kho mã.

## Kịch bản demo (khoảng 3 phút)

Khởi động trước giờ trình bày, **đủ hai biến môi trường** (thiếu thì demo chạy dữ liệu và mô hình cũ):

```bash
TRUYEN_RECO_ARTIFACTS=data/processed_v3/fix/ani_demo \
TRUYEN_RECO_RERANK=data/processed_v3/fix/v2_ani/model.pkl \
PYTHONPATH=src .venv/bin/streamlit run frontend/app.py
```

Lần nạp đầu mất vài giây; ảnh bìa cần mạng.

1. Người đọc mới: chọn ba bìa. Đọc một dòng lý do, nói đó là một trong nhiều tín hiệu.
2. Mở thẻ "Truyện mới, chưa ai đọc": giải thích vì sao tách nhánh.
3. Kéo "Ưu tiên truyện ít người biết" từ 0 lên 0,4: danh sách đổi ngay, không học lại.
4. Chuyển sang người đọc mẫu, chỉ giữ Manhua: vẫn đủ mười truyện.

Nếu mạng hỏng thì dùng các hình ở Chương 6 trong `data/processed_v3/ban-giao/bao-cao.pdf`.
