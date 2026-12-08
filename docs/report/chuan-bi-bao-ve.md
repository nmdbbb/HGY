# Chuẩn bị bảo vệ (thuyết trình 11/12)

Câu trả lời chỉ dùng số đã có trong `latex/chapters/ch4.tex` và `ket-qua/`. Chỗ nào không biết thì nói không biết.

## Ba câu phải thuộc

Mô hình phức tạp của chúng em thua phương pháp đơn giản, và chúng em đo được điều đó vì đặt đối thủ đủ mạnh.

Gom nhiều nguồn đơn giản rồi học cách xếp thì hơn từng nguồn, lặp lại trên hai bộ dữ liệu ở người đã có lịch sử.

Nội dung cần cho truyện mới; với truyện đã có người đọc thì hành vi đọc lấn át, còn nét vẽ bìa không giúp gì.

## Câu hỏi khó và cách trả lời

**Vậy bốn mặt nội dung, điểm mới của đề tài, rốt cuộc có ích không?**
Có ở truyện mới (tag và chủ đề rõ nhất), gần như không ở truyện cũ. Nét vẽ: khoảng 5% ở truyện mới trên Goodreads, bằng 0 ở truyện cũ. Đây là kết quả đo được, không phải điều chúng em mong đợi. Lưu ý khi bị hỏi sâu: bộ xếp hạng chỉ dùng ba mặt (không dùng nhịp truyện), và 2 trong 15 thống kê nét vẽ (tỉ lệ mực, mật độ cạnh) gần như hằng số do lấy ngưỡng theo phân vị của chính ảnh (Phụ lục A, lỗi A1, chưa sửa).

**Hệ nhiều nguồn là kỹ thuật cũ, đóng góp ở đâu?**
Không nhận là thuật toán mới. Đóng góp là quy trình đo: tiêu chí ghi trước, đối thủ đủ mạnh, đối chứng xáo trộn, hai bộ dữ liệu, và việc phát hiện rò rỉ qua phạm vi tải bìa.

**Các em chọn phương pháp sau khi đã xem test, sao tin được?**
Đúng, nên chúng em ghi là kết quả thăm dò. Tham số chọn trên validation cắt theo thời gian từ train; test của AniList được chấm hai lần cho hệ này (lần đầu có lỗi, cả hai tệp được giữ). Việc kết quả lặp lại trên Goodreads và ổn định qua 3 seed làm chúng em tin hướng đi, nhưng muốn xác nhận thì cần dữ liệu mới chưa ai xem.

**Bootstrap đo cái gì?**
Độ bất định theo người đọc, với mô hình đã cố định. Nó không đo độ bất định của việc huấn luyện, nên chúng em chạy thêm 3 seed cho hệ chính.

**Vì sao hai tháp thua EASE?**
Chưa kiểm được nguyên nhân. Điều quan sát được: sửa các lỗi huấn luyện làm nó tăng mạnh (AniList 0,089 lên 0,123; Goodreads 0,052 lên 0,086) nhưng không đủ. Văn liệu (Dacrema và cộng sự, 2019) cũng báo cáo hiện tượng tương tự.

**EASE chỉ học trên 6.000 truyện phổ biến nhất, thế truyện còn lại?**
Giới hạn do bộ nhớ (ma trận đặc). Truyện ngoài 6.000 vẫn vào được qua các nguồn khác.

**Độ phủ 7,4% chẳng phải rất tệ sao?**
Là cái giá của độ chính xác trên AniList. Núm λ điều chỉnh được: ở 0,2 độ phủ lên 10,6% và truyện ít người biết từ 12% lên 21%, tỉ lệ người có gợi ý trúng gần như giữ nguyên.

**54% người có gợi ý trúng nghĩa là doanh thu tăng bao nhiêu?**
Không biết. Đây là phép đo offline: đoán đúng việc người đọc đã làm. Muốn biết tác động phải thử nghiệm trực tuyến.

**Người mới chọn bìa thật có giống mô phỏng không?**
Chưa chắc. Mô phỏng dùng ba mục cũ nhất của mỗi người, không phải lựa chọn từ lưới bìa.

**Dữ liệu AniList có được phép dùng không?**
Chưa xin phép. Điều khoản nới cho dự án giáo dục nhưng nới không phải cho phép; tên người dùng được giả danh hoá, ảnh bìa không đưa vào kho mã.

**Tiêu chí nào không đạt?**
T7 (người mới hơn Item-KNN chỉ 16,5%, cần 20%). T4, T5 (tháp discover cho truyện mới). Với hai tháp còn thêm T3, T6, T7.

## Kịch bản demo (khoảng 3 phút)

Khởi động trước giờ trình bày: `PYTHONPATH=src .venv/bin/streamlit run frontend/app.py`. Lần nạp đầu mất vài giây; ảnh bìa cần mạng.

1. Người đọc mới: chọn ba bìa. Đọc một dòng lý do, nói đó là một trong nhiều tín hiệu.
2. Mở thẻ "Truyện mới, chưa ai đọc": giải thích vì sao tách làn.
3. Kéo "Ưu tiên truyện ít người biết" từ 0 lên 0,4: danh sách đổi ngay, không học lại.
4. Chuyển sang người đọc mẫu, chỉ giữ Manhua: vẫn đủ mười truyện.

Nếu mạng hỏng thì dùng các hình ở Chương 6 trong `data/processed_v3/ban-giao/bao-cao.pdf`.

Đừng bấm các lựa chọn "So sánh · hai tháp" trong lúc demo: trên máy này `data/processed` còn trọng số cũ, kết quả kém và không đại diện cho bản đã huấn luyện lại.
