# Mục Đánh giá

Nguồn số: `ket-qua/*.json`. Tiêu chí và giao thức: `tieu-chi-danh-gia.md` (đóng băng trước khi chấm). Chỉ số chính NDCG@10, giao thức A (cắt theo thời gian), chấm toàn bộ người. KTC là bootstrap ghép cặp theo người dùng, đã hiệu chỉnh Holm.

**Giới hạn đọc số:** test đã bị xem nhiều lần khi phát triển (M6), nên mọi số là thăm dò. Trọng số trong các bảng dưới là trọng số **cũ** (một lượt huấn luyện), chưa phải bản huấn luyện lại. `auto` ở đây là luật định tuyến của hai tháp (feed cho người chưa có lịch sử, gated cho người đã có).

## 1. AniList

| Phương pháp | all (7.510) | warm (5.518) | sparse_user (398) | new_user (893) |
|---|---|---|---|---|
| phổ biến | 0,0769 | 0,0523 | 0,0926 | 0,3167 |
| đang nổi 60 ngày | 0,0857 | 0,0666 | 0,0786 | 0,1959 |
| ALS | 0,1097 | 0,0942 | 0,1324 | 0,3167 |
| Item-KNN | 0,1077 | 0,0918 | 0,1261 | 0,3816 |
| Session-KNN L=2 | 0,0960 | 0,0775 | 0,1133 | 0,3415 |
| Session-KNN L=5 | 0,1068 | 0,0919 | 0,1205 | 0,3719 |
| Session-KNN L=10 | 0,1096 | 0,0957 | 0,1208 | 0,3719 |
| `feed` (sau sửa M2) | 0,0892 | 0,0682 | 0,1029 | 0,3561 |
| `gated` (sau sửa M2) | 0,0892 | 0,0683 | 0,1032 | 0,3536 |
| `auto` (sau sửa M2) | 0,0892 | 0,0683 | 0,1032 | 0,3561 |
| `feed` (trước sửa M2) | 0,1131 | 0,0992 | 0,1268 | 0,3771 |
| `gated` (trước sửa M2) | 0,1161 | 0,1024 | 0,1387 | 0,3533 |
| `auto` (trước sửa M2) | 0,1161 | 0,1024 | 0,1387 | 0,3771 |

## 2. Goodreads (đối chứng)

| Phương pháp | all (22.892) | warm (11.492) | sparse_user (7.471) | new_user (4.441) |
|---|---|---|---|---|
| phổ biến | 0,0443 | 0,0325 | 0,0444 | 0,1069 |
| đang nổi 60 ngày | 0,0798 | 0,0848 | 0,0730 | 0,0918 |
| ALS | 0,0710 | 0,0575 | 0,0890 | 0,1069 |
| Item-KNN | 0,0852 | 0,0774 | 0,1023 | 0,3471 |
| Session-KNN L=2 | 0,0934 | 0,0972 | 0,0987 | 0,3444 |
| Session-KNN L=5 | 0,1007 | 0,1074 | 0,1053 | 0,3519 |
| Session-KNN L=10 | 0,1017 | 0,1093 | 0,1055 | 0,3519 |
| `feed` (sau sửa M2) | 0,0514 | 0,0381 | 0,0542 | 0,1229 |
| `gated` (sau sửa M2) | 0,0510 | 0,0381 | 0,0546 | 0,1156 |
| `auto` (sau sửa M2) | 0,0515 | 0,0381 | 0,0546 | 0,1229 |
| `feed` (trước sửa M2) | 0,0620 | 0,0445 | 0,0774 | 0,2250 |
| `gated` (trước sửa M2) | 0,0561 | 0,0378 | 0,0707 | 0,1531 |
| `auto` (trước sửa M2) | 0,0565 | 0,0378 | 0,0707 | 0,2250 |

## 3. `auto` (sau sửa M2) so baseline, AniList

| auto so với | lát | hiệu NDCG@10 | KTC 95% | sau Holm |
|---|---|---|---|---|
| popularity | all | +0,0123 | [+0,0114; +0,0133] | hơn |
| als | all | −0,0204 | [−0,0237; −0,0171] | kém |
| itemknn | all | −0,0184 | [−0,0213; −0,0157] | kém |
| sessionknn10 | all | −0,0203 | [−0,0235; −0,0172] | kém |
| popularity | warm | +0,0159 | [+0,0147; +0,0172] | hơn |
| als | warm | −0,0260 | [−0,0303; −0,0216] | kém |
| itemknn | warm | −0,0235 | [−0,0271; −0,0200] | kém |
| sessionknn10 | warm | −0,0275 | [−0,0316; −0,0233] | kém |
| popularity | sparse_user | +0,0106 | [+0,0060; +0,0153] | hơn |
| als | sparse_user | −0,0292 | [−0,0465; −0,0123] | chưa khác biệt |
| itemknn | sparse_user | −0,0229 | [−0,0385; −0,0075] | chưa khác biệt |
| sessionknn10 | sparse_user | −0,0176 | [−0,0341; −0,0012] | chưa khác biệt |
| popularity | new_user | +0,0395 | [+0,0338; +0,0451] | hơn |
| als | new_user | +0,0395 | [+0,0338; +0,0451] | hơn |
| itemknn | new_user | −0,0254 | [−0,0445; −0,0072] | chưa khác biệt |
| sessionknn10 | new_user | −0,0158 | [−0,0351; +0,0027] | chưa khác biệt |

## 4. Phán quyết tiêu chí (trọng số cũ, sau sửa M2)

| Tiêu chí | AniList | Goodreads |
|---|---|---|
| T1/T3 `auto` không kém baseline mạnh nhất | không đạt (all, warm) | không đạt (all, warm) |
| T2 hơn ALS và Item-KNN | không đạt | không đạt |
| T6 người mới ≥ +20% so phổ biến | không đạt (+12,5%) | không đạt (+15,0%) |
| T7 người mới ≥ +20% so Item-KNN | không đạt (−6,7%) | không đạt (−64,6%) |
| T4, T5 truyện mới | **chờ huấn luyện lại** | xem mục 6 |

## 5. Tác động của việc sửa M2

Sửa M2 làm điểm giảm trên trọng số cũ:

| Bộ | Mô hình | lát | trước | sau | KTC 95% (sau − trước) |
|---|---|---|---|---|---|
| anilist | feed | all | 0,1131 | 0,0892 | [−0,0259; −0,0220] |
| anilist | gated | all | 0,1161 | 0,0892 | [−0,0291; −0,0247] |
| anilist | auto | all | 0,1161 | 0,0892 | [−0,0291; −0,0247] |
| anilist | feed | new_user | 0,3771 | 0,3561 | [−0,0365; −0,0055] |
| anilist | gated | new_user | 0,3533 | 0,3536 | [−0,0168; +0,0169] |
| anilist | auto | new_user | 0,3771 | 0,3561 | [−0,0365; −0,0055] |
| goodreads | feed | all | 0,0620 | 0,0514 | [−0,0122; −0,0091] |
| goodreads | gated | all | 0,0561 | 0,0510 | [−0,0068; −0,0032] |
| goodreads | auto | all | 0,0565 | 0,0515 | [−0,0068; −0,0032] |
| goodreads | feed | new_user | 0,2250 | 0,1229 | [−0,1111; −0,0934] |
| goodreads | gated | new_user | 0,1531 | 0,1156 | [−0,0457; −0,0294] |
| goodreads | auto | new_user | 0,2250 | 0,1229 | [−0,1111; −0,0934] |

`discover` không có đầu thời điểm và số của nó không đổi (kiểm chéo ghi trước, đạt).

**Giải thích (giả thuyết có bằng chứng, chưa kết luận):** lỗi M1 lúc huấn luyện và lỗi M2 lúc phục vụ bù trừ nhau. Chẩn đoán trên 300 người AniList (`ket-qua/anilist_chan_doan_m2.json`): sau khi sửa M2, số hạng phổ biến lớn hơn hẳn số hạng gu, top-10 trùng top phổ biến tăng từ khoảng 47% lên 83%. Chỉ huấn luyện lại với cả hai lỗi đã sửa mới tách được.

## 6. Truyện mới (rổ chỉ truyện không có trong train)

### AniList
> `discover` ở bảng này dùng mặt `pace` có độ phổ biến chụp lúc crawl (L2), baseline thì không. **Không được trích như kết quả.** Thay riêng khối `pace` bằng bản sạch (thăm dò) thì còn 0,0924, thấp hơn hồi quy nội dung → ALS.

3.331 người, 572 truyện mới.

| Phương pháp | NDCG@10 | discover trừ phương pháp này | KTC 95% |
|---|---|---|---|
| ngẫu nhiên | 0,0131 | +0,1733 | [+0,1648; +0,1817] |
| mới ra trước | 0,0190 | +0,1674 | [+0,1588; +0,1759] |
| cùng người sáng tác | 0,0711 | +0,1153 | [+0,1063; +0,1243] |
| tag TF-IDF | 0,0801 | +0,1063 | [+0,0984; +0,1143] |
| hồi quy nội dung -> ALS | 0,1146 | +0,0718 | [+0,0647; +0,0788] |
| discover | 0,1864 | — | — |
| discover, bỏ log_popularity | 0,0901 | — | — |
| discover, bỏ cả mặt pace | 0,0910 | — | — |

### Goodreads
> Cùng cảnh báo L2 về trọng số cũ.

8.791 người, 2,872 truyện mới.

| Phương pháp | NDCG@10 | discover trừ phương pháp này | KTC 95% |
|---|---|---|---|
| ngẫu nhiên | 0,0028 | +0,1162 | [+0,1112; +0,1213] |
| mới ra trước | 0,0022 | +0,1167 | [+0,1117; +0,1218] |
| cùng người sáng tác | 0,0647 | +0,0543 | [+0,0498; +0,0588] |
| tag TF-IDF | 0,1147 | +0,0042 | [−0,0006; +0,0090] |
| hồi quy nội dung -> ALS | 0,0743 | +0,0447 | [+0,0403; +0,0490] |
| discover | 0,1190 | — | — |
| discover, bỏ log_popularity | 0,0682 | — | — |
| discover, bỏ cả mặt pace | 0,0733 | — | — |

Trên Goodreads, hiệu so với tag TF-IDF có KTC chứa 0: **chưa khác biệt**.

Số 0,0173 trong tài liệu cũ không tái lập được (toàn danh mục, 3.331 người: 0,0128) và được rút.

## 7. Hệ hai tầng (sau sửa M3a), AniList

| Phép so | lát | đủ mặt | mốc | KTC 95% của hiệu |
|---|---|---|---|---|
| đủ mặt − popularity | all | 0,1074 | 0,0769 | [+0,0271; +0,0338] |
| đủ mặt − CF | all | 0,1074 | 0,1069 | [−0,0011; +0,0021] |
| đủ mặt − popularity | warm | 0,0956 | 0,0523 | [+0,0391; +0,0475] |
| đủ mặt − CF | warm | 0,0956 | 0,0942 | [−0,0007; +0,0034] |
| đủ mặt − popularity | sparse_user | 0,1235 | 0,0926 | [+0,0118; +0,0504] |
| đủ mặt − CF | sparse_user | 0,1235 | 0,1314 | [−0,0172; +0,0017] |
| đủ mặt − popularity | new_user | 0,3442 | 0,3167 | [+0,0138; +0,0412] |
| đủ mặt − CF | new_user | 0,3442 | 0,3107 | [+0,0205; +0,0465] |

Đủ mặt hơn phổ biến, nhưng so với chỉ CF thì chỉ rõ ở người mới. Đây là engine demo đang dùng cho `auto`.

## 8. Giao thức B (gu): rút "+48% so ALS"

ALS đối chứng cũ được học trên train của nhánh khác (L3). Học lại đúng train, ALS tăng từ 0,1605 lên 0,2185 (KTC của hiệu [0,0542; 0,0618], 8.084 người). Con số hai tháp ở nhánh này được đo trước khi sửa cách chấm (M2) nên không đem so. **Không trích "+48%".** So AniList với Goodreads ở giao thức B còn khác định nghĩa "thích" (L4).

## 9. Sau huấn luyện lại và hệ xếp hạng nhiều nguồn

Số hiện hành nằm ở `latex/chapters/ch4.tex`; bảng trong `latex/chapters/gen/` được sinh từ `ket-qua/*.json` bằng `scripts/make_report_tables.py`. Các mục 1–7 ở trên là bản ghi của đợt chấm trọng số cũ.
