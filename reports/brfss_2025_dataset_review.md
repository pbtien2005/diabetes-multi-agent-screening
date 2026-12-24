# Kiểm tra dữ liệu BRFSS 2025

Ngày kiểm tra: 05/11/2026. Chỉ tải **một bộ dữ liệu**, BRFSS 2025, kèm codebook của cùng bộ dữ liệu.

## Tệp và nguồn

- Dữ liệu: `data/raw/LLCP2025XPT.zip` — 64.642.184 byte.
- Thành viên trong ZIP có tên `LLCP2025.XPT `, gồm một dấu cách cuối tên; script đọc trực tiếp trong ZIP nên không cần giải nén tệp khoảng 800 MB.
- Codebook gốc: `data/raw/codebook25_llcp-v2-508.zip`.
- Codebook HTML để mở đọc: `data/raw/codebook25_llcp-v2-508.html`.
- URL nguồn, thời điểm tải và SHA-256: `data/raw/brfss_2025_download_manifest.json`.
- Nguồn chính thức: https://www.cdc.gov/brfss/annual_data/annual_2025.html

Đã đọc đủ **356.158 bản ghi** và **283 biến trong tệp XPT tải về**. Đã kiểm tra CRC của cả hai ZIP. Tần suất của `DIABETE4`, `PREDIAB2` và `DIABTYPE` khớp hoàn toàn với codebook. Trang giới thiệu CDC ghi 284 biến; số 283 ở đây là số cột đọc trực tiếp trong tệp XPT hiện tải về, chưa xác định nguyên nhân chênh lệch.

## Nhãn chính có sẵn: DIABETE4

Câu hỏi về việc người tham gia đã từng được thông báo mắc đái tháo đường. Đây là trạng thái tự khai trong khảo sát, không phải kết quả xét nghiệm được nhóm thực hiện đề tài xác nhận.

| Mã gốc | Ý nghĩa câu trả lời | Số bản ghi |
|---|---|---:|
| 1 | Có khai báo được thông báo mắc đái tháo đường | 51.827 |
| 2 | Có, nhưng chỉ khi mang thai | 2.671 |
| 3 | Trả lời không tại câu hỏi DIABETE4 | 290.712 |
| 4 | Tiền đái tháo đường hoặc đái tháo đường ranh giới | 10.166 |
| 7 | Không biết / không chắc | 580 |
| 9 | Từ chối trả lời | 196 |
| Thiếu | Không có giá trị | 6 |

Không dùng mã 7, 9 hoặc giá trị thiếu làm nhãn âm tính. Trường hợp chỉ mắc khi mang thai cần tách riêng khỏi bài toán chính đang xét.

## Các mục tiêu ML có thể xây dựng

Các phương án dưới đây là quy tắc nhãn đề xuất, chưa phải dữ liệu đã tiền xử lý hoặc mô hình đã huấn luyện.

| Phương án | Nhãn dương / các lớp | Số mẫu trước xử lý đặc trưng |
|---|---|---:|
| Nhị phân trạng thái đái tháo đường đã khai báo | Dương: mã 1 (51.827); âm: mã 3 hoặc 4 (300.878) | 352.705 |
| Nhị phân gộp theo câu hỏi lõi | Dương: mã 1 hoặc 4 (61.993); âm: mã 3 (290.712) | 352.705 |
| Ba lớp theo câu hỏi lõi | 0: mã 3 (290.712); 1: mã 4 (10.166); 2: mã 1 (51.827) | 352.705 |

Nhóm âm tính của bài toán thứ nhất bao gồm tiền đái tháo đường. Các tên lớp cần phản ánh đúng quy tắc này, không đặt là "khỏe mạnh".

Điểm cần điều chỉnh so với đề xuất gộp nhãn ban đầu: **14.363** bản ghi có `DIABETE4=3` nhưng `PREDIAB2=1`. Vì vậy, dùng riêng `DIABETE4` không bao quát hết tiền đái tháo đường được khai báo ở các câu hỏi khác. Nếu chọn nhãn gộp, phải mô tả rõ đây là nhãn từ câu hỏi lõi, hoặc xây dựng thêm quy tắc kết hợp và đánh giá ảnh hưởng của độ bao phủ module.

Khuyến nghị sau kiểm tra: bắt đầu bằng bài toán nhị phân **trạng thái đái tháo đường đã khai báo** (`DIABETE4=1` so với `3/4`); giữ mục tiêu tiền đái tháo đường / ba lớp làm nhánh thực nghiệm riêng cần xử lý nhãn kỹ hơn.

## Nhãn bổ sung và giới hạn

- `PREDIAB2`: câu hỏi trực tiếp về tiền đái tháo đường ở module bổ sung. Có 18.612 câu trả lời có, nhưng 248.530 giá trị thiếu; thiếu có thể do không hỏi / không tham gia module, không được thay bằng "không".
- `DIABTYPE`: 1.717 người khai báo type 1 và 17.734 người khai báo type 2; tổng 19.451 mẫu có nhãn type cụ thể. Nhãn này không đạt yêu cầu trên 100.000 mẫu có nhãn cho bài toán phân biệt type, và được thu thập ở nhóm đã khai báo mắc bệnh.
- Dữ liệu đã kiểm tra không cung cấp nhãn theo dõi khởi phát bệnh sau 1/5/10 năm để huấn luyện nguy cơ tương lai trực tiếp.
- Độ chính xác, Recall, AUC và độ hiệu chuẩn chưa biết vì chưa huấn luyện, chọn mô hình và đánh giá.
- Khi chọn đặc trưng, phải loại nhãn, tuổi chẩn đoán và các câu hỏi về điều trị / theo dõi chỉ dành cho người mắc bệnh để tránh lộ nhãn qua nội dung hoặc cấu trúc thiếu dữ liệu.

## Tái lập

Chạy từ thư mục dự án:

```powershell
python experiments/inspect_brfss_2025.py
```

Kết quả đếm đầy đủ, bảng chéo nhãn và số giá trị null được lưu ở `reports/brfss_2025_audit.json`. Số null của đặc trưng chưa bao gồm các mã đặc biệt như không biết hoặc từ chối; vẫn cần đối chiếu từng biến với codebook trước khi huấn luyện.
