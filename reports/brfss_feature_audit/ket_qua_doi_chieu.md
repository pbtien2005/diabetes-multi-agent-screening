# Đối chiếu BRFSS 2021, 2023, 2025

Đã tải và đọc trực tiếp các tệp XPT của ba năm, đối chiếu câu hỏi trong codebook và đếm giá trị hợp lệ trên toàn bộ các hồ sơ có nhãn nhị phân dùng được. Các dữ liệu gộp và mô hình nhiều năm sẽ được tạo ở bước tiếp theo.

| Năm | Dòng thô trong XPT | Cột thực tế trong XPT | Hồ sơ dùng được nhãn nhị phân |
|---|---:|---:|---:|
| 2021 | 438,693 | 303 | 433,900 |
| 2023 | 433,323 | 350 | 429,086 |
| 2025 | 356,158 | 283 | 352,705 |

Số cột lấy từ tệp tải về tại lần kiểm tra này, có thể khác số công bố của phiên bản tài liệu. Giao tên biến của ba XPT là 180. Đây gồm cả các trường khảo sát, định danh, thiết kế và biến suy diễn. Danh sách X dùng cho học máy cần chọn theo ý nghĩa, độ phủ và nguy cơ tiết lộ nhãn.

## Kết luận đối với các mô hình hiện tại

- Cả 11 biến đầu vào gốc đều có ở ba năm, cùng tên và ý nghĩa câu hỏi tương đương. _BMI5 đều có hai chữ số thập phân ngầm, đổi thành BMI bằng chia 100.
- Trong bộ 27 biến từng thử, có 22 biến trùng tên ở cả ba năm và câu hỏi tương đương. CHECKUP1 năm 2021 có thêm phần giải thích về khám định kỳ. Khác biệt định dạng ký tự trong một số câu hỏi được xem riêng với khác biệt nội dung.
- SLEPTIM1 thiếu trong tệp 2021 và 2023. _FRUTSU1 và _VEGESU1 thiếu trong tệp 2023, và không tìm thấy các cột câu hỏi rau/quả để tính lại trong tệp này. Dùng nhóm 22 biến chung sẽ tránh thêm cột thiếu toàn năm cho ba trường này.
- _RFDRHV7 / _RFDRHV8 / _RFDRHV9 cùng mô tả uống nhiều với ngưỡng 14/7 theo giới. Công thức và các biến nguồn có thay đổi, gồm cách sử dụng giới tính/giới tính lúc sinh và thang biến lượng uống. Nên thử việc ánh xạ này trong một thí nghiệm riêng hoặc tính lại theo quy tắc nguồn đã được xác minh.
- BPMEDS năm 2021 hỏi đang dùng thuốc điều trị huyết áp. BPMEDS1 năm 2023/2025 thêm điều kiện thuốc kê đơn. Đây là thay đổi nội dung, cần ghi rõ nếu gộp thành một biến. Bộ 22 biến đề xuất để bắt đầu loại trường này.

## Ma trận 27 biến

| Biến theo 2025 | 2021 | 2023 | 2025 | Nhận xét |
|---|---|---|---|---|
| _AGE80 | _AGE80 | _AGE80 | _AGE80 | Cùng tên, câu hỏi tương đương |
| _BMI5 | _BMI5 | _BMI5 | _BMI5 | Cùng tên, câu hỏi tương đương |
| SEXVAR | SEXVAR | SEXVAR | SEXVAR | Cùng tên, câu hỏi tương đương |
| GENHLTH | GENHLTH | GENHLTH | GENHLTH | Cùng tên, câu hỏi tương đương |
| BPHIGH6 | BPHIGH6 | BPHIGH6 | BPHIGH6 | Cùng tên, câu hỏi tương đương |
| TOLDHI3 | TOLDHI3 | TOLDHI3 | TOLDHI3 | Cùng tên, câu hỏi tương đương |
| EXERANY2 | EXERANY2 | EXERANY2 | EXERANY2 | Cùng tên, câu hỏi tương đương |
| SMOKE100 | SMOKE100 | SMOKE100 | SMOKE100 | Cùng tên, câu hỏi tương đương |
| CVDINFR4 | CVDINFR4 | CVDINFR4 | CVDINFR4 | Cùng tên, câu hỏi tương đương |
| CVDCRHD4 | CVDCRHD4 | CVDCRHD4 | CVDCRHD4 | Cùng tên, câu hỏi tương đương |
| CVDSTRK3 | CVDSTRK3 | CVDSTRK3 | CVDSTRK3 | Cùng tên, câu hỏi tương đương |
| SLEPTIM1 | Thiếu trong tệp | Thiếu trong tệp | SLEPTIM1 | Cần xử lý riêng |
| PHYSHLTH | PHYSHLTH | PHYSHLTH | PHYSHLTH | Cùng tên, câu hỏi tương đương |
| MENTHLTH | MENTHLTH | MENTHLTH | MENTHLTH | Cùng tên, câu hỏi tương đương |
| DIFFWALK | DIFFWALK | DIFFWALK | DIFFWALK | Cùng tên, câu hỏi tương đương |
| EDUCA | EDUCA | EDUCA | EDUCA | Cùng tên, câu hỏi tương đương |
| _SMOKER3 | _SMOKER3 | _SMOKER3 | _SMOKER3 | Cùng tên, câu hỏi tương đương |
| _RFDRHV9 | _RFDRHV7 | _RFDRHV8 | _RFDRHV9 | Cùng ngưỡng >14 đơn vị/tuần ở nam, >7 ở nữ; công thức/biến nguồn thay đổi |
| _FRUTSU1 | _FRUTSU1 | Thiếu trong tệp | _FRUTSU1 | Cần xử lý riêng |
| _VEGESU1 | _VEGESU1 | Thiếu trong tệp | _VEGESU1 | Cần xử lý riêng |
| INCOME3 | INCOME3 | INCOME3 | INCOME3 | Cùng tên, câu hỏi tương đương |
| EMPLOY1 | EMPLOY1 | EMPLOY1 | EMPLOY1 | Cùng tên, câu hỏi tương đương |
| MARITAL | MARITAL | MARITAL | MARITAL | Cùng tên, câu hỏi tương đương |
| CHCKDNY2 | CHCKDNY2 | CHCKDNY2 | CHCKDNY2 | Cùng tên, câu hỏi tương đương |
| CHECKUP1 | CHECKUP1 | CHECKUP1 | CHECKUP1 | Cùng tên, câu hỏi tương đương |
| MEDCOST1 | MEDCOST1 | MEDCOST1 | MEDCOST1 | Cùng tên, câu hỏi tương đương |
| BPMEDS1 | BPMEDS | BPMEDS1 | BPMEDS1 | 2021 hỏi thuốc nói chung; 2023/2025 hỏi thuốc kê đơn |

## Kiểm tra nhãn

DIABETE4 có cùng cấu trúc câu hỏi và mã ở cả ba codebook. Mã 1 là có đái tháo đường, 2 là chỉ khi mang thai, 3 là không, 4 là tiền đái tháo đường/ranh giới, 7 không biết, 9 từ chối và thiếu. Quy tắc nhị phân hiện tại giữ mã 1/3/4. Tổng ba năm có 1,215,691 hồ sơ hợp lệ theo nhãn, trước giới hạn các bang train và trước chia tập.

## Độ phủ trên hồ sơ nhãn hợp lệ

Tỷ lệ hợp lệ đã loại các mã không biết/từ chối theo quy tắc từng biến. PHYSHLTH/MENTHLTH mã 88 được tính hợp lệ vì biểu thị 0 ngày. INCOME3 mã 7/9 và EMPLOY1 mã 7 được tính hợp lệ vì mang ý nghĩa trả lời thực. Hợp lệ thấp vẫn cần xử lý missing và kiểm tra sự thay đổi theo bang.

| Biến | 2021 hợp lệ | 2023 hợp lệ | 2025 hợp lệ |
|---|---:|---:|---:|
| _AGE80 | 100.00% | 100.00% | 100.00% |
| _BMI5 | 89.41% | 90.73% | 90.94% |
| SEXVAR | 100.00% | 100.00% | 100.00% |
| GENHLTH | 99.75% | 99.72% | 99.74% |
| BPHIGH6 | 99.62% | 99.60% | 98.84% |
| TOLDHI3 | 85.51% | 87.38% | 87.49% |
| EXERANY2 | 99.81% | 99.72% | 99.73% |
| SMOKE100 | 94.46% | 94.82% | 94.34% |
| CVDINFR4 | 99.46% | 99.46% | 99.42% |
| CVDCRHD4 | 99.10% | 99.08% | 99.01% |
| CVDSTRK3 | 99.74% | 99.72% | 99.71% |
| PHYSHLTH | 97.86% | 97.53% | 97.68% |
| MENTHLTH | 98.22% | 98.15% | 98.20% |
| DIFFWALK | 95.51% | 95.91% | 95.54% |
| EDUCA | 99.47% | 99.49% | 99.42% |
| _SMOKER3 | 94.34% | 94.71% | 94.23% |
| INCOME3 | 78.53% | 80.06% | 80.10% |
| EMPLOY1 | 98.16% | 98.26% | 98.04% |
| MARITAL | 98.90% | 99.04% | 98.93% |
| CHCKDNY2 | 99.66% | 99.63% | 99.63% |
| CHECKUP1 | 98.69% | 98.69% | 98.91% |
| MEDCOST1 | 99.71% | 99.66% | 99.66% |

## Áp dụng cho lượt gộp

Lượt đối chứng dùng 11 biến gốc, lượt mở rộng dùng 22 biến chung. Giữ các lượt huấn luyện một năm và nhiều năm cùng bộ cột. common_schema.json lưu tên biến và quy tắc. Metadata năm/bang và mã nguồn dùng quản lý split và kiểm tra rò rỉ. Một biến thiếu hoàn toàn do năm không thu thập cần được xử lý như khác biệt thiết kế khảo sát.

Các nguồn chính thức gồm [2021](https://www.cdc.gov/brfss/annual_data/annual_2021.html), [2023](https://www.cdc.gov/brfss/annual_data/annual_2023.html), [2025](https://www.cdc.gov/brfss/annual_data/annual_2025.html). audit.json ghi mã băm các ZIP và toàn bộ tên cột. all_columns.csv chứa ma trận hiện diện mọi cột. codebook_evidence.json lưu câu hỏi và trích phần mã trả lời, coverage.csv lưu số giá trị hợp lệ và mã quan sát. Tái lập bằng python -m experiments.audit_brfss_features rồi python -m experiments.report_brfss_features.
