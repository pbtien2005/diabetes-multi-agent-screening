# Dữ liệu BRFSS 2021, 2023 và 2025

## Bộ dữ liệu đang dùng

Mô hình của demo dùng bộ `data/processed/brfss_v3`, tạo lại từ ba tệp gốc của CDC.

| Tập | Số dòng | Dương tính | Tỷ lệ dương |
|---|---:|---:|---:|
| Train | 850.996 | 118.472 | 13,92% |
| Validation | 182.344 | 25.373 | 13,91% |
| Test | 182.350 | 25.384 | 13,92% |

- **Chia tập.** 70/15/15 ngẫu nhiên theo người, giữ tỷ lệ năm, bang và nhãn. Không có người nào nằm ở hai tập.
- **Nhãn.** Dương khi `DIABETE4=1`, âm khi mã 3 hoặc 4. Loại mã 2, 7, 9 và bản ghi thiếu nhãn.
- **Biến.** 47 biến chung của ba năm. Mô hình dùng 19 biến theo schema `screening19.v1`.
- **Giá trị thiếu.** Mã không biết hoặc từ chối được chuyển thành null. Không điền thiếu trong tệp dữ liệu.

Dựng lại bằng `python -m experiments.build_dataset_v3 build`, kiểm tra bằng `python -m experiments.build_dataset_v3 check`.

## Bộ dữ liệu của phiên bản 12 biến

BRFSS khảo sát qua điện thoại ở người trưởng thành từ 18 tuổi tại Hoa Kỳ và các vùng tham gia. Các tệp công khai và bảng mã nằm tại CDC. Phân tích này dùng các tệp SAS Transport đã tải, với mã băm lưu trong manifest huấn luyện và kiểm tra dữ liệu. [BRFSS 2021](https://www.cdc.gov/brfss/annual_data/annual_2021.html), [BRFSS 2023](https://www.cdc.gov/brfss/annual_data/annual_2023.html), [BRFSS 2025](https://www.cdc.gov/brfss/annual_data/annual_2025.html).

Nhãn dương là trả lời từng được thông báo mắc đái tháo đường, mã `DIABETE4=1`. Nhãn âm gồm mã 3 và 4, trong đó mã 4 là tiền đái tháo đường hoặc đái tháo đường ranh giới. Loại mã 2, 7, 9 và bản ghi thiếu nhãn. Kết quả mô hình áp dụng cho nhãn tự khai tại thời điểm khảo sát. Cách thu thập này chịu ảnh hưởng của tiếp cận xét nghiệm, nhớ lại, khai báo và khác biệt giữa các năm.

| Tập | Năm | Số dòng | Dương tính | Bang hoặc vùng |
|---|---|---:|---:|---:|
| Train | 2021, 2023, 2025 | 818.419 | 116.261 | 36 |
| Validation phát triển đã dùng trước đây | 2025 | 49.950 | 7.581 | 7 |
| Test địa lý đã dùng trước đây | 2025 | 50.387 | 6.671 | 7 |

Các nhóm bang tách biệt. Ba năm đóng góp lần lượt 275.481, 290.570 và 252.368 dòng train. Nested CV tạo thêm các fold từ train theo bang. Mỗi fold giữ lại toàn bộ dữ liệu của bang khỏi fit và chỉ chấm dòng 2025. Validation và test là các mốc mô tả sau khi khóa cấu hình.

Bộ 22 biến đã được đối chiếu giữa ba năm. Bản demo trước dùng 12 biến sức khỏe theo schema `clinical12.v1`. Làm sạch theo mã từng câu, đổi `_BMI5` sang BMI kg/m² và mã 88 của số ngày sức khỏe kém thành 0. Giá trị thiếu là null. `_STATE`, `survey_year`, `source_row` và `split` là metadata phục vụ kiểm tra tách nhóm. Dùng tuổi và BMI cùng tối thiểu 10 câu hợp lệ khi tính điểm trên giao diện.

Chỉ số chính là thống kê chưa áp trọng số trên tập người trả lời đã chọn. Dùng thiết kế khảo sát và trọng số phù hợp nếu ước tính tỷ lệ dân số. Dữ liệu phù hợp cho thực nghiệm trên nhãn khảo sát và cần xác nhận ngoài mẫu trước khi áp dụng vào thực hành. [Hướng dẫn trọng số của CDC](https://www.cdc.gov/brfss/annual_data/2023/pdf/Complex-Sampling-Weights-and-Preparing-Module-Data-for-Analysis-2023-508.pdf).

Lượt tái tạo từ ba tệp XPT gốc đã so khớp từng dòng và SHA-256 của cả ba CSV. Script `python -m experiments.rebuild_brfss_study_data --run-id clean_rebuild_v2` dùng PyMuPDF 1.27.2.2 qua module kiểm tra codebook và ghi bản tái tạo vào thư mục mới. Kết quả lần chạy đã hoàn tất nằm trong `reports/brfss_study_data_rebuild.json`.
