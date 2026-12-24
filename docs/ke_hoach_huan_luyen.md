# Kế hoạch huấn luyện mô hình nhị phân trên BRFSS 2025

## 1. Cố định bài toán và dữ liệu

Từ 11 thông tin sức khỏe, mô hình ước tính điểm cho nhãn `diabetes_reported`. Nhãn 1 là người khai từng được chẩn đoán đái tháo đường. Nhãn 0 gồm người trả lời “không” và người khai tiền đái tháo đường. Đại lượng cần ước tính là trạng thái tự khai tại thời điểm khảo sát. Dự báo mắc mới trong tương lai sẽ cần dữ liệu theo dõi theo thời gian.

| Tập trong `data/processed/` | Tổng hồ sơ | Nhãn 1 | Vai trò |
|---|---:|---:|---|
| `train.csv` | 252.368 | 37.575 | Học tham số tiền xử lý và huấn luyện |
| `validation.csv` | 49.950 | 7.581 | So sánh mô hình, chọn ngưỡng |
| `test.csv` | 50.387 | 6.671 | Đánh giá một lần sau khi chốt cấu hình |

Giữ cách chia hiện tại theo bang/vùng lãnh thổ. Các lượt thử dùng cùng 11 cột và cùng tập dữ liệu. Các chỉ số chính tính trên hồ sơ khảo sát, không áp trọng số dân số. Kết quả pilot trên 95.889 hồ sơ được ghi riêng với đánh giá cuối trên test.

## 2. Chuẩn bị đầu vào

- Kiểm tra tên cột, số dòng, phân bố nhãn, mã hợp lệ và tỷ lệ thiếu trên train. Đầu vào chỉ gồm `_AGE80`, `BMI`, `SEXVAR`, `GENHLTH`, `BPHIGH6`, `TOLDHI3`, `EXERANY2`, `SMOKE100`, `CVDINFR4`, `CVDCRHD4`, `CVDSTRK3`. BMI đã có đơn vị kg/m².
- Với Logistic Regression và MLP, điền tuổi/BMI thiếu bằng trung vị của train và chuẩn hóa hai biến này. Các câu trả lời phân loại dùng one-hot, có nhóm riêng cho giá trị thiếu. Lưu bộ biến đổi và thứ tự cột cùng mô hình để demo xử lý đầu vào giống lúc huấn luyện.
- Với HistGradientBoosting, dùng trực tiếp giá trị thiếu và khai báo các biến phân loại. Áp dụng cùng cách hiểu mã khảo sát cho cả ba mô hình. Giữ tỷ lệ lớp gốc trên validation và test.

## 3. Chạy các thí nghiệm

| Thứ tự | Mô hình | Cấu hình xuất phát và mục đích |
|---|---|---|
| 0 | Mô hình mốc | Luôn chọn lớp 0 và xuất điểm bằng tỷ lệ lớp 1 của train. Dùng để thấy mức accuracy có thể đạt khi bỏ sót toàn bộ lớp 1. |
| 1 | Logistic Regression | L2, thử `C = 0.1, 1, 10`. Đây là mốc học máy đầu tiên, dễ tái lập và giải thích. |
| 2 | HistGradientBoosting | Bắt đầu với 100 vòng, learning rate 0,08 và 15 nút lá như pilot. Dùng để kiểm tra lợi ích của quan hệ phi tuyến trên dữ liệu bảng. |
| 3 | MLP | Hai tầng ẩn 64 và 32 nút, ReLU, dropout 0,2, một đầu ra nhị phân. Dùng Adam, learning rate 0,001, batch 512 và tối đa 50 epoch. Dừng sớm khi AP trên validation ngừng cải thiện trong 5 epoch, khôi phục checkpoint tốt nhất. |

Với mỗi mô hình học được, so sánh một cấu hình dùng trọng số lớp mặc định và một cấu hình cân bằng theo tần suất lớp trong train. Ghi cấu hình, seed, phiên bản thư viện, thời gian chạy, điểm từng hồ sơ và chỉ số validation. Dùng seed 2025 cho lượt chính. Chạy lại MLP với hai seed bổ sung để báo độ dao động và giữ quy tắc chọn trước, tránh chọn seed theo kết quả test.

## 4. Chọn mô hình và ngưỡng trên validation

1. Xếp hạng các cấu hình theo **Average Precision (AP)** của lớp 1. AP đo chất lượng xếp hạng trên toàn dải ngưỡng và có mốc tham chiếu là tỷ lệ dương tính. Ghi thêm ROC-AUC.
2. Với mỗi cấu hình, quét các ngưỡng trên validation. **Mốc thực nghiệm đề xuất** là recall lớp 1 ≥ 75%. Trong các ngưỡng đạt mốc, chọn ngưỡng có precision cao nhất. Khi bằng nhau, ưu tiên recall cao hơn. Mốc 75% là lựa chọn cho đồ án, cần ghi rõ khi báo cáo.
3. Chọn cấu hình có precision cao nhất tại ngưỡng đạt yêu cầu recall. Nếu bằng nhau, ưu tiên AP cao hơn, sau đó ưu tiên mô hình đơn giản hơn. Báo cả tỷ lệ hồ sơ bị gắn cờ và số cảnh báo sai trên 100 hồ sơ để thấy chi phí của ngưỡng.
4. Nếu demo cần hiển thị phần trăm, kiểm tra độ hiệu chỉnh bằng biểu đồ calibration và Brier score. Khi cần hiệu chỉnh, học bộ hiệu chỉnh từ điểm dự đoán ngoài mẫu trong train, rồi đánh giá lại cấu hình và ngưỡng trên validation. Nếu chưa xác minh được độ hiệu chỉnh, demo hiển thị điểm mô hình và ngưỡng.

## 5. Đánh giá cuối và bàn giao

Khóa bộ tiền xử lý, trọng số mô hình, phiên bản và ngưỡng đã chọn. Chạy cấu hình đã khóa trên test. Báo AP, ROC-AUC, recall, precision, specificity và ma trận nhầm lẫn với số hồ sơ từng ô. Ghi riêng số ca dương tính bị bỏ sót và số cảnh báo sai. Trình bày thêm recall theo nhóm tuổi và giới tính kèm số mẫu dương tính từng nhóm. Báo trung thực nếu recall trên test thấp hơn mục tiêu validation.

Bàn giao mã huấn luyện tái lập, bảng so sánh validation, báo cáo test và gói suy luận trong `models/` gồm bộ tiền xử lý, mô hình, danh sách cột, định nghĩa nhãn, ngưỡng và phiên bản. Kiểm tra một hồ sơ có giá trị thiếu đi từ đầu vào demo tới đầu ra của prediction agent và cho cùng điểm với pipeline đánh giá.

**Mốc triển khai đầu tiên:** huấn luyện Logistic Regression, xuất AP và bảng precision/recall theo ngưỡng trên validation. Sau đó dùng cùng bảng này để so sánh HistGradientBoosting và MLP.
