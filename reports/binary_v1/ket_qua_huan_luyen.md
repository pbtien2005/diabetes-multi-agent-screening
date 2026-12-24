# Kết quả huấn luyện nhị phân BRFSS 2025

## Thiết kế và dữ liệu

Đã huấn luyện 14 cấu hình gồm 6 Logistic Regression, 2 HistGradientBoosting và 6 MLP. MLP dùng 64 và 32 nút ẩn, ReLU, dropout 0,2, Adam, batch 512, tối đa 50 epoch, dừng sớm theo AP validation với patience 5. Seed 2025 là lượt chính để chọn mô hình. Seed 2026 và 2027 chỉ đo độ dao động.

Train có 252.368 hồ sơ, validation có 49.950 hồ sơ, test có 50.387 hồ sơ. Các bang/vùng lãnh thổ giữa ba tập tách biệt. Dữ liệu gồm 11 đặc trưng và nhãn tự khai từng được chẩn đoán đái tháo đường. Nhãn 0 gồm người trả lời không và người khai tiền đái tháo đường. Thống kê dưới đây tính trên hồ sơ, không dùng trọng số suy rộng dân số. Các biến sức khỏe tổng quát và tiền sử bệnh có thể phản ánh cả tình trạng sau chẩn đoán. Cần thu thập dữ liệu theo dõi trước chẩn đoán nếu muốn nghiên cứu mắc mới.

Các câu trả lời mã hóa được xử lý theo codebook CDC. Logistic Regression và MLP dùng trung vị train cho tuổi/BMI, chuẩn hóa hai biến đó và one-hot các biến phân loại với nhóm thiếu riêng. HistGradientBoosting hỗ trợ giá trị thiếu trực tiếp. Tất cả tham số tiền xử lý được học từ train. Xem nguồn [CDC BRFSS 2025](https://www.cdc.gov/brfss/annual_data/annual_2025.html).

## So sánh trên validation

Quét chính xác các điểm số dự đoán để chọn ngưỡng có precision cao nhất với recall ≥ 75%. Nếu precision bằng nhau, ưu tiên recall cao hơn. So sánh các ứng viên bằng precision tại ngưỡng đó, rồi AP và độ đơn giản. Mốc recall 75% là tiêu chí thực nghiệm đã đặt cho đồ án.

| Cấu hình | AP | ROC-AUC | Recall | Precision | Ngưỡng | Được chọn mô hình |
|---|---:|---:|---:|---:|---:|---|
| Luôn chọn lớp 0 | 0.1518 | 0.5000 | 0.0% | 0.0% | 0.5000 | Mốc |
| mlp_balanced_s2025 | 0.4186 | 0.8139 | 75.0% | 32.6% | 0.558177 | Ứng viên |
| hgb_plain | 0.4185 | 0.8130 | 75.0% | 32.4% | 0.168090 | Ứng viên |
| mlp_plain_s2026 | 0.4184 | 0.8138 | 75.0% | 32.6% | 0.172914 | Đo dao động seed |
| mlp_plain_s2025 | 0.4179 | 0.8135 | 75.0% | 32.6% | 0.164765 | Ứng viên |
| mlp_balanced_s2027 | 0.4176 | 0.8139 | 75.0% | 32.6% | 0.527509 | Đo dao động seed |
| mlp_balanced_s2026 | 0.4171 | 0.8136 | 75.0% | 32.6% | 0.530657 | Đo dao động seed |
| hgb_balanced | 0.4169 | 0.8128 | 75.0% | 32.6% | 0.541979 | Ứng viên |
| mlp_plain_s2027 | 0.4166 | 0.8127 | 75.0% | 32.5% | 0.157653 | Đo dao động seed |
| lr_plain_c10 | 0.3955 | 0.8056 | 75.0% | 31.9% | 0.151992 | Ứng viên |
| lr_plain_c1 | 0.3955 | 0.8056 | 75.0% | 31.9% | 0.151970 | Ứng viên |
| lr_plain_c0.1 | 0.3953 | 0.8056 | 75.0% | 31.9% | 0.152022 | Ứng viên |
| lr_balanced_c0.1 | 0.3939 | 0.8054 | 75.1% | 31.9% | 0.505606 | Ứng viên |
| lr_balanced_c10 | 0.3938 | 0.8054 | 75.0% | 31.9% | 0.505907 | Ứng viên |
| lr_balanced_c1 | 0.3938 | 0.8054 | 75.0% | 31.9% | 0.505829 | Ứng viên |

- MLP plain, AP trung bình 0.4176, độ lệch chuẩn mẫu 0.0010 qua ba seed 2025, 2026, 2027.
- MLP balanced, AP trung bình 0.4178, độ lệch chuẩn mẫu 0.0007 qua ba seed 2025, 2026, 2027.

## Mô hình đã khóa và kết quả test

Mô hình được chọn là **hgb_balanced**, ngưỡng **0.54197912**. Gói bộ tiền xử lý, trọng số và metadata được lưu tại models/binary_v1/selected. Mô hình và ngưỡng đã được khóa bằng validation trước khi chạy trên test. Các cấu hình còn lại được so sánh bằng validation.

| Chỉ số test | Giá trị |
|---|---:|
| Average Precision | 0.3776 |
| ROC-AUC | 0.8134 |
| Recall | 70.99% |
| Precision | 30.53% |
| Specificity | 75.34% |
| Accuracy | 74.77% |
| Tỷ lệ bị gắn cờ | 30.79% |
| Cảnh báo sai trên 100 hồ sơ | 21.39 |
| Brier score | 0.1707 |

Mô hình nhận ra 4,736 trong 6,671 hồ sơ dương tính và bỏ sót 1,935. Có 10,779 cảnh báo sai trong 43,716 hồ sơ âm tính. Recall test thấp hơn mốc 75% đặt trên validation. Tỷ lệ dương tính test là 13.24%. Mô hình luôn chọn lớp 0 đạt accuracy 86.76%, recall 0%.

| Nhãn khảo sát | Dự đoán 0 | Dự đoán 1 |
|---|---:|---:|
| 0 | 32937 | 10779 |
| 1 | 1935 | 4736 |

## Nhóm tuổi và giới tính

| Nhóm test | Hồ sơ | Dương tính | Nhận ra đúng | Recall |
|---|---:|---:|---:|---:|
| age_18_44 | 16829 | 589 | 135 | 22.9% |
| age_45_64 | 15557 | 2363 | 1681 | 71.1% |
| age_65_plus | 18001 | 3719 | 2920 | 78.5% |
| male | 24721 | 3412 | 2535 | 74.3% |
| female | 25666 | 3259 | 2201 | 67.5% |

Các nhóm có số dương tính khác nhau. Số liệu mô tả hiệu năng trên tập khảo sát hiện có. Việc chuyển sang đối tượng người dùng Việt Nam cần có đánh giá ngoài tập này.

## Điểm mô hình và suy luận

Điểm hiện tại được công bố là uncalibrated_model_score. Biểu đồ calibration và Brier score được lưu để kiểm tra độ phù hợp của điểm với tỷ lệ quan sát. Demo dùng điểm, ngưỡng và cờ sàng lọc. Đánh giá hiệu chỉnh xác suất riêng sẽ cần dữ liệu hiệu chỉnh ngoài mẫu từ train và quy trình lựa chọn mới.

Chạy từ thư mục dự án với môi trường trong requirements-ml.txt.

```powershell
python -m experiments.train_binary train
python -m experiments.train_binary evaluate
python -m experiments.verify_training
python -m src.prediction.predict --input experiments/example_profile.json
```

Lệnh train sử dụng checkpoint cấu hình đã hoàn thành khi manifest khớp. Lệnh evaluate đọc báo cáo đã lưu sau lần đánh giá thành công. Các mã băm dữ liệu và mô hình được ghi trong training_manifest.json và test_results.json.

Các tệp đi kèm gồm validation_comparison.csv, validation_results.json, test_predictions.csv, test_calibration.csv, test_evaluation.png và verification.json. Mỗi cấu hình lưu điểm validation, bảng ngưỡng, thời gian chạy và metadata trong thư mục mô hình riêng. MLP có thêm lịch sử epoch và checkpoint tốt nhất.
