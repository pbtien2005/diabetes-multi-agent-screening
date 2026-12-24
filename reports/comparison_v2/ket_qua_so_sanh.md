# So sánh CatBoost, tối ưu HGB và bổ sung đặc trưng

Đã hoàn thành 14 cấu hình. Ứng viên đứng đầu theo precision tại recall ≥ 75% là **catboost_d8_balanced_extended**. Precision validation đạt **32.94%**, thay đổi **+0.30 điểm phần trăm** so với HGB đã chọn ở vòng trước. AP đạt 0.4216, recall nhóm 18–44 tuổi đạt 27.08% trên 554 hồ sơ dương tính của nhóm này.

Bootstrap ghép cặp 5.000 lần trên dự đoán validation đã cố định cho khoảng phân vị 95% của thay đổi precision từ +0.08 đến +0.51 điểm phần trăm. Khoảng này chỉ phản ánh việc lấy mẫu lại hồ sơ với mô hình và ngưỡng cố định. Sai số do chọn mô hình và ngưỡng trên validation cần được đánh giá riêng.

## Giao thức so sánh

Hai họ mô hình được thử 6 cấu hình mỗi họ, cùng train 252.368 dòng và validation 49.950 dòng, cùng 11 đặc trưng. Mỗi họ có ba mức độ phức tạp và hai lựa chọn trọng số lớp. CatBoost dùng depth 4/6/8, 400 vòng, learning rate 0,05. HGB dùng max_leaf_nodes 15/63/255, 200 vòng, learning rate 0,05. Ngân sách bằng nhau về số cấu hình. Thời gian và số phép tính mỗi cấu hình khác nhau.

Ngưỡng được quét trên validation để tối đa precision với recall chung ≥ 75%. Chọn cấu hình bằng precision rồi AP. Seed là 2025. Thí nghiệm này dùng validation đã được khai thác ở vòng trước, nên kết quả là kết quả phát triển mô hình. Cần đánh giá ngoài mẫu độc lập để xác nhận cải thiện. Báo cáo test đã công bố ở vòng đầu được lưu nguyên trạng.

## Kết quả validation

| Cấu hình | Đặc trưng | AP | ROC-AUC | Precision | Recall chung | Recall 18–44 | Giây |
|---|---:|---:|---:|---:|---:|---:|---:|
| catboost_d8_balanced_extended | 16 | 0.4216 | 0.8151 | 32.94% | 75.00% | 27.08% | 75.8 |
| hgb_d6_balanced | 11 | 0.4191 | 0.8131 | 32.87% | 75.00% | 28.16% | 4.4 |
| catboost_d8_balanced | 11 | 0.4200 | 0.8141 | 32.77% | 75.02% | 28.16% | 65.3 |
| hgb_d6_balanced_extended | 16 | 0.4198 | 0.8142 | 32.73% | 75.02% | 27.98% | 3.2 |
| hgb_d4_balanced | 11 | 0.4182 | 0.8131 | 32.70% | 75.00% | 27.80% | 3.1 |
| catboost_d6_plain | 11 | 0.4203 | 0.8137 | 32.68% | 75.00% | 27.44% | 59.0 |
| catboost_d6_balanced | 11 | 0.4197 | 0.8140 | 32.68% | 75.00% | 28.16% | 8075.9 |
| catboost_d8_plain | 11 | 0.4191 | 0.8137 | 32.63% | 75.04% | 28.52% | 74.7 |
| hgb_d6_plain | 11 | 0.4197 | 0.8127 | 32.60% | 75.00% | 27.98% | 4.2 |
| hgb_d4_plain | 11 | 0.4189 | 0.8131 | 32.53% | 75.02% | 27.44% | 2.8 |
| catboost_d4_plain | 11 | 0.4197 | 0.8130 | 32.52% | 75.00% | 27.80% | 42.3 |
| catboost_d4_balanced | 11 | 0.4186 | 0.8132 | 32.46% | 75.03% | 27.62% | 44.3 |
| hgb_d8_plain | 11 | 0.4113 | 0.8092 | 32.45% | 75.02% | 30.14% | 7.5 |
| hgb_d8_balanced | 11 | 0.4146 | 0.8091 | 32.24% | 75.03% | 29.24% | 7.5 |

## Thử thêm đặc trưng

Ngưỡng kích hoạt lượt thử đặc trưng đặt trước là precision tốt nhất trên 11 cột ≤ 33%. Giữ nguyên cấu hình thắng của từng họ và thêm 5 cột để đo thay đổi.

| Cột | Cách hiểu và xử lý |
|---|---|
| SLEPTIM1 | Giờ ngủ trong 24 giờ, từ 1–24. Mã 77/99 thành thiếu. |
| PHYSHLTH | Ngày sức khỏe thể chất kém trong 30 ngày. Mã 88 thành 0 ngày, 77/99 thành thiếu. |
| MENTHLTH | Ngày sức khỏe tinh thần kém trong 30 ngày. Mã 88 thành 0 ngày, 77/99 thành thiếu. |
| DIFFWALK | Khó đi lại hoặc leo cầu thang, 1 có, 2 không. Mã 7/9 thành thiếu. |
| EDUCA | Trình độ học vấn từ mã 1–6 của CDC. Mã 9 thành thiếu. |

- hgb, thêm 5 đặc trưng với cùng cấu hình làm precision thay đổi -0.14 điểm phần trăm và recall người trẻ thay đổi -0.18 điểm phần trăm.
- catboost, thêm 5 đặc trưng với cùng cấu hình làm precision thay đổi +0.17 điểm phần trăm và recall người trẻ thay đổi -1.08 điểm phần trăm.

Các biến được đối chiếu codebook CDC và nối đúng thứ tự bản ghi với split gốc. CatBoost nhận biến phân loại dưới dạng chuỗi mã và nhóm thiếu riêng. Biến liên tục giữ NaN. HGB khai báo biến phân loại và hỗ trợ NaN. Mục tiêu vẫn là chẩn đoán tự khai. Khó đi lại và số ngày sức khỏe kém có thể phản ánh cả hậu quả sau chẩn đoán. Trình độ học vấn sử dụng mã khảo sát Hoa Kỳ và cần ánh xạ phù hợp nếu triển khai cho người dùng Việt Nam. [Codebook CDC](../../data/raw/codebook25_llcp-v2-508.html)

## Đánh giá và lựa chọn cho vòng tiếp theo

Mức tăng precision của ứng viên đứng đầu so với bản gốc là khoảng 0,30 điểm phần trăm. So với HGB tốt nhất cùng 11 đặc trưng, khoảng cách còn nhỏ hơn. Recall người trẻ của CatBoost mở rộng giảm so với CatBoost dùng 11 đặc trưng. Kết quả này cho thấy đổi mô hình và thêm nhóm biến vừa thử mới đem lại cải thiện hạn chế theo mục tiêu đã chọn.

Đề xuất tiếp tục dùng HGB làm mốc triển khai và dùng CatBoost mở rộng làm ứng viên nghiên cứu. Vòng tiếp theo nên tập trung vào phân tích hồ sơ trẻ bị bỏ sót và kiểm chứng nhóm đặc trưng khác theo ý nghĩa y khoa. Tối ưu và đánh giá theo nhóm cần thực hiện trên train/validation, kèm nguồn đánh giá độc lập để xác nhận kết quả.

Các số giây trong bảng là thời gian thực của từng lượt chạy, có thể gồm thời gian máy tạm ngưng hoặc chia sẻ tài nguyên. Có một lượt CatBoost ghi nhận khoảng 8.076 giây, khác biệt rõ so với các lượt khác. Bảng thời gian phục vụ nhật ký thực nghiệm. Đánh giá tốc độ cần đo lại trong điều kiện tài nguyên được kiểm soát.

## Phân tích nhóm trẻ

Ứng viên đứng đầu bỏ sót 404 và nhận ra 150 trong 554 hồ sơ dương tính nhóm 18–44 trên validation. Xem young_error_analysis.json để đối chiếu trung vị tuổi, BMI, giấc ngủ và số ngày sức khỏe kém giữa hai nhóm. Các chênh lệch quan sát cần được kiểm chứng bằng dữ liệu khác.

## Bàn giao và chạy lại

Mỗi cấu hình lưu mô hình, tham số, ngưỡng, điểm validation và thời gian trong models/comparison_v2. selected.json trỏ tới ứng viên thắng của vòng này. Các artifact gốc của vòng 1 tiếp tục phục vụ PredictionAgent mặc định. Ứng viên vòng 2 có lệnh suy luận riêng để kiểm tra và tích hợp sau đánh giá.

```powershell
python -m pip install --target .ml_deps -r requirements-comparison.txt
python -m experiments.compare_models
python -m experiments.report_comparison
python -m experiments.compare_models --profile reports/comparison_v2/example_profile.json
```

Checkpoint được dùng lại khi mã băm script và dữ liệu khớp. verification.json ghi kiểm tra tải lại tất cả mô hình và ngưỡng. artifact_audit.json ghi kiểm tra đầu vào, mã và suy luận với hồ sơ thiếu BMI. Các điểm vẫn được công bố là uncalibrated_model_score.
