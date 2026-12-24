# Kết quả bổ sung đặc trưng với mục tiêu 80% / 40%

Ứng viên có precision cao nhất trong các cấu hình đạt recall 80% là **history27**, recall **80.85%**, precision **31.92%** trên validation. So với đối chứng 11 biến, precision thay đổi +1.33 điểm phần trăm. Còn thiếu 8.08 điểm precision để đạt mốc 40%. Cờ nghiệm thu đồng thời hai chỉ số là **False**.

## Thiết kế

Dùng HGB 200 vòng, 63 nút lá, learning rate 0,05, cân bằng lớp và trọng số bổ sung 1,5 cho hồ sơ dương tính 18–44 tuổi. Bốn nhóm biến lồng nhau dùng đúng cùng 252.368 hồ sơ train và 49.950 validation. Tạo dự đoán ngoài mẫu từ 5 fold theo bang trong train, học bộ hiệu chỉnh sigmoid và chọn ngưỡng recall 80% từ train ngoài mẫu. Fit lại mô hình trên toàn bộ train rồi áp dụng bộ hiệu chỉnh và ngưỡng cố định cho validation. Không loại các hồ sơ thiếu biến bổ sung.

| Nhóm biến | Số biến | Recall | Precision | Recall trẻ | Precision trẻ | Brier |
|---|---:|---:|---:|---:|---:|---:|
| base11 | 11 | 80.31% | 30.59% | 41.34% | 19.74% | 0.1063 |
| lifestyle20 | 20 | 80.39% | 31.06% | 41.70% | 20.52% | 0.1055 |
| social23 | 23 | 80.61% | 31.14% | 42.42% | 21.27% | 0.1053 |
| history27 | 27 | 80.85% | 31.92% | 43.86% | 21.99% | 0.1037 |

Số liệu trên validation đã qua nhiều vòng khai thác, phục vụ phát triển mô hình. Các trường bổ sung được đối chiếu codebook tại data/raw/codebook25_llcp-v2-508.html. Giữ số thứ tự bản ghi và xác minh nhãn để nối với split gốc. Mô hình đối chứng tái lập đúng recall, precision và Brier của vòng trước.

## Các nhóm được kiểm tra

- base11 gồm 11 biến gốc.
- lifestyle20 thêm giấc ngủ, ngày sức khỏe thể chất/tinh thần kém, khó đi lại, học vấn, tình trạng hút thuốc, uống rượu nhiều và lượng rau/quả trung bình ngày.
- social23 thêm thu nhập, việc làm, hôn nhân.
- history27 thêm tiền sử bệnh thận, khoảng thời gian từ lần khám định kỳ, chi phí cản trở khám bệnh và thuốc điều trị tăng huyết áp.

INCOME3 có mã 7/9 hợp lệ cho mức thu nhập, EMPLOY1 có mã 7 hợp lệ cho nghỉ hưu. Các biến này được làm sạch theo mã riêng của từng câu hỏi. Tổng rau/quả có hai chữ số thập phân ngầm và được chia 100. Lượng thiếu từng biến trên train/validation được ghi ở missingness.csv.

Nhóm history27 nghiên cứu thêm khả năng dự đoán trạng thái chẩn đoán tự khai. Khám định kỳ và tiền sử điều trị có thể phản ánh mức tiếp cận chăm sóc hoặc thông tin sau chẩn đoán. Suy luận về bệnh chưa phát hiện hoặc nguy cơ mắc mới cần bộ dữ liệu có thời điểm đo và nhãn phù hợp. Thu nhập và học vấn cần ánh xạ theo bối cảnh nếu triển khai ngoài Hoa Kỳ.

## Độ ổn định của ứng viên

Recall từng bang dao động 76.22%–84.60%, precision 26.88%–35.31%. Khoảng phân vị bootstrap theo cụm bang 95% là 78.50%–83.32% cho recall và 30.03%–34.08% cho precision. Có bảy bang và 5.000 lượt lấy mẫu. Khoảng này điều kiện theo mô hình cố định, chưa tính lựa chọn cấu hình.

Brier xác suất hằng dùng tỷ lệ dương tính train là 0.1287. Ứng viên đạt Brier 0.1037. Recall trẻ 43.86% cần được đọc cùng precision trẻ 21.99%. Các khoảng và điểm của từng bang được ghi trong các tệp CSV/JSON kèm báo cáo.

## Quyết định

Chỉ công bố đạt benchmark khi cả recall ≥80% và precision ≥40% cùng đạt, cùng ngưỡng và cùng tập đánh giá. Kết quả hiện tại cho thấy lợi ích của nhóm biến vừa thử nhưng vẫn còn khoảng cách cần giải quyết. Nếu tiếp tục mục tiêu 80%/40%, cần kiểm chứng tín hiệu bổ sung có giá trị dự báo cao hơn và chất lượng nhãn trước một vòng đánh giá độc lập. Việc đạt Brier tốt hơn đối chứng và tăng recall trẻ là hai kết quả riêng.

Tái lập bằng python -m experiments.expand_features rồi python -m experiments.report_feature_expansion. Mỗi thư mục mô hình lưu bundle.joblib gồm bộ phân loại, bộ hiệu chỉnh, danh sách cột và ngưỡng. validation_predictions.csv cho phép kiểm tra lại số liệu. benchmark_gate.json ghi trạng thái mục tiêu. Các tệp threshold/precision_at_80/recall_at_40 trong comparison.csv là phân tích ngưỡng tốt nhất trên validation; locked_threshold cùng các chỉ số chính sử dụng ngưỡng lấy từ train. Biểu đồ tại calibration.png.
