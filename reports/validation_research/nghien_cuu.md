# Tăng precision và recall ở người trẻ trên BRFSS 2025

Trên 49.950 hồ sơ validation, trung bình điểm CatBoost 16 biến và MLP cân bằng tăng precision từ 32,94% lên 32,97% tại recall chung 75,00%. Cả hai nhận ra 5.686 ca dương tính. Tổ hợp giảm 14 cảnh báo sai. Mức chênh lệch này chưa đủ cơ sở thay mô hình demo.

| Cấu hình | AP | Precision | Recall chung | Nhận ra trong 554 ca dương tính 18–44 tuổi | Cảnh báo sai toàn tập |
|---|---:|---:|---:|---:|---:|
| HGB tối ưu, 11 biến | 0,4191 | 32,87% | 75,00% | 156 (28,16%) | 11.610 |
| CatBoost, 16 biến | 0,4216 | 32,94% | 75,00% | 150 (27,08%) | 11.576 |
| Trung bình CatBoost và MLP | 0,4227 | 32,97% | 75,00% | 152 (27,44%) | 11.562 |
| Trung bình HGB, MLP và Logistic Regression | 0,4160 | 32,59% | 75,00% | 156 (28,16%) | 11.759 |
| HGB, nhân đôi trọng số nhóm trẻ dương tính | 0,4130 | 32,50% | 75,00% | 250 (45,13%) | 11.811 |
| Trung bình CatBoost và HGB đã tăng trọng số | 0,4215 | 32,71% | 75,07% | 189 (34,12%) | 11.705 |

**Thí nghiệm trọng số.** Dùng cùng dữ liệu train, 11 biến và cấu hình HGB đã chọn ở vòng 2. Giữ chế độ cân bằng lớp và nhân thêm hệ số 2 vào trọng số các hồ sơ dương tính 18–44 tuổi khi fit. So với HGB gốc của phép so sánh, nhận ra thêm 94 hồ sơ trẻ, nhận ra ít hơn 94 hồ sơ từ 45 tuổi và có thêm 201 cảnh báo sai. Cả hai vẫn bỏ sót 1.895 hồ sơ toàn tập. Lợi ích nằm ở phân bố ca được phát hiện giữa các nhóm.

**Thí nghiệm phối hợp.** Dùng trung bình cộng điểm của các cấu hình cân bằng lớp đã lưu. Trọng số phối hợp bằng nhau. Lượt phối hợp CatBoost với HGB đã tăng trọng số là thăm dò sau khi xem năm cấu hình đầu. Điểm tổng hợp chỉ dùng để xếp hạng và đặt ngưỡng. Cơ sở thử phối hợp là nghiên cứu của [Caruana và cộng sự](https://www.cs.cornell.edu/~caruana/ctp/ct.papers/caruana.icml04.icdm06long.pdf).

**Độ ổn định của ngưỡng.** Kiểm tra thêm bằng cách chọn ngưỡng trên sáu bang validation và chấm trên bang thứ bảy, luân phiên đủ bảy bang. Gộp dự đoán của các bang được giữ ra ngoài, HGB thông thường có recall trẻ 27,98%, HGB tăng trọng số đạt 45,13%. Recall chung tương ứng 74,88% và 74,91%. Mốc 75% trên nơi chọn ngưỡng có thể giảm ở nơi áp dụng. Các checkpoint và lựa chọn mô hình trước đây đã dùng validation, nên thao tác này chỉ kiểm tra riêng sự chuyển giao ngưỡng. [Hướng dẫn chọn ngưỡng của scikit-learn](https://scikit-learn.org/stable/modules/classification_threshold.html)

**Hướng tiếp theo.** Giữ HGB 11 biến làm đối chứng và xác định trước mức tăng recall trẻ cần đạt cũng như số cảnh báo sai có thể chấp nhận. Trên các fold chia theo bang trong train, thử trọng số 1, 1,5 và 2, báo recall cho cả ba nhóm tuổi cùng precision và số cảnh báo sai. Chốt hệ số, ngưỡng và tiêu chí trước đánh giá độc lập. Nếu muốn tăng precision toàn hệ thống đáng kể, ưu tiên khảo sát đặc trưng có thể thu trước khi biết chẩn đoán, kiểm tra độ phủ và so sánh trên cùng tập hồ sơ. Hiệu chỉnh điểm thành xác suất là một mục tiêu riêng với xếp hạng. [Tài liệu calibration](https://scikit-learn.org/stable/modules/calibration.html)

Kết quả mang tính thăm dò trên validation đã dùng nhiều vòng. Chưa có đánh giá độc lập mới, và mô hình demo tiếp tục dùng bản đã bàn giao. Tái lập bằng `python -m experiments.research_validation` trong thư mục dự án. Số liệu đầy đủ ở [summary.csv](summary.csv) và [by_state.csv](by_state.csv).
