
**Chẩn đoán model dự đoán của agent tiểu đường**

Chạy trên model đang đăng ký `clinical12_nested_v1_selected`, CatBoost depth 6 với 12 biến.
AUC train OOF 0.8161 và validation 0.8211 gần nhau.
Ở recall 80%, precision OOF đạt 30,37%. Mục tiêu recall ≥80% và precision ≥40% nằm ngoài đường PR quan sát được của model này.

**1. So sánh train ngoài fold và validation**

| Tập | Số hồ sơ | Tỷ lệ nhãn 1 | ROC AUC | Average precision |
| --- | --- | --- | --- | --- |
| Train OOF 2025 | 252368 | 14.89% | 0.816113 | 0.421450 |
| Validation 2025 | 49950 | 15.18% | 0.821083 | 0.432727 |

Chênh lệch AUC train OOF trừ validation là -0.004970.
Điểm OOF được khôi phục từ ba checkpoint `final_inner*` của chính cấu hình `catboost_d6`.
Mỗi bang được chấm trong fold mà toàn bộ hồ sơ của bang đó ở cả ba năm đều được loại khỏi tập fit.
OOF phủ đúng 252.368 dòng train năm 2025. Model cuối được fit trên 818.419 dòng train của các năm 2021, 2023 và 2025.

Kết quả cho thấy năng lực tổng quát hóa trên hai phạm vi địa lý tương đương.
So sánh OOF với validation tự nó chưa đo được khoảng cách giữa điểm trong mẫu và ngoài mẫu.
Các kết quả này cùng thí nghiệm kích thước dữ liệu và mở rộng biến trước đó phù hợp với giả thuyết thông tin hiện tại hạn chế khả năng phân biệt, nhưng chưa chứng minh đã đạt trần thông tin tuyệt đối.
Cấu hình này từng được chọn trên chính OOF, vì vậy có thiên lệch lựa chọn. Nested outer 5-fold đã lưu cho họ CatBoost có AUC 0,8160 trên điểm hiệu chỉnh và cho kết quả tương tự.
Validation đã được dùng ở các thí nghiệm trước, nên đây là phân tích mô tả trên benchmark tái sử dụng.

**2. Đặc điểm dương tính giả ở ngưỡng 0,5150**

Ngưỡng áp dụng cho `raw_score`. Nhãn 1 là `DIABETE4=1`, nhãn 0 gồm mã 3 và 4.
Trên 49,950 hồ sơ validation có TP 6,093, FP 13,274, TN 29,095, FN 1,488.
Recall 80.37%, precision 31.46%, tỷ lệ gắn cờ 38.77%.
Ngưỡng đăng ký đầy đủ 0.5150067156527389 tạo cùng các quyết định trên validation.

| Đặc điểm | FP | TP | TN |
| --- | --- | --- | --- |
| Tuổi trung bình, 80 gộp tuổi ≥80 | 65.84 | 66.35 | 48.35 |
| BMI trung bình | 31.04 | 32.21 | 26.61 |
| Sức khỏe tự đánh giá, 1 tốt nhất – 5 kém nhất | 3.28 | 3.53 | 2.20 |
| Từng được báo tăng huyết áp | 75.84% | 82.81% | 18.64% |
| Từng được báo bệnh thận | 10.66% | 18.88% | 0.83% |
| Từng được báo cholesterol cao | 64.81% | 70.94% | 25.85% |

Các tỷ lệ bệnh sử tính trên người có câu trả lời hợp lệ cho từng biến.
Số mẫu có thông tin và tổng số mẫu được lưu ở `fp_profiles.csv` để kiểm tra ảnh hưởng của dữ liệu thiếu.
FP có tuổi gần TP, BMI và các bệnh sử cũng cao hơn TN rõ rệt. Các trung bình mô tả cho thấy sự chồng lấp về hồ sơ nguy cơ, trong khi TP vẫn có BMI và gánh nặng bệnh sử cao hơn.

Trong FP có 862 người mã 4, chiếm 6.49%, và 12.412 người mã 3, chiếm 93,51%.
Tỷ lệ mã 4 trong TN là 1,81%. Tiền đái tháo đường hiện diện nhiều hơn trong FP, nhưng phần lớn FP vẫn là mã 3.
Chỉ số này đánh giá trạng thái chẩn đoán tự khai. Muốn xác định các FP nào thực sự mắc bệnh cần nhãn xét nghiệm phù hợp.
CDC hiện công bố 27,6% người trưởng thành mắc đái tháo đường chưa được chẩn đoán, thay cho con số khoảng 1/5 được nêu trong yêu cầu. Thống kê dân số này chỉ cung cấp bối cảnh, chưa xác định tình trạng thật của từng FP BRFSS. [CDC National Diabetes Statistics Report](https://www.cdc.gov/diabetes/php/data-research/index.html)

**3. FP theo tuổi, giới và chủng tộc / sắc tộc**

% tổng FP cho biết nhóm đóng góp bao nhiêu trong 13.274 FP. FPR là FP chia cho số người có nhãn 0 trong nhóm.

| Nhóm | N | N nhãn 1 | FP | % tổng FP | % gắn cờ | Precision | Recall | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 18–44 | 14896 | 554 | 1020 | 7.68% | 8.72% | 21.48% | 50.36% | 7.11% |
| 45–64 | 15436 | 2642 | 4118 | 31.02% | 40.14% | 33.54% | 78.65% | 32.19% |
| 65+ | 19618 | 4385 | 8136 | 61.29% | 60.52% | 31.47% | 85.20% | 53.41% |

Nhóm ≥65 tuổi chiếm 61,29% FP và có tỷ lệ gắn cờ 60,52%.
Nhóm 18–44 có recall 50,36% với model hiện tại. Con số 22,9% thuộc baseline cũ trong `reports/binary_v1/ket_qua_huan_luyen.md`.
Tuổi cao chiếm nhiều FP đồng thời có recall cao. Tăng ngưỡng riêng cho nhóm này cần kiểm tra mức giảm recall trên train OOF trước khi đánh giá độc lập.

| Nhóm | N | N nhãn 1 | FP | % tổng FP | % gắn cờ | Precision | Recall | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Female | 25919 | 3734 | 6512 | 49.06% | 36.31% | 30.81% | 77.66% | 29.35% |
| Male | 24031 | 3847 | 6762 | 50.94% | 41.43% | 32.07% | 83.00% | 33.50% |

| Nhóm | N | N nhãn 1 | FP | % tổng FP | % gắn cờ | Precision | Recall | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| American Indian / Alaska Native only, non-Hispanic | 546 | 103 | 142 | 1.07% | 41.58% | 37.44% | 82.52% | 32.05% |
| Asian only, non-Hispanic | 977 | 81 | 70 | 0.53% | 11.77% | 39.13% | 55.56% | 7.81% |
| Black only, non-Hispanic | 3306 | 705 | 843 | 6.35% | 43.38% | 41.21% | 83.83% | 32.41% |
| Hispanic | 3625 | 528 | 613 | 4.62% | 28.17% | 39.96% | 77.27% | 19.79% |
| Multiracial, non-Hispanic | 977 | 141 | 185 | 1.39% | 30.81% | 38.54% | 82.27% | 22.13% |
| Native Hawaiian / Pacific Islander only, non-Hispanic | 54 | 7 | 11 | 0.08% | 25.93% | 21.43% | 42.86% | 23.40% |
| Other race only, non-Hispanic | 385 | 64 | 120 | 0.90% | 44.42% | 29.82% | 79.69% | 37.38% |
| Unknown / refused | 1049 | 139 | 315 | 2.37% | 40.99% | 26.74% | 82.73% | 34.62% |
| White only, non-Hispanic | 39031 | 5813 | 10975 | 82.68% | 40.11% | 29.89% | 80.49% | 33.04% |

Nhóm chủng tộc / sắc tộc dùng `_RACE` từ dữ liệu gốc với mã theo codebook BRFSS 2025.
Nhóm White only, non-Hispanic chiếm 78,14% hồ sơ và 82,68% FP. Cần xét cả quy mô nhóm và FPR khi so sánh.
Nhóm Asian có recall 55,56% trên 81 người nhãn 1. Nhóm Native Hawaiian / Pacific Islander có 54 hồ sơ và 7 người nhãn 1, nên ước lượng recall rất nhạy với từng trường hợp.
Các bảng là phân tích từng chiều và tính trên số hồ sơ khảo sát, chưa hiệu chỉnh đồng thời tuổi, bệnh sử hoặc trọng số khảo sát.

**4. Đường precision–recall ngoài fold**

![Đường precision–recall](precision_recall.png)

Mỗi hàng chọn ngưỡng có precision cao nhất trong các ngưỡng đạt recall tối thiểu yêu cầu, dùng hàm `select_threshold` hiện có của dự án.

| Tập | Recall yêu cầu | Recall đạt | Precision | Ngưỡng điểm thô |
| --- | --- | --- | --- | --- |
| train_oof | 70% | 70.001% | 34.00% | 0.596536 |
| train_oof | 75% | 75.002% | 32.11% | 0.556783 |
| train_oof | 80% | 80.000% | 30.37% | 0.515007 |
| train_oof | 85% | 85.003% | 28.41% | 0.460854 |
| validation | 70% | 70.017% | 35.29% | 0.602798 |
| validation | 75% | 75.016% | 33.40% | 0.562086 |
| validation | 80% | 80.042% | 31.55% | 0.518199 |
| validation | 85% | 85.015% | 29.88% | 0.470365 |

Precision giảm từ 34,00% ở recall 70% xuống 28,41% ở recall 85% trên OOF.
Ở precision ≥40%, recall cao nhất quan sát được là 53.45% trên OOF và 56.97% trên validation.
Mọi ngưỡng đơn trên điểm hiện tại đều không đạt đồng thời recall ≥80% và precision ≥40% trên hai tập này.
Các ngưỡng tìm trực tiếp trên validation chỉ phục vụ mô tả đường cong, còn ngưỡng vận hành đã được chọn từ train OOF.
Khi tiếp tục nghiên cứu, cần đánh giá biến mang thêm thông tin hoặc lựa chọn điểm vận hành phù hợp với chi phí bỏ sót và số hồ sơ cần xét nghiệm.

**Phạm vi và cách chạy lại**

Phân tích chính dùng toàn bộ validation, gồm cả hồ sơ thiếu quá hai biến.
Agent chỉ nhận hồ sơ đủ điều kiện theo schema. Trong 45.043 hồ sơ validation đủ điều kiện, precision là 31,67% và recall là 80,29%.
Danh sách `false_positive_records.csv` lưu toàn bộ 13.274 FP cùng khóa năm / dòng nguồn / bang, 12 biến model, nhãn gốc, chủng tộc, điểm và cờ đủ điều kiện.
Manifest ghi hash dữ liệu, model, checkpoint và mã phân tích. Các phép ghép kiểm tra một-một theo khóa nguồn và đối chiếu nhãn, tuổi, giới với XPT gốc.

Chạy tại thư mục dự án, dùng môi trường đã cài dependencies của clinical study. Với bản dependencies cục bộ hiện tại, dùng PowerShell như sau.

```powershell
$env:PYTHONPATH = (Resolve-Path .ml_deps).Path
python -m experiments.diagnose_clinical12_errors
```
