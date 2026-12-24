# Benchmark NHANES có xét nghiệm bổ sung

Mô hình Logistic Regression với đường huyết đói đạt recall 82,23%, precision 57,42%, ROC-AUC 0,9255 trên 3.302 người thuộc chu kỳ 2021–2023. Mô hình và ngưỡng được chọn từ chu kỳ 2017–3/2020. Hai mốc 80% / 40% cùng đạt theo ước lượng điểm trên tập kiểm tra thời gian này.

## Thay đổi dữ liệu và ý nghĩa nhãn

Sau khi xem kết quả BRFSS, người dùng chọn khảo sát dữ liệu có tín hiệu bổ sung và chấp nhận dưới 100.000 hồ sơ để ưu tiên nhãn rõ. Nguồn được chọn là NHANES của CDC. Đã tải 8 thành phần cho mỗi chu kỳ gồm nhân khẩu, số đo cơ thể, huyết áp, HbA1c, đường huyết đói, bảng hỏi đái tháo đường, cholesterol toàn phần và HDL. Các bảng trong cùng chu kỳ được nối một-một bằng SEQN và xác minh tính duy nhất. Manifest mỗi chu kỳ ghi URL, mã băm và số dòng.

Nhãn nghiên cứu bằng 1 khi DIQ010=1 hoặc LBXGH≥6,5%. Nhãn 0 khi DIQ010=2 hoặc 3 và HbA1c dưới ngưỡng đó. Quy tắc loại người dưới 18 tuổi, người khai mang thai, thiếu HbA1c, thiếu đường huyết đói, trọng số mẫu đói bằng 0, và câu trả lời chẩn đoán không rõ. Pregnancy thiếu được giữ và ghi trong protocol. Người đã được chẩn đoán nhưng HbA1c đang kiểm soát tốt vẫn thuộc nhãn 1.

HbA1c là kết quả đo dùng tạo nhãn. Ngưỡng ≥6,5% dựa trên hướng dẫn NIDDK. Nhãn khảo sát kết hợp kết quả một lần đo cần được diễn giải đúng phạm vi. Chẩn đoán lâm sàng có thể cần xét nghiệm xác nhận. [NIDDK](https://www.niddk.nih.gov/health-information/diagnostic-tests/a1c-test), [CDC HbA1c 2021–2023](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/GHB_L.htm)

Đầu vào gồm tuổi, giới tính, BMI, vòng eo, trung bình huyết áp tâm thu/tâm trương, cholesterol toàn phần, HDL và đường huyết đói. HbA1c, câu trả lời chẩn đoán, thuốc điều trị đái tháo đường, mã người và trọng số khảo sát được loại khỏi X. Đường huyết đói được đo cùng kỳ để dự đoán nhãn khảo sát/xét nghiệm được định nghĩa độc lập ở trên. Đây là hệ hỗ trợ đánh giá có xét nghiệm ban đầu. Dự báo bệnh sẽ phát sinh trong tương lai cần nhãn theo dõi thời gian.

BRFSS và NHANES có quần thể, phương pháp chọn mẫu và nhãn khác nhau. Các mức precision của hai nguồn cần báo riêng. Chỉ số NHANES ở đây không áp trọng số suy rộng dân số. Bộ phận mẫu xét nghiệm đói có trọng số riêng. [CDC đường huyết đói](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/GLU_L.htm)

## Thiết kế kiểm tra

- Chu kỳ 2017–3/2020 có 4.123 người hợp lệ. Chia 3.052 train và 1.071 validation theo nhóm thiết kế khảo sát SDMVSTRA+SDMVPSU, seed 2025.
- Trên train, tạo điểm ngoài mẫu qua 5 fold theo nhóm, học sigmoid calibration và chọn ngưỡng có precision cao nhất khi recall train ngoài mẫu ≥85%. Mốc 85% là biên dự phòng được đặt trước lần xem kết quả validation/test.
- So sánh HGB không có đường huyết đói, HGB có đường huyết đói và Logistic Regression có đường huyết đói trên cùng người tham gia. Chọn precision cao nhất trong các cấu hình có recall validation ≥80%.
- Sau khi lưu selected.json, chấm đúng ứng viên đã khóa trên chu kỳ 2021–2023, gồm 3.302 người, 546 dương tính, 30 cụm PSU. Không có trùng SEQN giữa hai chu kỳ.

Các nhóm PSU là mã thiết kế khảo sát đã ẩn danh. Dữ liệu công khai hỗ trợ đánh giá qua cụm và qua chu kỳ thời gian. Danh tính các bang không có trong các bảng này. [CDC nhân khẩu và thiết kế](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/DEMO_L.htm)

## Đối chứng trên validation chu kỳ cũ

| Mô hình | Recall | Precision | Recall 18–44 | Precision 18–44 | Brier |
|---|---:|---:|---:|---:|---:|
| HGB với 8 biến, không có glucose | 79,35% | 30,42% | 54,55% | 32,14% | 0,1228 |
| HGB với 9 biến, có glucose | 85,33% | 55,28% | 75,76% | 67,57% | 0,0621 |
| Logistic Regression có glucose | 81,52% | 56,39% | 72,73% | 63,16% | 0,0627 |

Các đối chứng dùng cùng tiêu chí chọn ngưỡng từ train. Kết quả hỗ trợ vai trò của tín hiệu xét nghiệm trên quần thể này. Độ dao động ngưỡng vẫn cần được xem trong các khoảng ước lượng.

## Tập kiểm tra thời gian 2021–2023

| Chỉ số | Ước lượng điểm | Khoảng bootstrap theo cụm 95% |
|---|---:|---:|
| Recall | 82,23% | 78,72–85,77% |
| Precision | 57,42% | 53,09–61,95% |
| Recall 18–44 | 77,27% | 62,50–89,59% |
| Precision 18–44 | 64,15% | 51,56–76,47% |
| Brier sau hiệu chỉnh | 0,0634 | 0,0550–0,0726 |
| Brier xác suất hằng từ train | 0,1390 | 0,1261–0,1531 |

Recall nhận ra 449/546 người mang nhãn 1, bỏ sót 97. Có 333 cảnh báo sai và 2.423 hồ sơ âm tính được phân loại đúng. Nhóm trẻ chỉ có 44 hồ sơ dương tính, trong đó nhận ra 34, nên khoảng recall rộng. Khoảng bootstrap dùng 5.000 lần lấy mẫu lại 30 cụm PSU, mô hình cố định, chưa bao gồm biến thiên khi huấn luyện lại.

Recall đạt mốc 80% theo ước lượng điểm, nhưng cận dưới khoảng 95% thấp hơn 80%. Muốn yêu cầu cả cận dưới ≥80% cần thêm đánh giá độc lập đủ lớn hoặc xác lập một quy trình phát triển mới. Brier cải thiện khoảng 0,0756 so với mốc hằng. Đường calibration theo 10 nhóm điểm nằm gần đường chéo trên tập kiểm tra. Độ hiệu chỉnh riêng ở nhóm trẻ hoặc các mức điểm thưa cần kiểm tra thêm.

## Khảo sát nguồn dữ liệu

NHANES được chọn vì xét nghiệm và dữ liệu đo có codebook công khai. UK Biobank có 500.000 người và HbA1c nhưng cần quyền nghiên cứu; trang đăng ký thông báo tạm dừng hồ sơ mới tại lần kiểm tra này. MIMIC cần credentialing và thỏa thuận dữ liệu, đồng thời cần xây lại cohort/nhãn. Những nguồn này chưa được tải. [UK Biobank](https://www.ukbiobank.ac.uk/use-our-data/apply-for-access/), [quyền truy cập MIMIC](https://mimic.mit.edu/docs/faq/how-to-get-access.html)

Lượt CatBoost 27 biến BRFSS chạy song song đã kết thúc, recall 80,71%, precision 32,23%, recall trẻ 46,93%, precision trẻ 22,30%. Kết quả tại reports/catboost27/result.json tiếp tục xác nhận khoảng thiếu precision của nhánh BRFSS.

## Tệp bàn giao

Mã xử lý/huấn luyện nằm ở experiments/inspect_nhanes.py, experiments/nhanes_benchmark.py và experiments/verify_nhanes.py. Tập train, validation, test nằm ở data/processed/nhanes, mỗi tệp gồm 9 đầu vào và target. Gói được chọn tại models/nhanes_benchmark/lr_glucose/bundle.joblib. metadata.json ghi đơn vị và ngưỡng hiệu chỉnh. Dự đoán test được lưu để đối chiếu mà không đổi ngưỡng.

```powershell
python -m experiments.verify_nhanes
python -m src.prediction.nhanes_predict --input reports/nhanes_benchmark/example_profile.json
```

Kiểm tra đã xác minh ánh xạ nhãn, các ID giữa chu kỳ tách biệt, split train/validation theo cụm, điểm sau tải lại mô hình/bộ hiệu chỉnh và xuất-nhập CSV. Mô hình BRFSS và mô hình NHANES có đầu vào, nhãn và bộ suy luận riêng. Kết quả này hoàn thành kiểm tra benchmark bằng ước lượng điểm trên NHANES theo thiết kế được ghi rõ, còn ứng dụng lâm sàng và suy rộng ra người dùng Việt Nam cần đánh giá ngoài nguồn này.
