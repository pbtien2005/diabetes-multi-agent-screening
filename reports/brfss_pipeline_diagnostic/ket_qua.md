# Chẩn đoán pipeline BRFSS

Đã chạy kiểm tra dữ liệu, suy luận lại hai mô hình đã lưu và đối chứng số dòng trên cùng validation. Chưa có bằng chứng rằng tổng số hồ sơ hoặc việc giữ 15 biến là nguyên nhân chính làm precision quanh 32%. Trong cấu hình HGB hiện tại, thêm dòng giúp một phần nhỏ. Các giả thuyết cần phân biệt tiếp là chất lượng tín hiệu của bộ biến/nhãn, khả năng học của mô hình và sự thay đổi giữa địa bàn/năm. Quy trình đánh giá cũng cần được củng cố vì validation đã dùng nhiều vòng và test cũ đã được xem.

**Phạm vi đánh giá**

- Giữ BRFSS 2021, 2023, 2025 và nhãn hiện hành. DIABETE4=1 là dương tính, 3/4 là âm tính; loại 2/7/9/thiếu. Nhãn mô tả tự khai đã được chẩn đoán, không xác nhận bệnh bằng xét nghiệm và không đo mắc mới trong tương lai.
- Đối chứng số dòng giữ cùng 22 biến, HGB 200 vòng, 63 nút lá, learning rate 0,05, class_weight balanced, trọng số bổ sung 1,5 cho hồ sơ dương tính 18–44. Mô hình và dữ liệu của các thí nghiệm cũ được giữ nguyên.
- Đánh giá trên đúng 49.950 hồ sơ validation năm 2025, thuộc các bang không nằm trong train ở bất kỳ năm nào.
- P@R80 trong bảng đối chứng là precision cao nhất khi quét ngưỡng trên validation với recall >=80%. Đây là chỉ số chẩn đoán khả năng xếp hạng, không phải ngưỡng vận hành đã khóa từ train.
- Một seed, một cách chia địa bàn. Kết quả phát triển này chưa cung cấp khoảng tin cậy cho tác dụng của thay đổi tập huấn luyện, chưa chứng minh giới hạn tối đa của BRFSS hay mức cải thiện chắc chắn trên địa bàn khác.

**1. Tổng số dòng có thiếu không?**

| Nguồn train | Dòng | AP train | AP validation | ROC-AUC validation | P@R80 validation |
|---|---:|---:|---:|---:|---:|
| 2025, lấy mẫu | 50.000 | 0,6272 | 0,4235 | 0,8153 | 30,99% |
| 2025, lấy mẫu | 125.000 | 0,5035 | 0,4333 | 0,8212 | 31,43% |
| 2025, toàn bộ bang train | 252.368 | 0,4648 | 0,4367 | 0,8227 | 31,59% |
| Ba năm, lấy bằng số dòng 2025 | 252.368 | 0,4690 | 0,4363 | 0,8227 | 31,85% |
| Ba năm, toàn bộ bang train | 818.419 | 0,4432 | 0,4394 | 0,8243 | 32,02% |

Mẫu được phân tầng theo năm, bang và nhãn. Hai mẫu 50k/125k là những lần lấy mẫu riêng với cùng seed, không khẳng định chúng lồng nhau. Cấu hình ba năm đầy đủ sử dụng lại đúng mô hình full22 đã lưu; bốn cấu hình còn lại được huấn luyện cho đối chứng này.

Tăng từ toàn bộ 2025 lên toàn bộ ba năm tăng P@R80 khoảng 0,43 điểm phần trăm. Giữa hai tập ba năm cùng cơ cấu phân tầng, tăng từ 252.368 lên 818.419 dòng tăng khoảng 0,17 điểm. Thêm dữ liệu có lợi trong lượt này nhưng chưa giải thích được cách đạt 40%. Đường học có dấu hiệu lợi ích giảm dần đối với cấu hình đang xét. Cần lặp lại qua các seed lấy mẫu và các nhóm bang khác để đo độ ổn định; tăng độ phức tạp mô hình cũng có thể thay đổi tác dụng của số dòng.

Phương pháp đường học đối chiếu điểm train/validation khi thay số dòng được mô tả trong [tài liệu scikit-learn](https://scikit-learn.org/stable/modules/learning_curve.html).

**2. Feature có làm loãng không?**

Các lượt huấn luyện lại đã có trên cùng train ba năm cho AP validation lần lượt 0,4394 với 22 biến, 0,4364 với 15 biến và 0,4316 với 10 biến. Precision tại ngưỡng học từ train là 31,77%, 31,70% và 31,35%, với recall quanh 80%. Bỏ nhóm xã hội cũng không cải thiện precision trong lượt này.

Đây là bằng chứng chống lại giả thuyết chỉ cần bỏ nhiều biến hơn là kết quả sẽ tăng. Nó chưa chứng minh bộ biến đã đủ thông tin, 15 là số biến tối ưu, hay việc thêm bất kỳ biến nào khác cũng vô ích. Chọn 15 hiện tại ưu tiên gọn với mức giảm cho phép, chưa phải tối đa AP.

Train còn thiếu BMI khoảng 9,55%, cholesterol 12,93% và thu nhập 20,53%. HGB hỗ trợ thiếu trực tiếp, nên thiếu không tự động là lỗi. Cần đánh giá theo trạng thái thiếu và từng năm/bang, kiểm tra lợi ích của chỉ báo thiếu và các cách xử lý được học riêng trong từng fold. Nhóm số ngày sức khỏe kém, tiền sử bệnh hoặc khám định kỳ có thể phản ánh cả thông tin sau chẩn đoán. Cần xác định dữ liệu nào thực sự có sẵn ở thời điểm người dùng chạy demo.

Phép thử tiếp theo là ablation theo nhóm trên các outer fold theo bang, đồng thời xếp hạng/chọn biến bên trong inner fold. Không dùng danh sách top15 đã chọn trên validation làm bằng chứng rằng một quy trình chọn biến mới hoàn toàn không thiên lệch.

**3. Model có yếu hoặc overfit không?**

| Mô hình ba năm | AP train | AP validation | ROC-AUC train | ROC-AUC validation |
|---|---:|---:|---:|---:|
| full22 | 0,4432 | 0,4394 | 0,8353 | 0,8243 |
| top15 | 0,4378 | 0,4364 | 0,8335 | 0,8229 |

Khoảng cách hiện tại nhỏ hơn rõ so với mô hình chỉ học 50.000 dòng. Không có dấu hiệu overfit lớn ở cấu hình HGB đang kiểm tra theo các metric này. AP phụ thuộc tỷ lệ dương tính; train và validation cũng khác địa bàn nên khoảng cách này chỉ là dấu hiệu chẩn đoán.

Điểm train và validation đều chưa đạt mục tiêu có thể do mô hình chưa đủ khả năng học hoặc do tín hiệu/nhãn, và hai nguyên nhân có thể cùng tồn tại. Những lượt Logistic Regression, HGB, CatBoost và MLP trước đây chủ yếu dùng một năm với 11/16/27 biến. Chưa đủ để kết luận mô hình tốt nhất trên cùng train ba năm/22 biến.

Đối chứng cần làm là LR, HGB, CatBoost và MLP với cùng bộ biến, cùng các fold địa bàn, cùng tập hồ sơ và ngân sách chọn cấu hình được xác định trước. Với từng họ, thay độ phức tạp để lập đường validation. Mô hình phức tạp hơn tăng train nhưng không tăng outer-validation là dấu hiệu cần kiểm soát overfit. Cả hai cùng tăng gợi ý cấu hình cũ chưa học đủ. Nhiều họ cùng chững lại là bằng chứng gợi ý hạn chế tín hiệu, chưa phải chứng minh giới hạn tuyệt đối.

**4. Train/validation/test có vấn đề không?**

| Tập | Hồ sơ | Dương tính | Tỷ lệ dương tính | Bang/vùng |
|---|---:|---:|---:|---:|
| Train ba năm | 818.419 | 116.261 | 14,21% | 36 |
| Validation 2025 | 49.950 | 7.581 | 15,18% | 7 |
| Test 2025 đã biết | 50.387 | 6.671 | 13,24% | 7 |

Kiểm tra đã qua: bang giữa các tập tách biệt, khóa năm+dòng nguồn duy nhất, nhãn nhị phân hợp lệ, và các trường target/split/năm/bang/định danh dòng không thuộc X. Kiểm tra này không chứng minh mọi hình thức rò rỉ đều đã bị loại hoặc mọi hồ sơ đều là người khác nhau. Những lần kiểm tra trước đã đối chiếu nhãn và 11 cột validation/test với split gốc.

Tách theo bang phù hợp để đo khả năng chuyển sang địa bàn khác. Điểm thấp hơn một lần chia ngẫu nhiên, nếu xảy ra, không tự động là lỗi. Cần định nghĩa rõ mục tiêu đánh giá địa bàn mới, năm mới hay cả hai, rồi chọn phép chia tương ứng.

Vấn đề đánh giá hiện có là validation đã dùng để chọn nhiều mô hình/feature và test cũ đã được xem ở vòng phát triển. Các điểm hiện tại là kết quả phát triển/benchmark đã biết. Cần outer CV theo bang để đo toàn bộ quy trình; inner CV dùng chọn biến, siêu tham số, hiệu chỉnh và ngưỡng. Nested CV giảm thiên lệch do lựa chọn; dữ liệu giữ kín chưa được dùng phát triển vẫn có vai trò xác nhận độc lập. [Tài liệu nested CV](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)

Chỉ xem precision thô giữa validation/test sẽ bỏ qua chênh lệch tỷ lệ dương tính. Với top15 tại ngưỡng đã khóa, recall validation/test là 80,44%/77,47%, FPR là 31,01%/27,93%, precision là 31,70%/29,74%. Nếu chuẩn hóa mô tả về cùng tỷ lệ dương tính 15% bằng TPR/FPR quan sát, precision tương ứng là 31,40%/32,87%. Điều này cho thấy không nên quy toàn bộ precision giảm cho mô hình kém đi. Phép chuẩn hóa không chứng minh chỉ có thay đổi tỷ lệ nhãn và không thay thế đánh giá khả năng chuyển địa bàn.

**5. Có phải chỉ do ngưỡng hoặc calibration?**

Trên cùng validation, top15 đạt precision vận hành 31,70%, còn mức tốt nhất khi quét ngưỡng với recall >=80% là 31,79%. Với mô hình và dữ liệu này, chỉ đổi ngưỡng chưa đủ đạt 80%/40%. Hiệu chỉnh sigmoid giữ thứ hạng điểm, nên chủ yếu cải thiện ý nghĩa xác suất thay vì tạo thêm khả năng phân biệt. [Tài liệu calibration](https://scikit-learn.org/stable/modules/calibration.html)

Ngưỡng và bộ hiệu chỉnh hiện được học trên OOF gộp cả ba năm. Cần thử riêng phương án học ngưỡng/hiệu chỉnh từ OOF năm 2025 của các bang train, rồi đánh giá trên outer fold. Việc này kiểm tra sự phù hợp thời gian của xác suất/ngưỡng; không mặc định nó sẽ tăng precision ở recall 80%.

**Gói thí nghiệm tiếp theo để tách nguyên nhân**

1. Khóa protocol địa bàn/năm, metric chính, không gian ứng viên và ngân sách trước khi chạy. Dùng full22 cố định cho đối chứng chẩn đoán; thực hiện mọi bước chọn subset trong inner folds nếu đánh giá quy trình chọn biến.
2. Lặp đường học và đối chứng 2025/toàn bộ ba năm/ba năm bằng số dòng 2025 qua nhiều nhóm bang. Loại toàn bộ các năm của bang outer-holdout khỏi train, chỉ chấm hồ sơ 2025 ở bang đó.
3. Trên cùng outer/inner folds, so sánh các họ mô hình và độ phức tạp. Báo cáo chênh lệch ghép cặp theo fold/bang, khoảng dao động và khoảng tin cậy có nêu rõ phần bất định được tính.
4. Thử bỏ/thêm nhóm feature và cách xử lý thiếu trong cùng quy trình, phân tích lỗi theo tuổi, giới, bang, năm và mức thiếu. Train hiện có 8.267 hồ sơ dương tính 18–44; tổng số dòng lớn không đồng nghĩa mọi nhóm đều có nhiều nhãn dương tính.
5. Phân biệt AP/ROC-AUC/P@R80 dùng chẩn đoán với recall/precision tại ngưỡng đã khóa dùng vận hành. Báo cáo Brier, đường calibration và mốc xác suất hằng riêng. Giữ đúng mục tiêu nhãn khảo sát trong mọi kết luận.

Tập tin máy đọc được gồm control_comparison.csv, controls.json, train_validation_metrics.json, split_summary.csv, state_year_counts.csv, missingness.csv, known_test_prevalence_diagnostic.json, run_manifest.json và verification.json. Mã chạy nằm ở experiments/diagnose_brfss_pipeline.py. Mã băm đầu vào và mô hình được lưu để kiểm tra tái lập.
