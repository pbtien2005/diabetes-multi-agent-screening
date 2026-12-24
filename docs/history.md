# Lịch sử các mô hình trước

Tài liệu này ghi lại các thử nghiệm trước mô hình MLP 19 biến đang dùng. Các mô hình dưới đây không còn chạy trong ứng dụng. Mô hình hiện tại: [model card](model_card.md).

## Các vòng đầu với 11 biến

Đã khởi tạo cấu trúc thư mục, lưu yêu cầu đề tài và tải một bộ dữ liệu BRFSS 2025 từ CDC cùng codebook. Đã kiểm tra trực tiếp 356.158 bản ghi và đối chiếu các nhãn với codebook; xem [báo cáo kiểm tra dữ liệu](../reports/brfss_2025_dataset_review.md) và script `experiments/inspect_brfss_2025.py`.

Đã chạy thử bài toán ba lớp và nhị phân trên cùng nhóm khảo sát. Tập nhị phân có 352.705 dòng. Nhãn `diabetes_reported` bằng 1 khi `DIABETE4=1`, bằng 0 khi `DIABETE4=3` hoặc `4`. Loại trường hợp chỉ mắc khi mang thai, không biết, từ chối và thiếu nhãn. Nhãn phản ánh chẩn đoán do người tham gia khai trong khảo sát.

Cột `split` đánh dấu `train`, `validation`, `test` theo bang hoặc vùng lãnh thổ. Khi huấn luyện, dùng 11 cột đặc trưng liệt kê trong [báo cáo nhị phân](../reports/brfss_2025_binary.json). BMI đã đổi về kg/m². Ô trống biểu thị giá trị thiếu. Nếu cần điền khuyết, chuẩn hóa hoặc mã hóa biến phân loại cho MLP, chỉ học các tham số từ tập train. Có thể tái tạo dữ liệu và kết quả thử bằng `python experiments/prepare_binary.py` từ thư mục dự án.

Đã thực hiện [kế hoạch huấn luyện](ke_hoach_huan_luyen.md) với 14 cấu hình gồm Logistic Regression, HistGradientBoosting và MLP. [Báo cáo huấn luyện và test](../reports/binary_v1/ket_qua_huan_luyen.md) ghi tiêu chí chọn, ngưỡng, độ dao động theo seed và đánh giá theo nhóm. Mô hình được chọn là HistGradientBoosting cân bằng lớp, lưu tại `models/binary_v1/selected`. Recall test 70,99%, precision 30,53%, ROC-AUC 0,8134. Recall nhóm 18–44 tuổi là 22,92%. Điểm đầu ra được dùng dưới dạng điểm mô hình chưa hiệu chỉnh xác suất.

Chạy từ thư mục dự án trong môi trường theo `requirements-ml.txt`.

```powershell
python -m experiments.train_binary train
python -m experiments.train_binary evaluate
python -m experiments.verify_training
python -m src.prediction.predict --input experiments/example_profile.json
```

Lệnh train/evaluate đọc kết quả đã hoàn thành khi có sẵn. Các mô hình, ngưỡng và dữ liệu của lần chạy được lưu kèm mã băm. `PredictionAgent.run(profile)` là đầu vào cho nhánh dự đoán, nhận đúng 11 trường đặc trưng và hỗ trợ giá trị thiếu bằng `null`.

Vòng so sánh tiếp theo đã chạy 6 cấu hình HGB và 6 cấu hình CatBoost trên cùng 11 đặc trưng, cùng hai lượt thêm 5 đặc trưng với cấu hình cố định. [Báo cáo so sánh](../reports/comparison_v2/ket_qua_so_sanh.md) ghi kết quả validation, phân tích người trẻ và kiểm tra mô hình đã lưu. Ứng viên CatBoost mở rộng đạt precision 32,94% ở recall toàn tập 75%, recall nhóm trẻ 27,08%. Các kết quả vòng này là kết quả phát triển trên validation đã sử dụng. Lệnh suy luận ứng viên nằm trong báo cáo.

## Chọn feature trên BRFSS gộp ba năm

Đã chuẩn hóa 22 biến chung của BRFSS 2021, 2023 và 2025, tạo 818.419 dòng train thuộc các bang train, cùng validation 49.950 và test 50.387 dòng 2025 theo thành viên cũ. Tệp mới nằm tại `data/processed/brfss_multiyear/`, có metadata năm, bang và số dòng nguồn.

[Báo cáo feature importance](../reports/brfss_feature_selection/ket_qua.md) gồm Permutation Importance lặp 5 lần trong từng bang validation, phân tích riêng nhóm trẻ, ba lượt bỏ nhóm biến và ba lượt top-k. Bộ top15 được chọn theo dung sai định trước trên validation; bundle tại `models/brfss_feature_selection/top15/`. Recall test của bộ này là 77,47%, precision 29,74%, nên hai mốc 80%/40% chưa cùng đạt. Nghiên cứu này đánh giá bộ biến; tác dụng riêng của tăng số dòng cần đối chứng một năm và ba năm với cùng cấu hình.

## Nhánh NHANES lưu trữ, không dùng trong hệ thống BRFSS hiện tại

Sau khi người dùng chọn ưu tiên nhãn rõ và chấp nhận dưới 100.000 hồ sơ, đã tạo nhánh NHANES theo [báo cáo benchmark](../reports/nhanes_benchmark/ket_qua.md). Nhãn bằng 1 khi khai từng được chẩn đoán hoặc HbA1c ≥6,5%. Đầu vào có đường huyết đói và loại các trường tạo nhãn. Chia phát triển 2017–3/2020 thành 3.052 train và 1.071 validation, giữ 3.302 hồ sơ 2021–2023 làm kiểm tra theo thời gian. Các CSV tại `data/processed/nhanes/`.

Logistic Regression được chọn trên validation đạt recall 82,23%, precision 57,42% và Brier 0,0634 trên test thời gian. Khoảng 95% của recall là 78,72–85,77%. Hai mốc 80%/40% đạt bằng ước lượng điểm. Các chỉ số NHANES cần được trình bày cùng định nghĩa nhãn và quần thể mới. Gói tại `models/nhanes_benchmark/lr_glucose/bundle.joblib`.

```powershell
python -m experiments.verify_nhanes
python -m src.prediction.nhanes_predict --input reports/nhanes_benchmark/example_profile.json
```

## Phiên bản 12 biến và kho 20 tài liệu

Các lệnh của phiên bản 12 biến và kho 20 tài liệu:

```powershell
python -m experiments.train_clinical12
python -m experiments.fetch_knowledge --offline
python -m experiments.prepare_embedding --offline
python -m experiments.build_knowledge_index
python -m experiments.audit_knowledge_sources
python -m experiments.import_neo4j
python -m experiments.ablate_clinical_features
python -m experiments.run_clinical_study
python -m experiments.evaluate_clinical_study
python -m experiments.activate_clinical_model
python -m experiments.evaluate_retrieval --split frozen --backend neo4j
python -m experiments.evaluate_agents
```

Các lệnh offline yêu cầu bản chụp nguồn và embedding đã được tải. Khóa Groq và Claude được cấu hình tại máy qua `.env`; không nhập khóa vào notebook hoặc chat.

Lệnh huấn luyện lưu checkpoint theo fold. Lệnh đánh giá model chỉ đọc validation và test sau khi manifest ghi `selection_complete`. Lệnh kiểm tra kích hoạt đối chiếu kết quả nested, registry, bundle và các trọng số MLP độc lập. Dùng `--activate` sau khi bộ kiểm tra này đạt để cập nhật registry của phiên bản 12 biến. Lệnh đánh giá truy xuất frozen yêu cầu cấu hình khớp khóa đã ghi từ dev. [Kiến trúc](architecture.md), [dataset card](dataset_card.md), [model card](model_card.md), [nguồn tri thức](../knowledge/PROVENANCE.md), [kịch bản demo](demo_walkthrough.md).
