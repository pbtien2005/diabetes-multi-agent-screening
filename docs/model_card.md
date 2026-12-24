# Model card · Screening19 MLP

Mô hình đang dùng trong demo là mạng nơ-ron nhiều lớp (MLP) với 19 câu trả lời sức khỏe tự khai. Mã mô hình là `screening19_mlp_v1`, schema `screening19.v1`, trạng thái `research_only`. Gói nằm tại `models/screening19/mlp_v1`, gồm mô hình, trọng số PyTorch, bộ tiền xử lý, bộ hiệu chỉnh sigmoid, ngưỡng, lịch sử huấn luyện và manifest có SHA-256.

- **Đầu vào.** 12 biến của `clinical12.v1` và 7 biến thêm: số ngày uống rượu bia, khó nhìn, việc làm, COPD, viêm khớp, hút thuốc, bệnh mạch vành.
- **Điều kiện tính điểm.** Có tuổi, BMI và ít nhất 16/19 câu trả lời.
- **Kiến trúc.** Hai lớp ẩn 128 và 64 nút, ReLU, dropout 0,2, 17.025 tham số. Epoch tốt nhất là 27.
- **Ngưỡng.** 0,4679, là ngưỡng có precision cao nhất với recall ít nhất 85% trên validation.

## Kết quả

Train 850.996, validation 182.344 và test 182.350 hồ sơ BRFSS 2021, 2023, 2025, chia ngẫu nhiên theo người.

| Phạm vi | Recall | Precision | AP | Brier |
| --- | ---: | ---: | ---: | ---: |
| Validation | 85,00% | 28,84% | 0,4449 | 0,0955 |
| Test | 84,95% | 28,81% | 0,4377 | 0,0960 |
| Test, nhóm 18–44 tuổi | 54,59% | 20,05% | 0,2492 | |
| Test, đủ điều kiện biểu mẫu (89,7%) | 85,05% | 29,00% | 0,4410 | |

Với cùng 19 biến, CatBoost đạt AP test 0,4418 và FT-Transformer đạt 0,4395. MLP được chọn vì đề tài dùng mô hình học sâu và MLP huấn luyện nhanh hơn FT-Transformer khoảng 50 lần, trong khi hai mô hình ngang nhau trên validation. [Kết quả đầy đủ](../reports/dataset_v3/ket_qua.md).

## Giới hạn

- Precision chưa đạt mục tiêu 40%.
- Mức recall 85% được chọn sau khi đã xem kết quả test ở mức 80%.
- Test gồm người mới ở các bang đã gặp. Hiệu năng ở bang mới, ở người Việt Nam và ở người chưa được chẩn đoán chưa được đo.
- Điểm hiệu chỉnh ước lượng xác suất của nhãn tự khai, không phải xác suất mắc bệnh.

## Dựng lại và quay về mô hình cũ

```powershell
python -m experiments.package_screening_model
```

Lệnh trên đóng gói lại mô hình và chấm lại toàn bộ test. Để quay về mô hình 12 biến, đặt `MODEL_REGISTRY=models/clinical12/registry.json` trong `.env` rồi khởi động lại API.

## Phiên bản trước: Clinical12

Mô hình của bản demo trước là **CatBoost độ sâu 6** với 12 biến sức khỏe. Mã mô hình là `clinical12_nested_v1_selected`. Gói đã huấn luyện gồm mô hình, bộ hiệu chỉnh sigmoid, ngưỡng gắn cờ **0,5150067157** và manifest có SHA-256. HGB12 được giữ làm mốc đối chứng. Gói học sâu `clinical12_nested_v1_deep_learning` dùng MLP hai lớp ẩn 128 và 64 nút, kèm trọng số, bộ tiền xử lý và lịch sử huấn luyện.

### Huấn luyện và đánh giá

Bộ train gồm 818.419 hồ sơ BRFSS 2021, 2023 và 2025. Các fold được chia theo địa bàn. Hồ sơ của địa bàn giữ lại ở cả ba năm được loại khỏi phần fit, còn điểm ngoài fold chỉ được thu trên hồ sơ năm 2025. Cấu hình được chọn theo precision cao nhất tại recall tối thiểu 80%, rồi xét AP và độ đơn giản khi hòa. Ngưỡng và bộ hiệu chỉnh của gói cuối dùng điểm ngoài fold của năm 2025 trong train.

| Phạm vi | Recall | Precision | Brier |
| --- | ---: | ---: | ---: |
| Quy trình chọn mô hình, gộp 5 fold ngoài | 80,06% | 30,26% | 0,1041 |
| CatBoost cuối, validation phát triển | 80,37% | 31,46% | 0,1047 |
| CatBoost cuối, test địa bàn | 77,23% | 29,26% | 0,0950 |

Validation và test đã từng được sử dụng trong dự án. Hai tập này được chấm sau khi khóa lựa chọn cho lượt thực nghiệm này và là mốc mô tả. Xem kết quả MLP, các nhóm tuổi, độ phủ biểu mẫu, độ dao động theo địa bàn và khoảng bootstrap trong [báo cáo đánh giá](../reports/clinical12_nested_v1/evaluation.json).

### Diễn giải đầu ra

Điểm thô được so với ngưỡng đã khóa để tạo cờ. Điểm hiệu chỉnh ước lượng xác suất của nhãn tự khai trong BRFSS. Giao diện yêu cầu tuổi, BMI và tối thiểu 10/12 giá trị hợp lệ. Kiểm thử dùng hồ sơ mô phỏng. Hiệu năng ở người dùng Việt Nam và ở người chưa được chẩn đoán chưa được xác lập. Đồ thị và RAG cung cấp kiến thức có nguồn để đọc kèm kết quả. Điểm và cờ được tạo ở nhánh dự đoán.
