# Bộ dữ liệu mới và so sánh MLP, CatBoost, FT-Transformer

Tạo lại train, validation, test từ ba file BRFSS gốc (2021, 2023, 2025) bằng code độc lập, sau đó train hai model deep learning (MLP, FT-Transformer) và một model cây (CatBoost). Model demo dùng MLP 19 biến từ ngày 24/12/2026.

## Ba tập

| | Train | Validation | Test |
|---|---:|---:|---:|
| Số người | 850.996 | 182.344 | 182.350 |
| Tỷ lệ bệnh | 13,92% | 13,91% | 13,92% |

- Chia 70/15/15 theo người, phân tầng theo năm, bang và nhãn, seed 2026.
- Nhãn 1 là `DIABETE4` = 1, nhãn 0 là 3 hoặc 4. Loại mã 2 (chỉ khi mang thai), không biết, từ chối, để trống.
- Chỉ giữ mã trả lời có trong codebook CDC. Không điền thiếu, không xóa hồ sơ thiếu input. Bỏ 1 bản ghi trùng.
- So với bộ cũ: 918.755 hồ sơ chung khớp toàn bộ nhãn, bang và 40 cột. Có thêm 296.935 hồ sơ trước đây không dùng.

## Chọn biến (chỉ trên train)

3 fold, bắt đầu từ 12 biến, thêm từng biến đến khi AP tăng dưới 0,0005. Kết quả 19 biến.

| Số biến | Thêm | AP | Tăng |
|---:|---|---:|---:|
| 12 | (clinical12) | 0,4207 | |
| 13 | Số ngày uống rượu bia | 0,4320 | +0,0113 |
| 14 | Khó nhìn | 0,4332 | +0,0012 |
| 15 | Việc làm | 0,4342 | +0,0010 |
| 16 | COPD | 0,4352 | +0,0010 |
| 17 | Viêm khớp | 0,4359 | +0,0007 |
| 18 | Tình trạng hút thuốc | 0,4367 | +0,0008 |
| 19 | Bệnh mạch vành | 0,4374 | +0,0007 |
| 47 | Tất cả | 0,4406 | |

## Model MLP

MLP 128–64, ReLU, dropout 0,2, AdamW, batch 4.096. Dừng sớm theo AP validation: epoch tốt nhất 27/37. Hiệu chỉnh xác suất và ngưỡng 0,4679 lấy từ validation (precision cao nhất với recall ít nhất 85%).

## Kết quả test của MLP ở ngưỡng recall 85%

| | MLP 12 biến | MLP 19 biến |
|---|---:|---:|
| Recall | 85,09% | 84,95% |
| F2 | 0,603 | 0,611 |
| Precision | 27,87% | 28,81% |
| Specificity | 64,39% | 66,06% |
| AP | 0,4215 | 0,4377 |
| AUC | 0,8260 | 0,8340 |
| Recall 18–44 tuổi | 53,63% | 54,59% |

Khoảng 95% của bản 19 biến: recall 84,48–85,35%, precision 28,54–29,14%. Mức tăng AP so với 12 biến 0,0139–0,0186.

| | Model cảnh báo | Model không cảnh báo |
|---|---:|---:|
| Có bệnh | 21.563 | 3.821 |
| Không bệnh | 53.282 | 103.684 |

NPV 96,4%. Trên 44.542 người trong test chưa từng dùng trước đây: recall 84,30%, precision 28,76%.

## So sánh ba model (19 biến)

Cùng train, trọng số, cách chọn ngưỡng và test. Điểm dừng của mỗi model lấy từ validation. Model được so bằng AP validation; test chỉ để báo cáo.

| | MLP | FT-Transformer | CatBoost |
|---|---:|---:|---:|
| Loại | Deep learning | Deep learning | Cây quyết định |
| AP validation | 0,4449 | 0,4446 | 0,4466 |
| AP test | 0,4377 | 0,4395 | 0,4418 |
| AUC test | 0,8340 | 0,8344 | 0,8350 |
| Recall | 84,95% | 84,95% | 85,31% |
| Precision | 28,81% | 28,89% | 28,78% |
| F2 | 0,611 | 0,612 | 0,612 |
| Specificity | 66,06% | 66,19% | 65,85% |
| Recall 18–44 tuổi | 54,59% | 54,16% | 57,42% |
| Bỏ sót | 3.821 | 3.821 | 3.728 |
| Báo nhầm | 53.282 | 53.069 | 53.599 |
| Điểm dừng | epoch 27 | epoch 15/15 | 1.157 cây |
| Thời gian train | 1,8 phút | 90 phút | 22 phút |

Chênh lệch AP trên test so với MLP, khoảng 95% theo cặp: CatBoost +0,0030 đến +0,0053; FT-Transformer +0,0002 đến +0,0031. CatBoost cao hơn MLP ở cả ba năm. Các mức chênh này nhỏ so với phần tăng do thêm 7 biến (+0,0139 đến +0,0186).

- CatBoost có AP cao nhất trên cả validation và test, nhưng precision và F2 gần như bằng nhau.
- Trong hai model deep learning, MLP và FT-Transformer ngang nhau trên validation; MLP train nhanh hơn khoảng 50 lần.
- 19 biến được chọn bằng model cây (HGB), có thể lợi cho CatBoost. CatBoost và FT-Transformer train cùng lúc trên một máy CPU nên thời gian chỉ là tương đối. FT-Transformer chạy đúng 15 epoch theo cấu hình có sẵn, không dò tham số.

## Đổi mục tiêu recall từ 80% sang 85%

Bảng này dùng MLP 19 biến. Trọng số model giữ nguyên, chỉ hạ ngưỡng. Mỗi ngưỡng chọn trên validation rồi áp vào test.

| Mục tiêu | Ngưỡng | Recall | Precision | F2 | Bỏ sót | Báo nhầm |
|---:|---:|---:|---:|---:|---:|---:|
| 80% (trước) | 0,5243 | 80,13% | 31,23% | 0,610 | 5.045 | 44.790 |
| **85% (đang dùng)** | 0,4679 | 84,95% | 28,81% | 0,611 | 3.821 | 53.282 |
| 90% | 0,3922 | 89,88% | 26,15% | 0,604 | 2.570 | 64.418 |
| 95% | 0,2740 | 94,71% | 22,77% | 0,580 | 1.342 | 81.551 |

Chọn 85% vì sàng lọc cần giảm bỏ sót. Quyết định này được đưa ra sau khi đã xem bảng trên test, nên kết quả ở 85% không còn là lần chấm mù đầu tiên.

## Giới hạn

- Precision dưới 40% ở cả mức recall 80% và 85%.
- Precision ở recall 80% gần như không đổi khi đổi thuật toán (31,2–31,3% ở cả ba mô hình), khi tăng dữ liệu 20 lần (30,1% lên 31,2%) hoặc khi dùng cả 47 biến (31,5%). Số liệu ở `precision_limit_fits.csv` và `precision_limit_profiles.csv`, chạy lại bằng `python -m experiments.precision_limit`.
- Chia ngẫu nhiên theo người nên điểm này đo người mới ở các bang đã gặp, không đo bang mới. Không so trực tiếp với kết quả của bộ cũ.
- Dùng lại validation cho early stopping, hiệu chỉnh và ngưỡng. Một seed. Khoảng tin cậy lấy mẫu lại theo hồ sơ với model cố định.
- Nhãn là chẩn đoán tự khai. Rượu bia, khó nhìn, việc làm, bệnh mạch vành có thể một phần là hệ quả của bệnh.

## Chạy lại

```
python -m experiments.build_dataset_v3 build
python -m experiments.build_dataset_v3 check
python -m experiments.study_v3 select
python -m experiments.study_v3 fit <mlp|catboost|ft> <clinical12|chosen>
python -m experiments.study_v3 lock
python -m experiments.study_v3 test
```

Các lệnh `study_v3` cần `.ml_deps` trong `PYTHONPATH`.
