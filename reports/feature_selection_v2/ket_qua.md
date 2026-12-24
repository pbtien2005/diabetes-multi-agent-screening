# Chọn lại input: 12 biến + số ngày uống rượu bia

Bộ mới gồm 13 biến: 12 biến clinical12 và `ALC_DAYS` (số ngày uống rượu bia trong 30 ngày). Model demo chưa thay đổi.

## Cách chọn

- Thử 10 nhóm câu hỏi (28 biến) có đủ ở BRFSS 2021, 2023, 2025. Chỉ dùng các bang train, 3 fold theo bang, chấm trên hồ sơ 2025.
- Quy tắc chốt trước khi chạy (`rule.json`): thêm nhóm nếu AP trung bình tăng từ 0,003 và ít nhất 60% bang tăng; bỏ biến đã thêm nếu AP mất dưới 0,0005.
- Thuốc cholesterol, vắc-xin và mức tiếp cận y tế chỉ được đo để tham khảo vì có thể là hệ quả của chẩn đoán.

| Nhóm thêm vào 12 biến (vòng 1) | AP tăng | Bang tăng |
|---|---:|---:|
| Rượu bia (số ngày, số ly) | +0,0097 | 97% |
| Uống nhiều (quá chén, số ly tối đa) | +0,0083 | 94% |
| Xã hội | +0,0041 | 89% |
| Khuyết tật | +0,0017 | 81% |
| Bệnh kèm theo | +0,0014 | 72% |
| Hút thuốc | +0,0011 | 67% |
| Tim mạch, ngày sức khỏe kém, số trẻ em, chiều cao/cân nặng | dưới 0,001 | 44–69% |
| *Tham khảo: thuốc cholesterol* | +0,0243 | 100% |

Sau khi thêm rượu bia, nhóm xã hội chỉ còn tăng 0,0028 nên không đạt. Số ly trung bình bị loại vì chỉ đóng góp 0,0003. AP trong train tăng từ 0,4201 lên 0,4295; dùng cả 40 câu hỏi được 0,4363.

## So với clinical12

Cùng cấu hình model, trọng số, fold và quy tắc ngưỡng (recall ít nhất 80% trên train).

| Tập | Model | Bộ biến | AP | Precision | Recall |
|---|---|---|---:|---:|---:|
| Validation | CatBoost | 12 | 0,4327 | 31,46% | 80,37% |
| Validation | CatBoost | 13 | 0,4468 | 32,56% | 80,73% |
| Validation | MLP | 12 | 0,4311 | 31,71% | 79,86% |
| Validation | MLP | 13 | 0,4435 | 32,76% | 79,78% |
| Test | CatBoost | 12 | 0,3994 | 29,26% | 77,23% |
| Test | CatBoost | 13 | 0,4100 | 30,27% | 76,87% |
| Test | MLP | 12 | 0,3981 | 29,56% | 76,92% |
| Test | MLP | 13 | 0,4083 | 30,37% | 76,48% |

Khoảng bootstrap 95% của mức tăng AP trên test: CatBoost 0,0075–0,0136, MLP 0,0071–0,0134. AP tăng ở 7/7 bang của cả hai tập.

## Chọn từng biến một

Thử riêng 35 biến (28 biến ở trên và bảo hiểm, hai câu về ung thư, thành thị/nông thôn, xét nghiệm HIV, cựu quân nhân, mang thai). Bắt đầu từ 12 biến, mỗi vòng thêm biến làm AP trong train tăng nhiều nhất, dừng ở 20 biến. Cột validation dùng HGB fit trên toàn bộ train; precision lấy ở ngưỡng tốt nhất trên validation với recall ít nhất 80%, nên chỉ để so các dòng với nhau.

| Số biến | Biến thêm | AP trong train | Tăng | AP validation | Precision validation |
|---:|---|---:|---:|---:|---:|
| 12 | (clinical12) | 0,4201 | | 0,4318 | 31,65% |
| 13 | Số ngày uống rượu bia | 0,4294 | +0,0094 | 0,4453 | 32,88% |
| 14 | Khó nhìn | 0,4311 | +0,0016 | 0,4466 | 32,95% |
| 15 | Việc làm | 0,4322 | +0,0011 | 0,4480 | 32,82% |
| 16 | COPD | 0,4330 | +0,0008 | 0,4494 | 32,84% |
| 17 | Học vấn | 0,4336 | +0,0006 | 0,4500 | 32,90% |
| 18 | Số ngày sức khỏe cản trở sinh hoạt | 0,4340 | +0,0005 | 0,4501 | 32,88% |
| 19 | Bệnh mạch vành | 0,4343 | +0,0003 | 0,4503 | 32,89% |
| 20 | Từng hút 100 điếu | 0,4347 | +0,0004 | 0,4498 | 32,82% |
| 47 | Tất cả | 0,4367 | | 0,4536 | 33,11% |

![Số biến và AP](single_curve.png)

Từ 13 lên 20 biến, precision trên validation gần như không đổi. Khó nhìn có thể là biến chứng mắt của đái tháo đường. Thứ tự các biến có mức tăng dưới 0,001 không chắc chắn vì mức này gần với dao động giữa các fold. Câu hỏi ung thư năm 2021 có cách hỏi khác hai năm sau. Tập test không được đọc ở bước này.

## Giới hạn

- Recall trên test vẫn dưới 80% và giảm khoảng 0,4 điểm so với bộ cũ. Mục tiêu precision 40% chưa đạt.
- Một seed. Các bang validation và test đã được dùng trong những thí nghiệm trước, nên đây không phải tập kiểm định hoàn toàn mới. Bootstrap lấy mẫu theo hồ sơ, không theo bang.
- Người đã được chẩn đoán có thể uống ít đi, nên `ALC_DAYS` có thể phản ánh một phần hệ quả của bệnh. BRFSS là dữ liệu cắt ngang nên không tách được điều này.

## Chạy lại

```
python -m experiments.select_single_features_v2 <prepare|select|curve|plot>   # sau bước prepare bên dưới
python -m experiments.select_features_v2 prepare
python -m experiments.select_features_v2 select
python -m experiments.train_features_v2 fit <catboost|mlp> <0|1|2|final>
python -m experiments.train_features_v2 lock
python -m experiments.train_features_v2 evaluate <validation|test>
```

CatBoost cần `.ml_deps` trong `PYTHONPATH`.
