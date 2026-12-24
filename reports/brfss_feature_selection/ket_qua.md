# Feature quan trọng trên BRFSS gộp ba năm

Đã tạo train gồm 818,419 hồ sơ thuộc năm 2021, 2023, 2025 và chỉ các bang train đã chốt. Validation gồm 49,950 hồ sơ 2025 thuộc bảy bang riêng. Mục tiêu giữ nhãn chẩn đoán đái tháo đường tự khai, mã 1 so với mã 3/4 của DIABETE4. Chỉ số là chỉ số dự đoán trên hồ sơ, không áp trọng số suy rộng dân số.

## Cách đo

HGB dùng 200 vòng, 63 nút lá, learning rate 0,05, cân bằng lớp và trọng số bổ sung 1,5 cho ca dương tính 18–44 tuổi. Cột có mã thiếu được xử lý đúng từng codebook. Chỉ số năm, bang và mã nguồn là metadata.

Mô hình đầy đủ 22 biến được fit trên train gộp. Với mỗi biến, xáo trộn giá trị giữa các hồ sơ cùng bang validation, lặp năm lần. Vì xáo trộn trong bang, thứ hạng đo mức phụ thuộc còn lại sau khi giữ phân bố feature theo bang. Tính mức giảm AP toàn tập, AP trong nhóm tuổi gốc 18–44 và từng bang. Giá trị giảm AP dương lớn nghĩa là mô hình phụ thuộc nhiều vào biến đó. Độ lệch chuẩn thể hiện dao động giữa các lần xáo trộn, khác với khoảng tin cậy tổng quát.

Nhóm hút thuốc được xáo trộn chung SMOKE100 và _SMOKER3 bằng cùng thứ tự tráo để giữ quan hệ nội bộ. Cũng thử các nhóm tiền sử tim mạch và thông tin xã hội. Không cộng các mức quan trọng thành phần trăm đóng góp. Các biến tương quan có thể thay thế thông tin cho nhau. Mức quan trọng phụ thuộc mô hình, tập đánh giá và metric. [Phương pháp scikit-learn](https://scikit-learn.org/stable/modules/permutation_importance.html)

## Thứ hạng

| Biến | Ý nghĩa | AP giảm toàn tập (điểm %) | Độ lệch chuẩn | AP giảm nhóm trẻ (điểm %) | Bang có AP giảm dương |
|---|---|---:|---:|---:|---:|
| GENHLTH | Sức khỏe tự đánh giá | 4.536 | 0.146 | 3.565 | 7/7 |
| BMI | Chỉ số khối cơ thể | 3.722 | 0.161 | 2.923 | 7/7 |
| BPHIGH6 | Tiền sử tăng huyết áp | 2.764 | 0.205 | 2.689 | 7/7 |
| _AGE80 | Tuổi | 2.675 | 0.143 | 3.438 | 7/7 |
| CHCKDNY2 | Tiền sử bệnh thận | 1.989 | 0.173 | 0.106 | 7/7 |
| TOLDHI3 | Tiền sử cholesterol cao | 1.846 | 0.225 | 3.153 | 7/7 |
| CHECKUP1 | Thời gian từ lần khám định kỳ | 1.169 | 0.152 | 1.658 | 7/7 |
| SEXVAR | Giới tính khảo sát | 0.517 | 0.061 | 0.038 | 7/7 |
| EMPLOY1 | Tình trạng việc làm | 0.363 | 0.099 | 0.227 | 7/7 |
| EXERANY2 | Vận động 30 ngày | 0.287 | 0.051 | 0.089 | 7/7 |
| EDUCA | Học vấn | 0.239 | 0.082 | 0.218 | 6/7 |
| CVDINFR4 | Tiền sử nhồi máu cơ tim | 0.235 | 0.031 | 0.004 | 6/7 |
| INCOME3 | Nhóm thu nhập | 0.206 | 0.055 | 0.536 | 6/7 |
| DIFFWALK | Khó đi lại | 0.118 | 0.057 | 0.120 | 6/7 |
| MENTHLTH | Ngày sức khỏe tinh thần kém | 0.112 | 0.028 | 0.165 | 5/7 |
| MARITAL | Hôn nhân | 0.103 | 0.027 | 0.075 | 7/7 |
| _SMOKER3 | Tình trạng hút thuốc | 0.089 | 0.022 | -0.008 | 6/7 |
| PHYSHLTH | Ngày sức khỏe thể chất kém | 0.079 | 0.037 | -0.032 | 7/7 |
| CVDCRHD4 | Tiền sử bệnh mạch vành | 0.056 | 0.025 | -0.155 | 5/7 |
| SMOKE100 | Từng hút ít nhất 100 điếu | 0.039 | 0.028 | 0.006 | 5/7 |
| CVDSTRK3 | Tiền sử đột quỵ | 0.037 | 0.011 | -0.057 | 3/7 |
| MEDCOST1 | Khó tiếp cận khám do chi phí | -0.013 | 0.011 | -0.031 | 2/7 |

Toàn bộ số liệu từng lần và từng bang có tại permutation_repeats.csv, permutation_summary.csv. Một biến có ảnh hưởng lớn ở nhóm trẻ hoặc ở một số bang cần được xem xét trước khi loại, kể cả khi mức giảm toàn tập nhỏ. Tiền sử bệnh, số ngày sức khỏe kém và khám định kỳ có thể phản ánh thông tin sau chẩn đoán; thứ hạng này mô tả tín hiệu cho nhãn khảo sát đang dùng.

## Xác nhận bằng huấn luyện lại

Đã huấn luyện lại ba bộ bỏ nhóm và ba bộ top-k. Mỗi cấu hình học bộ hiệu chỉnh và ngưỡng từ dự đoán ngoài mẫu của ba fold train theo bang, cùng bang luôn thuộc cùng fold qua mọi năm. Ngưỡng tối đa precision với recall ngoài mẫu ≥80%, sau đó áp dụng nguyên ngưỡng cho validation.

| Cấu hình | Biến | AP | Precision tại ngưỡng train | Recall | Recall trẻ | Precision trẻ | Precision@recall≥80% trên validation |
|---|---:|---:|---:|---:|---:|---:|---:|
| full22 | 22 | 0.4394 | 31.77% | 80.39% | 47.11% | 21.88% | 32.02% |
| drop_smoking | 20 | 0.4381 | 31.66% | 80.27% | 47.47% | 21.84% | 31.78% |
| drop_cardiovascular | 19 | 0.4372 | 31.70% | 80.36% | 46.39% | 21.31% | 31.86% |
| drop_social | 18 | 0.4348 | 31.57% | 80.56% | 48.19% | 21.14% | 31.69% |
| top10 | 10 | 0.4316 | 31.35% | 80.74% | 48.38% | 21.14% | 31.65% |
| top15 | 15 | 0.4364 | 31.70% | 80.44% | 46.57% | 21.45% | 31.79% |
| top20 | 20 | 0.4384 | 31.75% | 80.58% | 48.01% | 21.88% | 32.04% |

Cột cuối là mức precision cao nhất nếu quét lại ngưỡng trên validation với recall ≥80%, phục vụ đối chiếu. Các cột precision/recall trước đó là kết quả tại ngưỡng đã học từ train. Ngưỡng vận hành được lưu trong bundle của từng cấu hình.

Quy tắc chọn đặt trước trong manifest là giữ bộ nhỏ nhất có AP giảm ≤0,005, precision giảm ≤0,005, recall trẻ giảm ≤0,02, recall chung ≥80%, và mức giảm AP ở bang yếu nhất ≤0,01 so với đầy đủ. Nếu mọi bộ rút gọn đều thất bại, giữ 22 biến. Kết quả chọn là **top15** với **15 biến**.

Danh sách được chọn là GENHLTH, BMI, BPHIGH6, _AGE80, CHCKDNY2, TOLDHI3, CHECKUP1, SEXVAR, EMPLOY1, EXERANY2, EDUCA, CVDINFR4, INCOME3, DIFFWALK, MENTHLTH.

Quy tắc trên lựa chọn bộ biến đủ gần đối chứng theo dung sai thực nghiệm, chưa phải chứng minh thống kê về tính tương đương. Thứ hạng và top-k cùng dựa trên validation đã dùng nhiều vòng. Bảng ablation_by_state.csv cho phép xem độ ổn định của AP qua bảy địa bàn.

## Đánh giá sau chọn

Chỉ mô hình đã chọn được chấm test 2025 sau khi ghi selected.json. Tập này đã được xem ở vòng phát triển trước đây, nên kết quả là mốc so sánh đã biết. Test có 50,387 hồ sơ, precision 29.74%, recall 77.47%, recall trẻ 44.31%, precision trẻ 20.23%. Các metric và mã băm mô hình/tập test nằm ở selected_test.json.

## Tái lập và bàn giao

```powershell
python -m experiments.select_brfss_features
python -m experiments.report_brfss_selection
```

Train/validation/test gộp nằm tại data/processed/brfss_multiyear. Mỗi dòng có survey_year, _STATE và source_row làm khóa metadata. Mỗi mô hình lưu bundle gồm bộ phân loại, bộ hiệu chỉnh, ngưỡng và danh sách cột. Các checkpoint ngoài mẫu cho phép tiếp tục khi code và dữ liệu khớp manifest. Các kiểm tra xác minh lại số hồ sơ, nhãn và 11 biến đánh giá với split 2025 gốc, kiểm tra địa bàn tách biệt, tính duy nhất khóa nguồn, tải lại bảy mô hình, và số lần hoán vị. Biểu đồ ở permutation_importance.png.

Phân tích này chọn biến trên mô hình huấn luyện ba năm. Tác dụng riêng của việc tăng số dòng cần thí nghiệm một năm và ba năm với cùng tập cột, mô hình và người đánh giá theo kế hoạch gộp.
