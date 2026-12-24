# Đánh giá mục tiêu recall 80% và precision 40%

Điều kiện đạt là cả hai chỉ số cùng đạt tại một ngưỡng, trên cùng tập hồ sơ. Những số đang dùng làm mốc trong yêu cầu là kết quả test của HGB vòng 1. Các kết quả mới dưới đây thuộc validation gồm 49.950 hồ sơ, 7.581 dương tính và 554 dương tính từ 18–44 tuổi.

## Khoảng cách đến mục tiêu

Quét mọi ngưỡng thực tế trên 34 dãy điểm (gồm các mô hình cũ, tổ hợp và thí nghiệm trọng số). Trên validation, precision cao nhất với recall ≥80% là 31,19%, thuộc tổ hợp CatBoost mở rộng và HGB tăng trọng số trẻ. Recall cao nhất với precision ≥40% là 55,12%, thuộc CatBoost mở rộng. Hai cực trị này đến từ hai ngưỡng và hai cấu hình khác nhau. Đây là kiểm tra khả thi trên các điểm hiện có, không phải giới hạn lý thuyết của BRFSS.

## Ngưỡng chọn trước khi áp dụng cho validation

Huấn luyện HGB với trọng số bổ sung 1, 1,5 hoặc 2 cho nhãn dương tính ở nhóm trẻ. Với mỗi cấu hình, tạo điểm ngoài mẫu của train từ 5 fold theo bang. Chọn ngưỡng có precision cao nhất khi recall ≥80% trên các điểm train ngoài mẫu. Fit bộ hiệu chỉnh logistic trên log-odds của các điểm đó. Fit lại HGB trên toàn bộ train, áp dụng nguyên ngưỡng và bộ hiệu chỉnh cho bảy bang validation. Hiệu chỉnh đơn điệu giữ nguyên kết quả gắn cờ khi chuyển ngưỡng tương ứng. Các địa phương validation đã từng được sử dụng để so sánh cấu hình, đây vẫn là đánh giá phát triển.

| Hệ số | Recall | Precision | Recall 18–44 | Precision 18–44 | Brier hiệu chỉnh |
|---|---:|---:|---:|---:|---:|
| 1 | 80,57% | 30,76% | 32,31% | 22,32% | 0,1061 |
| 1,5 | 80,31% | 30,59% | 41,34% | 19,74% | 0,1063 |
| 2 | 80,53% | 30,43% | 49,82% | 17,98% | 0,1067 |

Mốc xác suất hằng sử dụng tỷ lệ dương tính train và đạt Brier 0,1287 trên validation. Cả ba cấu hình đều có Brier nhỏ hơn mốc này ở từng bang. Đường hiệu chỉnh theo 10 nhóm điểm nằm gần đường chéo trên validation gộp. Xác suất ước tính gắn với nhãn chẩn đoán tự khai trong khảo sát. Độ phù hợp ở nhóm điểm thưa hoặc từng nhóm tuổi cần được xác minh riêng.

## Độ ổn định

Với hệ số 2, recall từng bang từ 76,76% đến 84,13%, precision từ 25,47% đến 34,84%. Recall trẻ từ 30,30% đến 57,38%, precision trẻ từ 10,00% đến 22,95%. Khoảng percentile 95% của chỉ số gộp khi bootstrap theo cụm bang là 78,54–82,76% cho recall, 28,23–33,15% cho precision, 43,84–54,35% cho recall trẻ, 15,30–20,49% cho precision trẻ. Bootstrap lấy lại bảy bang có hoàn lại 5.000 lần, giữ mô hình cố định. Đây là khoảng thăm dò với ít cụm, chưa bao gồm sai số do lựa chọn mô hình hoặc huấn luyện lại.

## Quyết định thực nghiệm

Giữ cặp mục tiêu 80%/40% làm tiêu chí nghiệm thu. Hệ số 1,5 là phương án trung gian nếu cần tăng nhận diện ở nhóm trẻ. Bản hiện tại chưa đạt precision yêu cầu. Bước phát triển hợp lý là đánh giá tín hiệu đầu vào mới có thể thu trước đánh giá, ưu tiên biến có độ phủ tốt và ý nghĩa nhãn rõ ràng. Chốt tiêu chí recall/precision cho nhóm trẻ trước lần đánh giá độc lập. Các ngưỡng và mô hình thử ở đây chỉ phục vụ nghiên cứu.

Tái lập bằng `python -m experiments.benchmark_80_40`. Xem [các ngưỡng khả thi](frontier.csv), [kết quả ngưỡng đã chốt](locked.csv), [từng bang](by_state.csv), [khoảng ước lượng](uncertainty.csv) và [biểu đồ hiệu chỉnh](calibration.png).
