# Mỗi yếu tố làm điểm của mô hình thay đổi thế nào?

Đo trên 163.202 hồ sơ của tập validation mà web chấm điểm được, trong tổng số 182.344. Không dùng tập test.
Câu nào người trả lời để trống thì vẫn giữ là "Chưa rõ".
Số liệu khớp với cách web tính cho từng người trên 200 hồ sơ chọn ngẫu nhiên.

## Cách so sánh mới rõ hơn cách cũ

Mỗi ô là tỷ lệ người có yếu tố mà mô hình cho điểm cao hơn vì yếu tố đó.

| Yếu tố | Số người có | Cách cũ: chuyển thành "Chưa rõ" | Cách mới: so với câu trả lời không có yếu tố |
| --- | --- | --- | --- |
| BMI từ 23 trở lên | 134.306 | 45,2% | 92,6% |
| Không tập thể dục trong 30 ngày qua | 38.469 | 58,2% | 76,2% |
| Đang hút thuốc | 18.842 | 27,8% | 21,9% |
| Tăng huyết áp | 66.885 | 84,6% | 100,0% |
| Cholesterol cao | 60.269 | 98,2% | 98,4% |
| Bệnh tim mạch | 14.011 | 67,5% | 91,0% |
| Từ 45 tuổi trở lên | 115.167 | 41,9% | 92,2% |
| Bệnh thận | 7.708 | 90,9% | 99,9% |

- Cách cũ giả sử một câu trả lời là "Chưa rõ". Cách mới so với một người trả lời giống hệt nhưng không có yếu tố đó.
- Mốc so sánh: BMI 22, 35 tuổi, có tập thể dục, chưa từng hút thuốc, và "Không" với các bệnh còn lại.
- Chỉ tính là "tăng điểm" khi chênh lệch lớn hơn 0,05 trên thang logit.

## Theo nhóm tuổi

| Yếu tố | 18-44 tuổi: số người | 18-44 tuổi: làm tăng điểm | Từ 45 tuổi: số người | Từ 45 tuổi: làm tăng điểm |
| --- | --- | --- | --- | --- |
| BMI từ 23 trở lên | 37.496 | 79,3% | 96.810 | 97,7% |
| Không tập thể dục trong 30 ngày qua | 8.000 | 50,2% | 30.469 | 83,0% |
| Đang hút thuốc | 5.891 | 31,0% | 12.951 | 17,7% |
| Tăng huyết áp | 7.882 | 100,0% | 59.003 | 100,0% |
| Cholesterol cao | 7.031 | 100,0% | 53.238 | 98,2% |
| Bệnh tim mạch | 605 | 92,2% | 13.406 | 91,0% |
| Từ 45 tuổi trở lên | 0 | - | 115.167 | 92,2% |
| Bệnh thận | 548 | 99,5% | 7.160 | 100,0% |

## Mỗi người có bao nhiêu yếu tố

| Nhóm | Không có yếu tố | 1 yếu tố | 2 yếu tố | Từ 3 yếu tố |
| --- | --- | --- | --- | --- |
| Bị gắn cờ | 1 (0,0%) | 423 (0,6%) | 5.303 (7,9%) | 61.314 (91,5%) |
| Không bị gắn cờ | 7.056 (7,3%) | 27.668 (28,8%) | 32.091 (33,4%) | 29.346 (30,5%) |

## Những điều web không được biến thành lời khuyên

- **Lâu không đi khám:** 99,7% trong 15.784 người chưa khám từ 2 năm trở lên có điểm thấp hơn so với khi khám trong 1 năm.
- **Uống rượu bia từ 8 ngày mỗi tháng:** 98,3% trong 20.296 người có điểm thấp hơn so với khi không uống.
- **Đang hút thuốc:** mô hình chỉ tăng điểm cho 21,9% trong 18.842 người hút thuốc, dù tài liệu y khoa coi đây là yếu tố nguy cơ.

Đây là mối liên quan trong khảo sát, không phải nguyên nhân. Vì vậy lời khuyên trên web chỉ lấy từ tài liệu y khoa.

## Vì sao web không nói "yếu tố quan trọng nhất"

Yếu tố đứng đầu phụ thuộc vào cách so sánh:

- Trên 300 người bị gắn cờ chọn ngẫu nhiên, có từ 2 yếu tố, yếu tố đứng đầu trùng với giá trị Shapley ở 60,0% số người.
- Trên 66.617 người như vậy, khi đổi mốc sang BMI 22,9 và 44 tuổi, yếu tố đứng đầu giữ nguyên ở 79,5% số người.
- Hướng tăng hay giảm ổn định hơn: trùng với Shapley ở 89,9% số lần so sánh.

Vì vậy web chỉ nói yếu tố có làm tăng điểm hay không.

## Giới hạn

- Dữ liệu không có câu hỏi về người thân mắc bệnh, đái tháo đường thai kỳ và kết quả xét nghiệm trước. Mô hình không dùng ba câu này nên không đo được.
- Dữ liệu là câu trả lời tự khai của người Mỹ, không phải số liệu của người Việt Nam.
- Phép đo cho biết mô hình phản ứng thế nào, không cho biết yếu tố gây bệnh hay thay đổi yếu tố sẽ giảm nguy cơ bao nhiêu.
- Khi đổi một câu trả lời và giữ các câu khác, có thể tạo ra tổ hợp hiếm gặp ngoài đời.
- Giá trị Shapley được ước lượng bằng 300 thứ tự ngẫu nhiên cho mỗi người, so với người không có nhãn bệnh (hạt giống 2025).
