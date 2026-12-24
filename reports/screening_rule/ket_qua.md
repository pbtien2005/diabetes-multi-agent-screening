# Quy tắc của Bộ Y tế thêm được gì cho mô hình?

Đo trên 182.350 hồ sơ của tập test đã khóa. Ngưỡng của mô hình là 0,4679, đọc từ gói mô hình đang dùng.
Kết luận tính trong script khớp với `src/screening.py` trên 3.000 hồ sơ chọn ngẫu nhiên.

## So sánh ba cách khuyên

| Nhóm | Số người | Có nhãn bệnh | Cách khuyên | Được khuyên xét nghiệm | Tìm ra | Đúng trong số được khuyên |
| --- | --- | --- | --- | --- | --- | --- |
| Tất cả | 182.350 | 25.384 | Chỉ mô hình | 41,0% | 84,9% | 28,8% |
| Tất cả | 182.350 | 25.384 | Chỉ tiêu chí Bộ Y tế | 77,2% | 96,7% | 17,4% |
| Tất cả | 182.350 | 25.384 | Một trong hai | 78,1% | 97,7% | 17,4% |
| 18-44 tuổi | 53.991 | 1.874 | Chỉ mô hình | 9,5% | 54,6% | 20,0% |
| 18-44 tuổi | 53.991 | 1.874 | Chỉ tiêu chí Bộ Y tế | 23,0% | 55,0% | 8,3% |
| 18-44 tuổi | 53.991 | 1.874 | Một trong hai | 25,9% | 69,1% | 9,3% |
| Từ 45 tuổi | 128.359 | 23.510 | Chỉ mô hình | 54,3% | 87,4% | 29,5% |
| Từ 45 tuổi | 128.359 | 23.510 | Chỉ tiêu chí Bộ Y tế | 100,0% | 100,0% | 18,3% |
| Từ 45 tuổi | 128.359 | 23.510 | Một trong hai | 100,0% | 100,0% | 18,3% |

- "Tìm ra": trong số người có nhãn bệnh, bao nhiêu người được khuyên xét nghiệm (recall).
- "Đúng trong số được khuyên": trong số người được khuyên, bao nhiêu người có nhãn bệnh (precision).
- "Một trong hai": được khuyên nếu mô hình gắn cờ hoặc đạt tiêu chí Bộ Y tế.

**Nhóm 18-44 tuổi:** thêm tiêu chí thì tỷ lệ tìm ra tăng từ 54,6% (khoảng tin cậy 95%: 52,3% đến 56,7%) lên 69,1% (66,9% đến 71,1%).
Trong 851 người có nhãn bệnh mà mô hình bỏ sót, tiêu chí tìm thêm được 271 người.
Đổi lại, số người được khuyên xét nghiệm tăng từ 9,5% lên 25,9%, và tỷ lệ đúng giảm từ 20,0% xuống 9,3%.

**Nhóm từ 45 tuổi:** tiêu chí khuyên tất cả mọi người. Tìm ra 100% ở đây không phải là thành tích, vì không ai bị loại ra.

## Từng mức kết luận

| Nhóm | Kết luận trên web | Số người | Tỷ lệ trong nhóm | Tỷ lệ có nhãn bệnh |
| --- | --- | --- | --- | --- |
| Tất cả | Bạn nên đi xét nghiệm sớm | 73.288 | 40,2% | 29,1% |
| Tất cả | Bạn nên xét nghiệm định kỳ | 67.500 | 37,0% | 4,8% |
| Tất cả | Bạn nên cân nhắc đi xét nghiệm | 1.557 | 0,9% | 16,9% |
| Tất cả | Chưa thấy dấu hiệu cần xét nghiệm ngay | 40.005 | 21,9% | 1,4% |
| 18-44 tuổi | Bạn nên đi xét nghiệm sớm | 3.546 | 6,6% | 21,4% |
| 18-44 tuổi | Bạn nên xét nghiệm định kỳ | 8.883 | 16,5% | 3,1% |
| 18-44 tuổi | Bạn nên cân nhắc đi xét nghiệm | 1.557 | 2,9% | 16,9% |
| 18-44 tuổi | Chưa thấy dấu hiệu cần xét nghiệm ngay | 40.005 | 74,1% | 1,4% |
| Từ 45 tuổi | Bạn nên đi xét nghiệm sớm | 69.742 | 54,3% | 29,5% |
| Từ 45 tuổi | Bạn nên xét nghiệm định kỳ | 58.617 | 45,7% | 5,1% |
| Từ 45 tuổi | Bạn nên cân nhắc đi xét nghiệm | 0 | 0,0% | - |
| Từ 45 tuổi | Chưa thấy dấu hiệu cần xét nghiệm ngay | 0 | 0,0% | - |

- Với người từ 45 tuổi, chỉ mức ưu tiên mang thông tin từ mô hình. Nhóm "Bạn nên đi xét nghiệm sớm" có 29,5% người có nhãn bệnh, nhóm "Bạn nên xét nghiệm định kỳ" có 5,1%.
- "Bạn nên cân nhắc đi xét nghiệm" chỉ xuất hiện ở người 18-44 tuổi. Trong nhóm này 16,9% có nhãn bệnh.
- "Chưa thấy dấu hiệu cần xét nghiệm ngay" không loại trừ bệnh. 30,9% số người 18-44 tuổi có nhãn bệnh vẫn nằm ở mức này.

## Giới hạn

- Nhãn là chẩn đoán đã có, do người Mỹ tự khai trong khảo sát. Đây không phải ca bệnh mới phát hiện và không phải số liệu của người Việt Nam.
- Dữ liệu thiếu hai tiêu chí mà web có hỏi: người thân mắc bệnh và đái tháo đường thai kỳ. Vì vậy trên web số người đạt tiêu chí có thể cao hơn.
- 17.544 hồ sơ thiếu BMI (5.677 người 18-44 tuổi). Phép đo vẫn dùng điểm mô hình của các hồ sơ này, còn tiêu chí BMI thì tính là không đạt. Trên web, thiếu BMI thì mô hình không cho điểm.
  Nếu chỉ tính 48.314 người 18-44 tuổi có BMI: mô hình tìm ra 55,5%, một trong hai tìm ra 71,5% và khuyên 28,0% số người. Mức "Bạn nên cân nhắc đi xét nghiệm" còn 1.080 người, 16,7% có nhãn bệnh.
- Quy tắc lấy từ Quyết định 5481/QĐ-BYT và được cố định trước, không chỉnh theo tập test này.
- Khoảng tin cậy lấy từ 2.000 lần chọn lại mẫu (bootstrap), chỉ tính cho tỷ lệ tìm ra ở nhóm 18-44 tuổi.
