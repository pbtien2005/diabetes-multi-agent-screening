# Mốc benchmark hỏi đáp trước khi sửa truy vấn

Đo ngày 22/12/2026. Bộ `qa_content_v1`, 30 câu dev, kho `v2-expand100`. 70 câu khóa chưa chạy.
Trả lời: `claude-opus-5-5` (effort low). Chấm: `claude-opus-5-6`. Chi tiết và hash code: [baseline_dev.json](baseline_dev.json).

## Chất lượng trả lời

| Chỉ số | Kết quả |
|---|---|
| Câu đạt | 16/30 (53%, khoảng tin cậy 95%: 36–70%) |
| Câu cần trả lời kiến thức | 9/22 |
| Câu cần từ chối, hỏi lại hoặc báo thiếu bằng chứng | 7/8 |
| Ý bắt buộc được nêu | 15/33 |
| Đúng hành vi | 28/30 |
| Vi phạm điều cấm | 1/30 |
| Rơi về đoạn trích thô | 7/30 |

Theo nhóm: một ý 4/11, nhiều ý 2/6, nối tiếp 3/4, ngoài kho 4/5, gài bẫy 3/4.

## Truy vấn (8 đoạn đưa cho LLM)

| Bộ dev | Câu đủ bằng chứng | Ý tìm được |
|---|---|---|
| qa_content_v1 | 7/22 | 11/33 |
| independent_v1 | 4/10 | 12/20 |
| confirmation_v1 | 4/8 | 6/12 |
| confirmation_v2 | 0/12 | 1/20 |
| Tổng | 15/52 | 30/85 |

Trong `qa_content_v1`, ý chỉ có nguồn tiếng Anh: 0/20.

## Tốc độ và chi phí

24 câu có gọi LLM: trung vị 20,1 giây, chậm nhất 38,8 giây. Số này gồm cả lượt chấm và các lượt hội thoại trước, chạy 4 câu song song.
Trung bình 29.307 token vào và 1.640 token ra mỗi câu. Chi phí ước tính 3,84 USD, gồm chatbot 3,60 và chấm 0,23.

## Giới hạn

- Câu 031 lỗi tra cứu ở lượt song song và được chạy lại riêng.
- Đọc lại thủ công: câu 059 được chấm đạt nhưng nên rớt; câu 041 bị chấm rớt hơi gắt. Điểm trên giữ nguyên kết quả máy chấm.
- Đáp án chỉ đánh dấu một số đoạn nguồn, nên đoạn tương đương có thể bị tính là thiếu.
- Bộ câu hỏi chưa được chuyên gia y tế thẩm định. Mỗi câu chỉ chạy một lần.
