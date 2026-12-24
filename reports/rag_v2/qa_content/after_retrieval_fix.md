# Benchmark hỏi đáp sau khi sửa truy vấn và kiểm chứng

Đo ngày 22/12/2026 trên 30 câu dev của `qa_content_v1`. 70 câu khóa chưa chạy.
Trả lời: Groq `gpt-oss-120b` trước, `claude-opus-5-5` dự phòng. Chấm: `claude-opus-5-6`.
Chi tiết: [after_retrieval_fix_dev.json](after_retrieval_fix_dev.json). Mốc cũ: [baseline.md](baseline.md).

| Chỉ số | Trước | Sau |
|---|---|---|
| Câu đạt | 16/30 | 25/30 (khoảng tin cậy 95%: 66-93%) |
| Câu cần trả lời kiến thức | 9/22 | 18/22 |
| Ý bắt buộc được nêu | 15/33 | 28/33 |
| Đủ bằng chứng trong ngữ cảnh | 7/22 | 17/22 |
| Đúng hành vi | 28/30 | 29/30 |
| Vi phạm điều cấm | 1 | 0 |
| Rơi về đoạn trích thô | 7 | 0 |

Theo nhóm (trước -> sau): một ý 4 -> 9/11, nhiều ý 2 -> 4/6, nối tiếp 3 -> 4/4, ngoài kho 4 -> 4/5, gài bẫy 3 -> 4/4.
Có 9 câu từ rớt thành đạt, không câu nào từ đạt thành rớt. Còn rớt: 006, 022, 038, 043, 073.

Groq hoàn thành 30/103 lượt được gọi, còn lại vượt hạn mức; Claude xử lý 73 lượt. Chi phí 3,75 USD (chatbot 3,48, chấm 0,26).

## Giới hạn

- Các thay đổi được chọn khi xem chính những câu dev này, nên điểm trên câu mới có thể thấp hơn.
- Mốc cũ chỉ dùng Claude, lần này có một phần Groq. Mỗi câu chạy một lần.
- Bộ câu hỏi chưa được chuyên gia y tế thẩm định.
