# Truy vấn mới: viết lại câu hỏi và tìm riêng Việt–Anh

Đo ngày 22/12/2026 trên 52 câu dev có đáp án, kho `v2-expand100`, bằng code trong app (`search_bilingual`).
Câu viết lại do Groq `openai/gpt-oss-120b` tạo: [groq_rewrites_dev.json](groq_rewrites_dev.json). Không gọi Claude. 70 câu khóa chưa chạy.

Số câu có đủ bằng chứng:

| Bộ dev | Trước (8 đoạn) | Mới, LLM lỗi (12 đoạn) | Mới, có viết lại (12 đoạn) |
|---|---|---|---|
| qa_content_v1 | 7/22 | 14/22 | 17/22 |
| independent_v1 | 4/10 | 6/10 | 6/10 |
| confirmation_v1 | 4/8 | 5/8 | 6/8 |
| confirmation_v2 | 0/12 | 6/12 | 7/12 |
| Tổng | 15/52 | 31/52 | 36/52 |

- Có viết lại, chỉ lấy 8 đoạn: vẫn 36/52.
- Độ dài văn bản đưa cho LLM: trung vị 2.346 -> 2.981 token.
- Hai chỗ dành cho đồ thị được chọn khi xem kết quả dev, nên cần xác nhận lại trên bộ khóa.
- Đây là điểm tìm tài liệu, chưa phải điểm câu trả lời.
