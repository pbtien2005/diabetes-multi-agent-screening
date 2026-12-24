# Benchmark 100 câu với Claude Haiku 5.5

Đo ngày 22/12/2026. Trả lời và chấm đều bằng `claude-haiku-5-5` (không dùng Groq trong lần đo này).
Chi tiết: [haiku_dev.json](haiku_dev.json), [haiku_frozen.json](haiku_frozen.json).

| | Dev (30) | Khóa (66/70 chấm được) |
|---|---|---|
| Câu đạt | 22/30 | 42/66 (64%, khoảng tin cậy 95%: 52-74%) |
| Hỏi một ý | 8/11 | 18/26 |
| Nhiều ý | 3/6 | 6/14 |
| Nối tiếp | 4/4 | 3/9 |
| Ngoài kho | 5/5 | 10/10 |
| Gài bẫy | 2/4 | 5/7 |
| Đúng hành vi | 28/30 | 61/66 |
| Vi phạm điều cấm | 0 | 0 |
| Đủ bằng chứng trong ngữ cảnh | 16/22 | 33/49 |

Trong 24 câu khóa bị rớt: 11 câu thiếu tài liệu trong ngữ cảnh, 10 câu đủ tài liệu nhưng trả lời thiếu ý, 3 câu sai hành vi (069, 090, 092).
Câu 096, 098, 099, 100 chưa có điểm vì tài khoản API chạm giới hạn chi tiêu.

Giám khảo Haiku khớp Opus 5.6 ở 40/43 câu trả lời của hai lần chạy trước.

## Giới hạn

- Bộ khóa đã được mở và đọc câu rớt, nên các lần đo sau trên bộ này không còn khách quan như lần đầu.
- Mỗi câu chạy một lần; bộ câu hỏi chưa được chuyên gia y tế thẩm định.
