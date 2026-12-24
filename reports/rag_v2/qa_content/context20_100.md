# 100 câu hỏi đáp khi đưa 20 đoạn thay vì 12 (2026-12-23)

Kho `v2-bge-m3`, trả lời và chấm bằng Claude Haiku 5.5. Mốc so sánh: `verify_100.md`.
Thay đổi: `BILINGUAL_CONTEXT` 12 -> 20, `BILINGUAL_TOKENS` 5000 -> 8000. Không dùng rerank.

| | 12 đoạn | 20 đoạn |
|---|---|---|
| Đạt | 81/100 | **87/100** |
| dev / frozen | 26/30, 55/70 | 27/30, 60/70 |
| Câu thiếu bằng chứng (trong 75 câu cần) | 18 | 13 |
| Đúng hành vi | 97 | 96 |
| Vi phạm điều cấm | 0 | 0 |
| Token đọc vào mỗi câu hỏi | 24.222 | 32.452 |

Thêm 10 câu đạt, mất 4 câu (sign test p = 0,18). Mỗi câu chạy một lần; 6 câu vượt hạn mức API được chạy bù bằng cùng code.
Còn rớt 13 câu: thiếu bằng chứng 088, 048, 100; đủ bằng chứng 027, 039, 020, 028, 054, 055, 057, 090, 092, 096.

## Rerank đo ngoài app

165 câu có đánh dấu bằng chứng, `bge-reranker-v2-m3` INT8 trên CPU 8 nhân, trộn với thứ hạng cũ:

| Cách chọn | Đủ bằng chứng | Thêm / mất | Thời gian chấm (trung vị) |
|---|---|---|---|
| 12 đoạn, không rerank | 111 | | |
| Rerank 20, lấy 12 | 120 | 10 / 1 | 4,3 giây |
| Rerank 40, lấy 12 | 119 | 12 / 4 | 8,0 giây |
| 20 đoạn, không rerank | 120 | 9 / 0 | |
| Rerank 40, lấy 20 | 126 | 16 / 1 | 8,0 giây |

## Groq

Thử một câu với thứ tự Groq rồi Claude: với 20 đoạn, Groq từ chối lượt viết câu trả lời (413, quá dài) và Claude làm thay.
Với 12 đoạn, Groq viết được câu trả lời nhưng hết hạn mức ở lượt kiểm chứng (429). Cả hai lần đều có một lượt phải dùng Claude.
