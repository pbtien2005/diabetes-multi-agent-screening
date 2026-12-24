# 100 câu hỏi đáp sau khi sửa bước kiểm chứng (2026-12-23)

Kho `v2-bge-m3`, trả lời và chấm bằng Claude Haiku 5.5. Mốc so sánh: `bge_m3_100.md`.

| | Trước | Lượt 1 | Lượt 2 (bản cuối) |
|---|---|---|---|
| Đạt | 72/100 | 76/100 | **81/100** |
| dev / frozen | 23/30, 49/70 | 23/30, 53/70 | 26/30, 55/70 |
| Câu bị bỏ ý / số ý bị bỏ | 12 / 15 | 3 / 3 | 5 / 5 |
| Câu có lỗi con số | 7 | 0 | 0 |
| Câu hiện đoạn trích thay câu trả lời | 1 | 4 | 0 |
| Vi phạm điều cấm | 1 | 1 | 0 |

So với trước, bản cuối thêm 14 câu đạt và mất 5 câu (sign test p = 0,06). Lượt 1 dùng bản chưa có mục 5 bên dưới.
Bộ frozen không còn là bộ kín: các lỗi được tìm từ chính những câu rớt trong 100 câu này.
8 trong 19 câu rớt thiếu bằng chứng trong ngữ cảnh.

## Thay đổi

1. Con số của một ý chỉ cần có trong đoạn được trích, gồm tiêu đề và câu dẫn. "5,7" bằng "5.7", "100g" bằng "100 g". Kiểm quan hệ graph vẫn dùng luật chặt cũ.
2. Bỏ kiểm đơn vị bằng code cho hỏi đáp; ở mức đoạn, luật này loại nhầm 3 trong 237 ý đã được duyệt.
3. Chỉ viết lại ý bị loại, kèm số bị thiếu, đoạn có số đó hoặc lý do của bước kiểm chứng. Ý đã duyệt không bị kiểm lại.
4. AI bác hết các ý thì báo thiếu bằng chứng. Lỗi dịch vụ thì hiện đoạn trích kèm lời báo chưa tạo được câu trả lời.
5. Lý do dài quá 300 ký tự hoặc quá nhiều trích dẫn thì được cắt bớt; trước đây cả phản hồi bị bỏ.

## Thử số sai

Đổi một con số trong ý đã duyệt, 181 lượt chấm được: luật cũ + AI bắt 179, luật mới + AI bắt 176, riêng AI bắt 176.
Năm số lọt gồm "3,9 mmol/L" đổi thành "1 mmol/L" và "50 g" đổi thành "100 g". Chênh 3 lượt (p = 0,25).
64 lượt gọi hỏng của lần chạy đầu được chạy bù với nhịp chậm hơn.
