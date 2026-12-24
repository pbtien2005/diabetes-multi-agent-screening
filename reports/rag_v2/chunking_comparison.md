# So sánh cách chia đoạn và mô hình mã hóa (đo ngày 23/12/2026)

165 câu có đánh dấu bằng chứng (52 dev, 113 frozen), 12 đoạn mỗi câu, cùng luồng tìm kiếm. Con số là số câu có đủ bằng chứng.
Kết quả từng câu: [chunking_comparison.csv](chunking_comparison.csv).

| Cách chia | Mô hình | Trần | Dev | Frozen | Tổng |
|---|---|---:|---:|---:|---:|
| Theo độ dài | e5-small | 340 | 38 | 54 | 92 |
| Theo mục | e5-small | 340 | 36 | 55 | 91 |
| Theo độ dài | bge-m3 | 340 | 40 | 66 | 106 |
| **Theo mục (đang dùng)** | **bge-m3** | **340** | **41** | **67** | **108** |
| Theo mục | bge-m3 | 600 | 39 | 67 | 106 |

- Đổi mô hình, cùng cắt theo mục: thêm 24 câu, mất 7 câu (sign test p = 0,003).
- Đổi cách chia, cùng bge-m3: thêm 5, mất 3 (p = 0,73).
- Trần 600 thay cho 340: thêm 1, mất 3 (p = 0,63). Văn bản đưa cho mô hình ngôn ngữ dài hơn: trung vị 2.731 so với 2.228 token (frozen).
- Số đoạn bị cắt giữa câu giảm từ 132 xuống 1 khi chuyển sang chia theo mục.

Đây là phép thử trước khi tạo kho `v2-bge-m3`, chạy bằng script tạm nên không có lệnh chạy lại trong dự án.
