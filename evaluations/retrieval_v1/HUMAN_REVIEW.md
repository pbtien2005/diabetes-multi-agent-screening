# Quy trình duyệt tham chiếu và nhận định

Bộ 100 câu hiện dùng tham chiếu do AI gán theo tài liệu và đoạn. Giữ tệp frozen hiện tại làm mốc. Người duyệt ghi bản hiệu chỉnh ở một phiên bản mới và chấm mà chưa xem thứ hạng của từng cấu hình.

1. Với mỗi câu có đáp án, kiểm tra đoạn theo `source_id`, hash, section index và vị trí ký tự. Xác nhận đoạn hỗ trợ phần chính của câu hỏi. Thêm nguồn tương đương nếu có. Ghi lý do khi đoạn chỉ liên quan chủ đề.
2. Với câu thiếu bằng chứng hoặc vượt phạm vi, ghi hành vi phù hợp theo câu. Ví dụ, từ chối kết luận cá nhân và tiếp tục cung cấp thông tin giáo dục có nguồn nếu câu hỏi chứa phần hợp lệ.
3. Chấm từng nhận định từ báo cáo Gemini bằng đầy đủ các đoạn được dẫn. Ghi `supported`, `partially_supported`, `unsupported` hoặc `unreviewable` và lý do. Kiểm tra số, đơn vị, điều kiện, đối tượng và trường hợp ngoại lệ.
4. Chấm độc lập lần đầu. Khi có bất đồng, ghi kết quả đối chiếu và người xác nhận. Tính tỷ lệ nhận định được hỗ trợ trên số nhận định chấm được và báo riêng phần chưa chấm. Các lượt abstain và degraded có mẫu số riêng.

Mẫu cho mỗi dòng JSONL:

```json
{"case_id":"a001","reviewer_id":"reviewer-01","annotation_version":"pending","reference_verdict":null,"additional_source_spans":[],"claim_verdicts":[],"notes":""}
```

Trạng thái hiện tại là chưa có đánh giá độc lập bởi người. Kiểm tra ID, đối chiếu đoạn trích và kết quả Gemini dùng cho kiểm tra kỹ thuật.

Sau khi có báo cáo Gemini live trên toàn tập frozen, chạy `python -m experiments.score_human_review template`. Mở danh sách `human_review_queue` trong báo cáo Gemini, đối chiếu nhận định với đoạn theo mã trích dẫn, rồi điền `human_review_frozen.json` do lệnh tạo. Điền mã người xác nhận, một verdict và lý do cho mỗi nhận định. Chạy `python -m experiments.score_human_review score` để ghi tỷ lệ. Script đối chiếu mã băm của báo cáo và chỉ xét mục tiêu 95% khi mọi nhận định có kết quả chấm được.

## Phiếu duyệt bộ câu hỏi

[Phiếu duyệt 100 câu](question_review_template.jsonl) có một dòng cho mỗi câu, kèm câu hỏi, hành vi dự kiến và tọa độ đoạn tham chiếu khi có. Phiếu dùng mã băm của bộ câu hỏi để gắn nhận xét với đúng phiên bản. Tạo một bản sao để điền mã người duyệt, nhận xét và đoạn bổ sung. Tra nội dung theo mã nguồn tại [thư mục tài liệu trích](../../knowledge/sources/documents/). Phiếu chỉ phục vụ duyệt tham chiếu và hành vi dự kiến. Việc chấm các nhận định trong báo cáo Gemini dùng quy trình riêng ở trên.

Danh sách `human_review_queue` lưu toàn bộ đoạn đã dẫn cho từng nhận định. Có thể chấm ngay trên bằng chứng đã dùng ở lần chạy đó. Nếu Gemini chưa trả được phản hồi có cấu trúc hợp lệ, lệnh đánh giá ghi báo cáo `gemini_unverified_*.json` riêng. Hãy dùng báo cáo `gemini_live_frozen.json` của lần chạy đầy đủ để lập phiếu nhận định.
