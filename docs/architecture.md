# Kiến trúc và giao tiếp giữa các agent

```mermaid
flowchart TD
    UI["Streamlit · localhost:8501"] --> API["FastAPI · localhost:8000"]
    API --> P["ProfileAgent · kiểm tra schema và số trường"]
    P -->|Thiếu dữ liệu| N["needs_input"]
    P -->|Đủ dữ liệu| M["PredictionAgent"]
    P -->|Đủ dữ liệu| K["KnowledgeAgent"]
    M --> B["MLP 19 biến · điểm thô, ngưỡng, cờ, hiệu chỉnh"]
    K --> D["RAG v2 · vector bge-m3, BM25, đồ thị tri thức"]
    B --> R["ReportAgent · ghép số và bằng chứng"]
    D --> R
    R --> V["VerificationAgent · ID, câu trích, ngữ nghĩa"]
    V -->|Tối đa một lần| R
    V --> O["Báo cáo và bộ nhớ phiên"]
    O --> UI
```

LangGraph chạy PredictionAgent và KnowledgeAgent song song, rồi hội tụ trước ReportAgent. ProfileAgent kiểm tra trường dữ liệu và chấp nhận null. PredictionAgent đọc đúng 19 biến, trả đối tượng bất biến và tính độ nhạy cục bộ theo từng trường. Điểm và ngưỡng được render từ giá trị model. Nhánh tri thức nhận chủ đề truy xuất thay cho các số đầu vào của hồ sơ. Câu hỏi được đưa vào luồng dưới dạng dữ liệu.

Kho `v2-bge-m3` gồm 100 tài liệu, 883 đoạn, 261 khái niệm và 667 quan hệ, được kiểm tra hash khi tải. Neo4j là tùy chọn. Khi Neo4j không chạy, đồ thị được đọc từ tệp của kho. Với câu hỏi, KnowledgeAgent viết lại câu hỏi, tách ý, dịch sang tiếng Anh, tìm riêng theo từng ngôn ngữ và đưa tối đa 20 đoạn (8.000 token). Với hồ sơ, nhánh này lấy 8 đoạn. VerificationAgent đối chiếu con số, câu trích và nội dung từng ý. Mô hình ngôn ngữ được gọi theo thứ tự trong `LLM_PROVIDER`, hiện là Groq rồi Claude Haiku 5.5. API trả 504 nếu công việc vượt thời hạn.

Báo cáo có các trạng thái `complete`, `partial` và `needs_input`. Hỏi đáp bổ sung `insufficient_evidence` và `refused`. Báo cáo partial có thể giữ kết quả ML khi truy xuất lỗi. Khi không có mô hình ngôn ngữ nào dùng được, hệ thống chỉ đưa đoạn trích đã đối chiếu với nguồn. Câu hỏi về điểm mô hình có thể dùng bản dự đoán đã lưu trong phiên để giải thích quy tắc ngưỡng.

API giữ tối đa 100 báo cáo trong bộ nhớ với TTL một giờ. Mỗi báo cáo chứa kết quả và bằng chứng. Khóa ở biến môi trường của container API. Ba dịch vụ chỉ xuất cổng lên loopback của máy. Nhật ký xử lý dùng trạng thái, thời gian và số token.
