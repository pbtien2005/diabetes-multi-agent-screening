# Gói nộp và cách tái tạo demo

> Gói nộp hiện có được tạo từ phiên bản 12 biến (CatBoost). Phiên bản đang chạy dùng MLP 19 biến và kho `v2-bge-m3`, nên cần dựng lại gói trước khi nộp. Hướng dẫn bên dưới thuộc về gói cũ.

Mở `notebooks/01_full_system.ipynb` để xem mã và kết quả đã chạy. `reports/experimental_report.md` giải thích cách chia dữ liệu, điểm vận hành, kết quả truy xuất và phạm vi đánh giá. Gói chứa CatBoost đang dùng trong demo, gói MLP độc lập, dữ liệu BRFSS đã xử lý và các kết quả đối chiếu. `SUBMISSION_MANIFEST.json` lưu SHA-256 của từng tệp.

## Khởi động trên máy mới

1. Giải nén vào một thư mục mới. Cài Python 3.13 và Docker. Trong môi trường Python, cài các gói trong `requirements-app.txt` và cài PyTorch CPU `2.11.0` như trong Dockerfile.
2. Sao chép `.env.example` thành `.env`. Điền mật khẩu Neo4j tại máy. Có thể để trống Gemini khi chạy chế độ trích nguồn.
3. Tải và dựng lại kho tri thức từ đúng 20 nguồn đã lập chỉ mục.

   ```powershell
   python -m experiments.fetch_knowledge --reference-inventory knowledge/reference/inventory.json
   python -m experiments.prepare_embedding
   python -m experiments.build_knowledge_index
   python -m experiments.audit_knowledge_sources
   ```

4. Sau khi các lệnh hoàn tất, chạy `docker compose up --build -d` và mở [Streamlit](http://127.0.0.1:8501). Xem [kịch bản demo](demo_walkthrough.md).

Kho dựng lại có thể có mã băm manifest khác do HTML và thời điểm tải mới. Lệnh tải kiểm tra nội dung văn bản chuẩn hóa của từng trang trước khi dùng. Nếu một nguồn đã đổi nội dung, lệnh dừng và ghi trang lỗi vào `reports/knowledge_ingestion/fetch_audit.json`. Thư mục `knowledge/reference` giữ manifest của phiên bản đã dùng cho kết quả công bố trong notebook. Khi thay nguồn hoặc cách lập chỉ mục, cần đánh giá phiên bản mới và lưu riêng kết quả.

## Phạm vi chia sẻ

Gói mang danh mục nguồn, schema và các đoạn neo ngắn dùng để đối chiếu quan hệ. Người nhận dựng kho đầy đủ từ URL của nhà xuất bản. Báo cáo agent trong gói giữ các số liệu tổng hợp. Notebook giữ kết quả minh họa đã chạy. Xem [rà soát nguồn](../knowledge/source_distribution_review.md).

Kiểm tra tính toàn vẹn bằng `python -m experiments.package_submission --verify --output <đường-dẫn-zip>`. Báo cáo hiện có dùng chế độ trích nguồn. Phần nghiệm thu Gemini trực tiếp và chấm nhận định bởi người cần được thực hiện với khóa cấu hình tại máy và người duyệt.
