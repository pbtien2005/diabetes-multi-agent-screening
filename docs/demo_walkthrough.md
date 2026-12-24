# Kịch bản demo local

Bản trình bày dùng mạng nơ-ron MLP 19 biến (`screening19_mlp_v1`) và 12 hồ sơ mô phỏng. Mở mục 3.9 trong notebook để đối chiếu MLP, FT-Transformer và CatBoost.

1. Mở notebook `notebooks/01_full_system.ipynb` trong Jupyter hoặc VS Code để xem code, biểu đồ và các kết quả đã lưu.
2. Trong thư mục dự án, chạy `docker compose up --build -d` với Docker Desktop đang bật. Đặt mật khẩu Neo4j trong `.env` nếu chạy trên máy mới. Trên máy hiện tại mật khẩu đã được cấu hình.
3. Mở [giao diện Streamlit](http://127.0.0.1:8501). Chọn hồ sơ 52 tuổi, bấm **Điền hồ sơ mẫu** rồi **Đánh giá** sau khi biểu mẫu cập nhật.
4. Đọc kết luận “Bạn nên đi xét nghiệm sớm” và các lý do trong khung ở đầu báo cáo. Xem **Yếu tố đáng lưu ý của bạn**: mỗi yếu tố là một dòng, bấm vào để mở giải thích, nguồn và nút **Hỏi thêm**. Bấm **Viết tóm tắt cho tôi** và chờ khoảng 5–20 giây. Mở **Chi tiết kỹ thuật** ở cuối báo cáo để so sánh điểm thô với ngưỡng, và với điểm khi không có từng yếu tố. Các thẻ bên cạnh có đoạn nguồn, đường đi trên KG và trạng thái từng agent.
5. Vào tab hỏi đáp và nhập “Giải thích điểm mô hình trong kết quả của tôi?”. Sau đó hỏi “Xét nghiệm A1C phản ánh điều gì?” để xem nguồn truy xuất. Khi chưa cấu hình mô hình ngôn ngữ, báo cáo vẫn đủ kết luận và các yếu tố, nhưng không viết được tóm tắt và phần hỏi đáp chỉ hiển thị đoạn trích.
6. Chọn hồ sơ “Thiếu thông tin, cần bổ sung” để xem trạng thái `needs_input`: chưa có điểm nhưng vẫn có kết luận vì đã đạt tiêu chí của Bộ Y tế. Tải JSON hoặc HTML của một báo cáo đủ thông tin. Mở HTML và dùng chức năng in của trình duyệt để lưu PDF.
7. Mở **Kết quả thực nghiệm** để trình bày kết quả của mô hình đang dùng và các thí nghiệm trước.

12 hồ sơ trong `examples/demo_profiles.json` là dữ liệu mô phỏng. Hồ sơ nào còn câu “Chưa rõ” thì tên có ghi là thiếu thông tin. Dùng hồ sơ 28 tuổi và 35 tuổi để so sánh kết luận ở nhóm trẻ: cả hai không bị gắn cờ, nhưng người 35 tuổi vẫn được khuyên xét nghiệm định kỳ. Hồ sơ 48 tuổi vừa xét nghiệm bình thường cho kết luận “Bạn chưa cần xét nghiệm lại ngay”. Hồ sơ 55 tuổi có kết quả cũ cao hơn bình thường cho kết luận nên đi khám để theo dõi. Dùng hồ sơ thiếu hai câu để kiểm tra việc chấp nhận null. Kiểm thử trình duyệt và PDF đã lưu tại `reports/e2e`.

Để bật mô hình ngôn ngữ trên máy mới, điền `GROQ_API_KEY`, `ANTHROPIC_API_KEY` và `LLM_PROVIDER=groq,claude` trong `.env` và tạo lại container API bằng `docker compose up -d --force-recreate api`. Giữ mật khẩu Neo4j đang dùng. Sau đó đánh giá một hồ sơ mẫu trên giao diện để kiểm tra.
