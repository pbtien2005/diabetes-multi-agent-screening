# RAG v2

> Tài liệu này ghi lại các phiên bản kho trước, dùng embedding E5 và Gemini. Bản demo hiện dùng kho `v2-bge-m3` (100 tài liệu, 883 đoạn) và gọi Groq rồi Claude Haiku 5.5. Xem [kiến trúc](architecture.md).

Bản `v2-initial` chuyển 20 snapshot hiện có thành 341 đoạn có tọa độ nguồn và 62 quan hệ. Trạng thái `source_checked` của các cạnh trong bản này chỉ xác nhận đoạn trích khớp snapshot theo quy tắc biên soạn. Chưa có duyệt chuyên môn.

## Dựng và vận hành

Chạy từ thư mục dự án sau khi đã chuẩn bị snapshot và embedding E5 theo hướng dẫn của dự án.

```powershell
python -m experiments.rag_v2 build v2-initial
python -m experiments.rag_v2 activate v2-initial
python -m experiments.rag_v2 verify
```

Bản dựng mới có tên riêng. Lệnh `activate` kiểm tra hash của tài liệu, đoạn, graph và vector trước khi đổi con trỏ. Lệnh `rollback` trở về phiên bản được kích hoạt trước đó. Khởi động lại API để nạp con trỏ mới.

### Nạp đồ thị bằng Cypher

Tệp `src/retrieval/cypher/rag_v2_publish.cypher` chứa schema và các lệnh nạp đồ thị theo phiên bản. Docker Compose gọi `publish-neo4j` khi API khởi động. Lệnh này đọc tệp Cypher và truyền dữ liệu từ `graph.json` của bản đã kiểm tra hash.

Để nạp thủ công, chạy tệp độc lập `knowledge/rag_v2_pdf.cypher` bằng Cypher Shell. Tệp chứa dữ liệu của `v2-pdf` và có thể chạy lại. Nếu cần xuất một phiên bản khác, đổi tên tệp đầu ra và giá trị `--version` trong lệnh đầu tiên.

```powershell
python -m experiments.rag_v2 export-cypher knowledge/rag_v2_pdf.cypher --version v2-pdf
cypher-shell -a bolt://127.0.0.1:7687 -u neo4j -d neo4j -f knowledge/rag_v2_pdf.cypher
```

Neo4j nhận các nút khái niệm và quan hệ. Văn bản, trang PDF và vector vẫn được API đọc từ bản dựng RAG local.

```powershell
python -m experiments.rag_v2 prepare-reranker
python -m experiments.benchmark_rag_v2_dev
docker compose up -d --build
```

Lệnh chuẩn bị tải checkpoint BGE đã ghim revision vào `knowledge/rag_v2/reranker`. Sau khi đo trên máy chạy demo, đặt `RAG_RERANK_LIMIT=40` hoặc `80` trong `.env` nếu đạt ngân sách độ trễ. Mặc định `0` dùng đối chứng truy xuất local có graph. Docker mount corpus và model ở chế độ chỉ đọc. Khi khởi động API ngoài Docker, cấu hình Neo4j và Gemini trong `.env`. Dùng giao diện ở `http://127.0.0.1:8501`.

Để dựng bản có bài tiếng Việt của WHO, chạy `python -m experiments.rag_v2 fetch-sources`, rồi `python -m experiments.rag_v2 build v2-vi --include-vietnamese`. Kiểm tra bản dựng trước khi kích hoạt. Snapshot và artifact chứa văn bản nguồn được lưu local.

Ba trang công khai của Cục Quản lý Khám, chữa bệnh có thể được thêm vào một release staging riêng. Bước thêm nguồn giữ nguyên graph, đoạn và vector cũ. Metadata ghi ngày lấy và để trống ngày công bố hoặc cập nhật khi trang không cung cấp. Các snapshot này đang chờ kiểm tra điều kiện phân phối. [Triệu chứng](https://daithaoduong.kcb.vn/cac-trieu-chung) · [Yếu tố nguy cơ](https://daithaoduong.kcb.vn/cac-yeu-to-nguy-co) · [Biến chứng](https://daithaoduong.kcb.vn/bien-chung)

```powershell
python -m experiments.rag_v2 fetch-sources --bundle kcb
python -m experiments.rag_v2 append-kcb-sources v2-vi-reviewed4 v2-vi-kcb-staging
python -m experiments.rag_v2 verify --version v2-vi-kcb-staging
```

## Nguồn PDF

Bản `v2-pdf` bổ sung hai tài liệu tiếng Anh vào `v2-initial`. Tệp PDF gốc được lưu trong `knowledge/rag_v2/pdf-sources/`. Mã nhập nguồn kiểm tra SHA-256 trước khi trích các phần đã chọn. Trích dẫn hiển thị số trang tính từ đầu tệp, kể cả bìa, và liên kết mở PDF tại trang tương ứng.

| Tài liệu | Nội dung đưa vào chỉ mục | Trang PDF |
| --- | --- | --- |
| [WHO HEARTS-D](https://www.who.int/publications/i/item/who-ucn-ncd-20.1) | Yếu tố nguy cơ, biểu hiện, xét nghiệm và xác nhận chẩn đoán ở người không có triệu chứng | 9, 12, 13 |
| [CDC On Your Way to Preventing Type 2 Diabetes](https://www.cdc.gov/diabetes/pdfs/prevent/On-your-way-to-preventing-type-2-diabetes.pdf) | Theo dõi sau đánh giá nguy cơ, xét nghiệm A1C, dinh dưỡng và vận động | 2, 6, 7, 12 |

```powershell
python -m pip install pypdf==6.10.2
python -m experiments.rag_v2 fetch-sources --bundle pdf
python -m experiments.rag_v2 append-pdf-sources v2-initial v2-pdf
python -m experiments.rag_v2 verify --version v2-pdf
python -m experiments.rag_v2 activate v2-pdf
```

Chỉ cần `pypdf` khi chuẩn bị dữ liệu. Các đoạn mới tập trung vào sàng lọc và dự phòng. PDF và chỉ mục chứa đoạn trích được lưu local theo cùng quy ước với các bản dựng RAG khác. [Thông tin sử dụng lại](../knowledge/PROVENANCE.md)

## Chạy thử

- Dùng tab **Khám phá tri thức** để tìm thực thể, lọc theo loại quan hệ và bấm dấu tròn trên cạnh để xem câu trích. Có thể dùng danh sách quan hệ bằng bàn phím.
- Trong tab **Hỏi đáp có nguồn**, thử “Đái tháo đường được xét nghiệm như thế nào?”. Mở **Chi tiết truy xuất** dưới câu trả lời để xem đồ thị bằng chứng, nếu câu trích của câu trả lời bao phủ đầy đủ bằng chứng cho các cạnh trên đường đi.
- Câu “Còn trường hợp đó thì sao?” dùng thực thể và tối đa hai tiêu đề nguồn đã trích ở lượt trước khi phiên còn hiệu lực. Câu hỏi tiếp về điểm có thể dùng kết quả đánh giá đã lưu. Nút **Cuộc trò chuyện mới** bắt đầu phiên mới.
- Khi Gemini gặp lỗi, câu trả lời có thể dùng đoạn trích từ corpus. Dấu hiệu suy giảm và trích dẫn được trả qua API.

Gemini có thể chọn đoạn trích bằng `chunk_id` và `span_id`. API lấy lại câu nguyên văn từ đúng đoạn nguồn trước khi kiểm tra số, đơn vị và gửi lượt kiểm chứng ngữ nghĩa. Phản hồi vẫn trả `chunk_id` và `quote`. Khi sửa nhận định, Gemini nhận bản nháp và mã lỗi theo từng nhận định. Lượt tìm bổ sung giữ phần trả lời ban đầu nếu bản mới bỏ cuộc, tăng số vế thiếu hoặc trượt kiểm tra xác định trong khi bản đầu đã qua.

Chạy `python -m experiments.e2e_demo` sau khi Compose đã sẵn sàng để kiểm tra giao diện bằng Chrome headless. Bộ kiểm tra dùng hồ sơ mô phỏng và đối chiếu điểm với model đã đăng ký. Với đường chạy local, đặt `APP_LOCAL_API_PORT` trùng cổng FastAPI nếu dùng cổng loopback khác 8000, cập nhật `APP_API_URL`, rồi truyền `--base-url` cho cổng Streamlit và `--expected-backend local`.

Để kiểm thử staging, chạy `python -m experiments.rag_v2 verify --version v2-vi-reviewed4`. Đặt `RAG_CORPUS_VERSION=v2-vi-reviewed4` trong môi trường chạy Compose và truyền `--expected-corpus-version v2-vi-reviewed4` cho E2E. API và bước nhập Neo4j dùng cùng release đã kiểm hash. Bỏ biến môi trường và tạo lại container API để quay về con trỏ `active.json`.

## Phạm vi đánh giá hiện tại

`benchmark_rag_v2_dev` chỉ dùng đoạn chuẩn của tập dev v1 và đo truy xuất. Nó báo riêng số câu có thể ghép đoạn chuẩn vào chỉ mục mới. Kết quả không đại diện cho độ đầy đủ câu trả lời, hiệu quả KG trên bộ nhiều bước mới hoặc độ trễ end-to-end.

Trên bản `v2-initial`, lượt đối chứng CPU không dùng reranker tìm đoạn chuẩn trong top 5 ở 10/12 câu với vector, 9/12 với hybrid và 10/12 với hybrid + KG. Cả ba tìm được đoạn chuẩn ở 10/12 câu trong top 8. Neo4j local đã nhập đủ 62 quan hệ. Một ca truy xuất qua E5 và Neo4j thật đã trả ba trích dẫn và một cạnh bằng chứng. [Số liệu dev](../reports/rag_v2/retrieval_dev_baseline.json)

Bản `v2-vi` đã được dựng ở staging, gồm 21 nguồn và 347 đoạn. Nguồn mới là bài tiếng Việt về đái tháo đường của WHO. [WHO Việt Nam](https://www.who.int/vietnam/vi/health-topics/diabetes/diabetes)

Staging `v2-vi-reviewed4` giữ nguyên 21 tài liệu, 347 đoạn và vector của `v2-vi`, đồng thời có 93 cạnh. Các cạnh mới được kiểm tra tự động theo chiều quan hệ, kiểu thực thể và câu trích.

### Bổ sung quan hệ

```powershell
python -m experiments.rag_v2 extract-kg v2-vi who_vi_diabetes --limit 1
python -m experiments.rag_v2 retry-kg <review-json>
python -m experiments.rag_v2 apply-kg v2-vi v2-vi-reviewed <review-json>
```

Lệnh trích xuất tạo ledger có hash và ghi trạng thái từng đề xuất. Lệnh retry dùng lại đề xuất cũ nếu bước kiểm chứng chưa hoàn tất. Lệnh apply tạo một release riêng bằng cách giữ nguyên văn bản và vector, rồi nhập các quan hệ có phán quyết hỗ trợ và còn khớp đoạn nguồn. Việc đối chiếu tự động qua Gemini có trạng thái riêng với duyệt chuyên môn.

Xuất danh sách chờ duyệt từ một release đã kiểm hash. Danh sách đặt các cạnh về chẩn đoán, đo chỉ số và đánh giá nguy cơ ở đầu, kèm URL và tọa độ bằng chứng để mở đúng đoạn trong bản snapshot.

```powershell
python -m experiments.rag_v2 review-queue --version v2-vi-kcb-staging reports/rag_v2/clinical_review_queue.json
```

Khi đổi hợp đồng chiều hoặc kiểu quan hệ, dùng `retry-kg <review-json> --recheck` để kiểm chứng lại đề xuất từng được chấp nhận. Ledger mới ghi hash của ledger gốc. KG có thể lưu hai cực tính cho cùng chủ thể, quan hệ, đối tượng và phạm vi. Truy xuất giữ bằng chứng hai phía cùng nhau khi đủ ngân sách. Dữ liệu hiện có cần vòng duyệt chuyên môn riêng.

### Chạy bộ đánh giá 240 ca

```powershell
python -m experiments.evaluate_rag_v2 --split dev --output reports/rag_v2/dev_new_run.json
python -m experiments.evaluate_rag_v2 --split frozen --output reports/rag_v2/frozen_new_run.json
python -m experiments.evaluate_rag_v2 --suite evaluations/rag_v2/independent_v1 --split frozen --output reports/rag_v2/independent_new_run.json
python -m experiments.evaluate_rag_v2 --suite evaluations/rag_v2/confirmation_v1 --split frozen --graph-release v2-vi-reviewed3 --output reports/rag_v2/confirmation_new_run.json
python -m experiments.evaluate_rag_v2 --suite evaluations/rag_v2/confirmation_v2 --split frozen --output reports/rag_v2/confirmation_v2_new_run.json
python -m experiments.rag_v2_notebook
```

Các lệnh kiểm tra hash của corpus và bộ câu hỏi trước khi chạy. Dùng `--graph-release v2-vi-reviewed2` để so graph mới trên cùng văn bản và vector. Dùng `--rerank-limit 40` hoặc `80` để bật reranker, thêm `--rerank-int8` để đo bản CPU lượng tử hóa. `RAG_RERANK_INT8=1` bật chế độ tương ứng ở API khi giới hạn rerank khác 0. Trên `confirmation_v2` dev, cả hai cấu hình BGE INT8 40 đều vượt ngân sách trung vị ở riêng bước truy xuất. Lệnh `python -m experiments.benchmark_rag_v2_source_diversity` đo giới hạn đoạn theo tài liệu trên ba tập dev và ghi vào một báo cáo riêng.

Dùng `--live --limit 1` để kiểm tra kết nối Gemini trước khi chạy cả tập. Lượt kiểm tra staging trên 20 ca dùng `GEMINI_MODEL=gemini-3.1-flash-lite` với quyền truy cập mạng. Báo cáo lưu trạng thái trả lời, kiểm tra trích dẫn, độ trễ theo tình trạng dịch vụ và ngân sách. Dùng `--case-id` để phát lại một số ca của đúng split. Notebook đọc các báo cáo đã lưu. [Bảng nghiệm thu hiện tại](../reports/rag_v2/assessment.md)

Lượt Gemini dài có thể dùng `--live-pause-seconds 12 --stop-after-transport-errors 3`. Khoảng nghỉ nằm ngoài phép đo độ trễ. Khi provider hồi phục, thêm `--resume` vào cùng lệnh để tiếp tục từ checkpoint. CLI đối chiếu hash mã, corpus, bộ câu hỏi và thứ tự ca trước khi tiếp tục.

## Làm sạch đoạn và mở rộng graph (staging)

`rechunk` gắn cờ `boilerplate` cho breadcrumb, mục lục "On this page", câu quảng bá clinical trial và phần cảm ơn người duyệt của NIDDK. Văn bản tài liệu, tọa độ và hash không đổi, chỉ cách chia đoạn đổi. Vector của đoạn không đổi được tái dùng. Tọa độ bằng chứng của cạnh được ánh xạ lại theo giao span.

```powershell
python -m experiments.rag_v2 append-pdf-sources v2-vi-reviewed4 v2-vi-reviewed4-pdf
python -m experiments.rag_v2 rechunk v2-vi-reviewed4-pdf v2-clean
python -m experiments.rag_v2 extract-kg v2-clean niddk_heart --limit 5
python -m experiments.rag_v2 apply-kg v2-clean v2-clean-kg <review-json> ...
python -m experiments.relock_rag_v2_suite --suite evaluations/rag_v2/v1 --release v2-clean --output evaluations/rag_v2/relock/v1__clean
```

`v2-clean` có 309 đoạn so với 355, không còn đoạn mở đầu bằng breadcrumb hay văn bản trùng. `v2-clean-kg` có 243 cạnh, 137 khái niệm, mọi nguồn đều có cạnh. Các cạnh mới chỉ ở mức `source_checked`, chưa có duyệt chuyên môn. Một số cạnh qua kiểm tra tự động nhưng bằng chứng yếu, ví dụ tiêu đề liên kết hoặc câu khuyên chung.

Bộ `evaluations/rag_v2/relock/*` giữ nguyên câu hỏi và span, chỉ đổi khóa corpus. Đây là phép hồi quy do đổi dữ liệu, không phải frozen mới. Kết quả so sánh nằm ở `reports/rag_v2/relock_*`.
