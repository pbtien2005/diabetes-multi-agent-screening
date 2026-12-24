# Tiến độ triển khai

## Cập nhật 24/12/2026

- Demo chuyển sang mạng nơ-ron MLP 19 biến (`screening19_mlp_v1`). Biểu mẫu có 19 câu hỏi, cần ít nhất 16 câu trả lời.
- Kho tri thức `v2-bge-m3` có 100 tài liệu và 883 đoạn. Hỏi đáp đạt 87/100 câu.
- 675 kiểm thử đạt. Tỷ lệ dòng code được chạy qua là 90,3%, đo trước khi thêm bước kết luận và bước giải thích.
- Biểu mẫu tự tính BMI và có bốn câu hỏi bổ sung. Báo cáo mở đầu bằng kết luận có nên đi xét nghiệm (`src/screening.py`). Luồng đánh giá hồ sơ đã chạy trên giao diện thật.
- Bước giải thích nêu từng yếu tố nguy cơ của người dùng bằng câu soạn sẵn có nguồn (`src/factors.py`), kèm nút viết tóm tắt bằng mô hình ngôn ngữ. Đã kiểm tra trên giao diện thật. `experiments/e2e_demo.py` đã sửa theo cấu trúc mới nhưng chưa chạy lại.
- Hai chức năng theo giải pháp của báo cáo đã đủ. Hướng dẫn xét nghiệm và phiếu cho bác sĩ đã bỏ khỏi phạm vi, chỉ còn là hướng phát triển.
- Docker đã dựng lại với mô hình 19 biến và chạy thử ngày 24/12/2026: `reports/docker_verification_screening19.json`.
- Chưa làm: dựng lại gói nộp, chuyên gia y tế duyệt kho tri thức, câu giải thích từng yếu tố và bộ câu hỏi.

## Trạng thái của phiên bản 12 biến

Bản demo local đã chuyển registry sang CatBoost 12 biến sau khi xác minh gói huấn luyện, ngưỡng và bộ hiệu chỉnh. HGB12 được lưu làm đối chứng. Gemini live và chấm nhận định bởi người vẫn thuộc phạm vi đánh giá đầy đủ.

| Hạng mục | Trạng thái | Bằng chứng / việc còn lại |
|---|---|---|
| Schema12, manifest/hash và API | Đã kiểm tra phần hiện có | 163 test đạt, coverage 88,80% trên phạm vi đã đo. Hai test chấm đánh giá bởi người cũng đạt trong lượt riêng |
| HGB12 khởi đầu | Đã huấn luyện, provisional | models/clinical12/hgb_v1; reports/clinical12_bootstrap/validation.json; OOF chỉ2025train, không đọctest |
| Benchmark model khởi đầu | Chưa đạt80/40 | Recall80,57%, precision31,38% trên developmentvalidation; chưa nestedCV |
| API4endpoint | Đã kiểm tra model/Neo4j/LangGraph | Giữ sốML bất biến, nguồn thật, thiếu/lỗi, giới hạn body theo byte thực tế; TestClient cần loopback ngoài Windows sandbox |
| Notebook bản demo | Đã chốt phạm vi | Dữ liệu, model, KG, Neo4j, API/LangGraph, 10 hồ sơ mẫu, Docker, truy xuất frozen và đối chứng HGB12/22 |
| Nested CV và gói mô hình cuối | Đã xác minh | 5/5 fold ngoài trên 252.368 hồ sơ, recall 80,06% và precision 30,26%. CatBoost độ sâu 6 và MLP 128–64 đã được huấn luyện, nạp lại và chấm trên hai tập mốc. |
| HGB12 và HGB22 | Đã đối chứng | Validation lần lượt 80,57%/31,38% và 80,61%/31,66%. Có Brier, coverage, phân nhóm tuổi và bootstrap bang |
| Tái tạo dữ liệu BRFSS | Đã kiểm chứng | Từ 3 tệp XPT, khớp từng dòng và SHA-256 của train, validation, test |
| Corpus/ontology/index local | Có bản phát triển đã chạy | 20NIDDK/WHO,344chunks,53concepts,62relations, vector384 chuẩn hóa; mọi quan hệ gắn quote/chunk. 12nguồnCDC chưa tải được doHTTP403 |
| Dựng lại chỉ mục và provenance | Đã kiểm chứng | Mã hóa lại 344 × 384 trong thư mục sạch. SHA-256 của vector, đoạn và KG khớp. Manifest frozen giữ nguyên. Đối chiếu snapshot và ngày trang cho 20 nguồn |
| Neo4j | Đã kiểm tra tích hợp thật | Docker Community5.26, vector/fulltext/KG; đếm DB khớp artifact, nhập lại không nhân đôi; reports/knowledge_ingestion/neo4j_verification.json |
| LangGraph năm agent | Đã chạy thật | Hai nhánh song song, tool selection tối đa2vòng, reportrepair1lần, numericcontract; semantic/fault tests dùng provider giả lập được ghi rõ |
| Gemini adapter | Kiểm thử offline, live còn thiếu | SDK thật với MockTransport kiểm tra schema/429/500/không retry ẩn; chưa có API key, chưa chấm entailment lâm sàng bởi người |
| Streamlit/API/export | Đã kiểm chứng demo | Form 12 biến, độ nhạy theo hồ sơ, báo cáo, nguồn, KG, trace, hỏi đáp, JSON/HTML/PDF. Kiểm thử deadline HTTP 504 và giải thích lại điểm từ phiên trước |
| Docker và trình duyệt | Đã qua luồng xuyên suốt | LinuxPython3.13.18,3dịchvụ localhost, user10001, không có.env trongimage, pipcheck sạch; Chromeheadless: sốML/nguồn đúng, QA và abstention; reports/e2e và docker_verification.json |
| Khởi động API khi Neo4j vắng mặt | Đã kiểm thử | Container tạm với URI Bolt local không có DB lắng nghe vẫn phục vụ HGB12 và 8 đoạn bằng chứng từ chỉ mục local |
| Đánh giá truy xuất frozen | Đã chạy Neo4j | Hybrid + KG đạt 42/48 ở top 5. Vector 44/48. Tách 20 dev và 80 frozen. Người duyệt tham chiếu còn thiếu |
| Đánh giá agent offline | Đã chạy LangGraph | 80 câu và 10 hồ sơ. 284/284 ID hợp lệ và 10/10 kiểm tra số ML đạt. 14/16 câu thiếu bằng chứng trả partial. Hoàn thành chuẩn với Gemini và độ trung thành do người chấm còn thiếu |
| Hồ sơ duyệt truy xuất | Đã chuẩn bị | Phiếu 100 câu gồm tọa độ tham chiếu, hành vi dự kiến và hash của bộ câu hỏi. Chưa có kết quả người duyệt. [Phiếu duyệt](../evaluations/retrieval_v1/HUMAN_REVIEW.md) |
| Báo cáo và bàn giao | Đang hoàn thiện | Có dataset card, model card, hướng dẫn demo và rà soát 20 bản chụp theo nguồn. Gói chia sẻ mặc định dùng metadata. Chờ kết quả nested, Gemini và đánh giá bởi người. |

Người dùng sẽ cấu hình Gemini API key sau; không yêu cầu gửi khóa qua chat. `.env` local đã được tạo với khóa Gemini trống và mật khẩu Neo4j sinh tại máy, không in giá trị. Tiếp tục mọi công việc local không phụ thuộc khóa.

Kiểm thử deadline xác nhận API trả 504 khi workflow bị treo. Các lượt thử SDK giả lập kiểm tra retry và xử lý lỗi. Chất lượng câu trả lời có Gemini và độ trung thành do người chấm vẫn chờ xác nhận riêng.

Rà soát đóng gói và phạm vi chia sẻ được ghi tại [báo cáo theo nguồn](../knowledge/source_distribution_review.md).
