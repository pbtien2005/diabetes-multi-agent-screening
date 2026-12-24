# Kế hoạch đã chốt và yêu cầu nghiệm thu

Đích bàn giao là toàn hệ thống đa agent + BRFSS ML/DL + Knowledge Graph + RAG + demo Docker + báo cáo, theo kế hoạch 4–6 tuần. Notebook đã thực thi có code và output thật là đầu ra chính theo bổ sung của người dùng. Không đánh dấu hoàn thành chỉ vì nền tảng hoặc một nhánh chạy được.

## Quyết định cố định

- BRFSS 2021/2023/2025 là nhánh dữ liệu chính; giữ nguyên dữ liệu/model/kết quả cũ. Không dùng NHANES để thay benchmark.
- Nhãn: DIABETE4=1 -> dương tính; 3/4 -> âm tính (có cả tiền đái tháo đường); loại 2/7/9/thiếu. Chỉ diễn giải nhãn chẩn đoán tự khai, không phải mắc mới hoặc xác nhận bằng xét nghiệm.
- 80% recall và 40% precision là mục tiêu nghiên cứu, không chặn bàn giao hệ thống. Luôn báo hai chỉ số cùng model, cùng ngưỡng, cùng tập.
- Demo tiếng Việt, chạy local, Gemini API; khóa từ .env, không in hoặc ghi khóa vào notebook/log.
- Model demo có 12 biến sức khỏe: _AGE80, BMI, SEXVAR, GENHLTH, BPHIGH6, TOLDHI3, CHCKDNY2, CHECKUP1, EXERANY2, CVDINFR4, DIFFWALK, MENTHLTH.
- Tuổi/BMI cần có, tổng ít nhất 10/12 thông tin hợp lệ để tính điểm; unknown là null. Báo coverage và hiệu năng ở nhóm đủ điều kiện riêng, không đổi mẫu để làm đẹp benchmark.

## Các mốc

1. Nền tảng: schema, manifest/hash, adapter model, API, dependency; giữ legacy CLI11. Huấn luyện HGB12 ban đầu với calibration/ngưỡng OOF2025 theo bang, không đọc test. Luồng xuyên suốt đầu tiên có dữ liệu tri thức thật.
2. ML: nested5 outer x3 inner theo bang, loại bang holdout khỏi mọi năm, chỉ đánh giá outer2025. So sánh LR C0.1/1, HGB31/63 lá200vòng, CatBoostdepth4/6 400vòng, MLP64-32/128-64 tối đa50epoch. Chọn theo innerprecision khi recall>=.8, hòa xét AP rồi độ đơn giản. Chấm toàn bộ quy trình bằng outer pooled predictions; chốt model cuối bằng innerCV toàntrain. Đối chứng HGB12/22, đánh giá thiếu, tuổi, bang, Brier, PR/calibration, bootstrap cụm bang. Giữ MLP như sản phẩm DL dù không thắng.
3. Tri thức: khoảng20–30 tài liệu CDC/NIDDK/WHO, metadataURL/ngày/license/hash, snapshot hợp lệ. Đoạn300token overlap50, embeddingmultilingual-e5-small384, prefixquery:/passage:. OntologyDisease/RiskFactor/Symptom/Test/Prevention/Source/Chunk; quan hệ đã duyệt có nguồn, điều kiện và đơn vị. Quy mô dự kiến60thực thể/120quan hệ, nghiệm thu theo độ phủ và provenance.
4. Neo4jCommunity5.26 chứaKG, vector/fulltext. Vector20+lexical20+graph<=2hop; Cyphertemplate cótham số; RRF60 top8 đoạn. So sánhlexical/vector/hybrid/hybrid+KG cùng contextbudget. Không truy cập web trực tiếp thay corpus.
5. LangGraph điều phối ProfileAgent -> hai nhánh PredictionAgent/KnowledgeAgent -> ReportAgent -> VerificationAgent. KnowledgeAgent chọn tool tối đa2vòng; reportJSONschema; sốML bất biến. Kiểm tra citationID và hỗ trợ nhận định, sửa tối đa1lần rồi fallback bằng nội dung đã duyệt. Giới hạn6APIattempt/90giây. Logs không chứa hồ sơ thật, câu hỏi thô hoặc khóa.
6. Streamlit12field, reportML/giải thích/bằng chứng/KG/citation/agenttrace, Q&A, dashboardthựcnghiệm, exportJSON/HTML/inPDF. FastAPI GET/v1/model, POST/v1/assessments, POST/v1/questions, GET/health. Phiên trong bộ nhớ, tối đa100báocáo/1giờ. Docker3dịch vụ api/ui/neo4j chỉbindlocalhost.
7. Đánh giá:100câu hỏi gồm60answerable,20unanswerable,20adversarial; split20dev/80frozen; goldpassages độc lậpchunking. Recall@5 mục tiêu>=.8 trênanswerable; citationIDs/sốML đúng100%; hỗ trợnhận định qua chấmthủcông mục tiêu>=.95. Agentnormalcompletion>=95%, chấmriêngneedinput/abstention/degraded. Testtimeout/quota/DBfailure/badJSON/injection/artifactmismatch. Có E2E thật và đo p50/p95/token.
8. Bàn giao: notebook có toàn bộ code chạy và output thực, mã nguồn, modeldemo+MLP, manifest/modelcard/datasetcard, KBsnapshot đượcphépphânphối/graph/index/rebuild, Docker, báo cáo, sơđồ,10hồsơ mẫu và kịchbảnbảovệ. Tái lập trên môi trường sạch. Nêu rõ trạng thái mọi thành phần chưa xác minh.

## Kiểm chứng hiện trạng

Xem implementation_status.md để biết phần đã có bằng chứng. Các script, báo cáo hay notebook có thể đang ở trạng thái phát triển; phải đọc kết quả thực tế và phạm vi kiểm tra trước khi kết luận hoàn thành.
