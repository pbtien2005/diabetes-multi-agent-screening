# Đánh giá thiết kế RAG của agent tiểu đường

Ngày 07/11/2026. Phạm vi gồm nguồn tài liệu, chỉ mục, knowledge graph, truy xuất, tổng hợp, kiểm chứng, giao diện và vận hành của bản demo.

**Kiến trúc hiện tại đủ để demo truy xuất có nguồn, nhưng chưa có bằng chứng rằng nó là cấu hình tốt nhất cho hỏi đáp.** Trong các cấu hình đã đo, vector riêng tìm đoạn tham chiếu tốt nhất ở top 5. Graph bổ sung các đường đi để hiển thị và có thể thay đổi thứ hạng đoạn. Lợi ích của graph với câu hỏi cần nối nhiều bằng chứng chưa được đo riêng. Trở ngại lớn nhất để đánh giá toàn hệ thống là chưa có lượt Gemini frozen hoàn tất và chưa có người chấm độc lập. [Benchmark Neo4j](../retrieval_v1/neo4j_frozen.json) · [Thử Gemini](../agent_evaluation/gemini_unverified_frozen_smoke.json)

## Luồng đang chạy

```mermaid
flowchart LR
    S["Snapshot HTML có hash"] --> D["Tài liệu theo mục"]
    D --> C["344 đoạn và vector E5"]
    D --> K["62 quan hệ từ quy tắc có trích đoạn"]
    C --> N["Neo4j hoặc chỉ mục local"]
    K --> N
    Q["Câu hỏi hoặc chủ đề từ hồ sơ"] --> R["Lọc từ khóa và truy xuất"]
    N --> R
    R --> F["Hợp hạng vector, từ khóa và graph"]
    F --> E["Tối đa 8 đoạn"]
    E --> G["Gemini tổng hợp và kiểm chứng"]
    E --> U["Tab graph từ đường đi kèm đoạn"]
    G --> A["Nhận định có trích dẫn hoặc trích đoạn"]
```

Nhánh CatBoost tính điểm và gắn cờ riêng. Luồng RAG giải thích kiến thức sàng lọc và cung cấp bằng chứng cho báo cáo. Điểm, ngưỡng và cờ được lấy từ kết quả model. Dự án đã có snapshot và manifest có hash, dựng lại được vector và graph, Cypher đọc theo mẫu cố định, ngân sách lời gọi Gemini và chế độ trả đoạn nguồn khi tổng hợp lỗi. Các ràng buộc này nên giữ trong bản tiếp theo. [Kiến trúc](../../docs/architecture.md) · [Kiểm tra dựng lại](../knowledge_ingestion/rebuild_verification.json)

## 1. Knowledge Base và cách chia đoạn

- Corpus có **19 tài liệu NIDDK và 1 tài liệu WHO**. Mười hai URL CDC khai báo chưa có trong chỉ mục. Phạm vi hiện thiên về tài liệu giáo dục tiếng Anh. Việc chọn thêm nguồn nên bám theo câu hỏi tiếng Việt, chủ đề còn thiếu và phạm vi sử dụng dự kiến. Lưu ngôn ngữ, nhóm đối tượng, ngày cập nhật, quyền sử dụng và phạm vi áp dụng theo phiên bản nguồn. [Danh mục nguồn](../../knowledge/sources/inventory.json) · [Nguồn gốc corpus](../../knowledge/PROVENANCE.md)
- Trích HTML hiện tách theo mục rồi chia **300 token, chồng lấp 50 token**. Manifest cho thấy passage lớn nhất 330 token sau khi thêm tiêu đề, trong giới hạn encoder. Trình trích làm phẳng bảng thành văn bản và lưu heading hiện hành. Ranh giới bảng, chú thích, thứ bậc heading và điều kiện áp dụng có thể bị mất khi chia đoạn. Nên giữ cấu trúc bảng và đoạn gốc, lưu tọa độ ký tự ổn định, thử lấy đoạn cha hoặc đoạn kề sau khi đã tìm đoạn con. Chấm riêng câu có bảng, đơn vị hoặc ngoại lệ. [Trích tài liệu](../../src/retrieval/ingestion.py:28) · [Chia đoạn](../../src/retrieval/ingestion.py:66) · [Manifest chỉ mục](../../knowledge/index/manifest.json)
- Cơ chế hiện tại phù hợp với corpus frozen. Lệnh dựng mặc định xác minh bản đã tồn tại. Neo4j từ chối manifest khác dưới cùng mã corpus. Khi cần cập nhật, nên xuất bản theo phiên bản vào vùng staging, xác minh hash, số lượng và truy vấn, rồi mới chuyển bản phục vụ. Có thể quay lại phiên bản cũ khi nguồn thay đổi. Đo tỷ lệ câu thiếu bằng chứng trước khi quyết định bổ sung hàng loạt tài liệu. [Luồng dựng](../../experiments/build_knowledge_index.py:183) · [Xuất bản Neo4j](../../src/retrieval/neo4j_backend.py:181)

## 2. Từ Knowledge Base đến Knowledge Graph

**Có graph thật, được dựng có chủ đích từ 62 quy tắc biên soạn sẵn.** 62 cạnh đều có câu trích khớp đoạn và đúng nguồn. Chúng tập trung ở **8/20 tài liệu, 24/344 đoạn**. Thực thể tổng quát `diabetes` có 24 cạnh. Thực thể và cạnh được chọn theo tài liệu đã biên soạn, nên số lượng này mô tả phần graph hiện tại. [Quy tắc](../../knowledge/graph/curation.json) · [Đồ thị](../../knowledge/index/graph.json)

Hai giới hạn cần phân biệt:

1. **Khớp chuỗi và đúng ý nghĩa là hai phép kiểm tra khác nhau.** `build_graph` kiểm tra thực thể, loại cạnh và câu trích có trong đoạn. Ví dụ `type2_diabetes — ASSESSED_BY — waist` dùng đoạn nói về **ước lượng nguy cơ phát triển bệnh**. Nhãn quan hệ và cách vẽ có thể khiến người đọc hiểu là đo vòng eo để đánh giá bệnh đã mắc. Cần tách quan hệ đánh giá nguy cơ khỏi xét nghiệm, lưu đối tượng, hướng, điều kiện, mức khẳng định và trạng thái duyệt. Khi một cạnh có nhiều nguồn, lưu từng bằng chứng và cả trường hợp xung đột. Đo chất lượng theo cạnh được người có chuyên môn chấp nhận và theo đường đi có đủ nguồn cho mọi bước. [Dựng graph](../../src/retrieval/graph.py:13) · [Bản quy tắc và đồ thị](../../knowledge/index/graph.json)
2. **Nối thực thể chưa xét ý định của câu hỏi.** Code khớp alias, bỏ các nút quá chung nếu có nút cụ thể, rồi đi tối đa hai bước theo cả hai chiều. Neo4j xếp đường theo độ dài và root trước khi cắt, chưa dùng loại quan hệ cần tìm, độ khớp của từng cạnh với câu hỏi hoặc độ ưu tiên của nguồn. Nút nhiều cạnh có thể kéo sang chủ đề khác. Nên thử entity linking kết hợp alias và embedding với ngưỡng từ chối, định tuyến theo ý định, lọc hướng và predicate, ổn định thứ tự khi hòa và tính điểm đường đi trước khi chọn. Giới hạn 1–2 bước vẫn hợp lý để dễ kiểm chứng. [Truy vấn và ghép thực thể](../../src/retrieval/neo4j_backend.py:17) · [Hàm xếp đường](../../src/retrieval/neo4j_backend.py:89)

Kiến trúc này dùng graph để hỗ trợ xếp hạng và hiển thị. Prompt tổng hợp hiện chỉ nhận `chunk_id` và `text`. Có thể thử đưa vào một gói bằng chứng có cấu trúc gồm cạnh đã duyệt, ngữ cảnh áp dụng và đoạn trích cho từng bước ở câu hỏi cần nối quan hệ. Bài toán hiện chủ yếu là hỏi đáp theo thực thể và tài liệu cụ thể. Tóm tắt cộng đồng trên toàn corpus như Global Search của Microsoft phục vụ một nhu cầu khác, nên chỉ đáng thử khi bộ câu hỏi có nhu cầu tổng hợp toàn kho. [Payload bằng chứng](../../src/agents/workflow.py:132) · [Các chế độ truy vấn Microsoft GraphRAG](https://microsoft.github.io/graphrag/query/overview/)

## 3. Truy xuất và xếp hạng

Kết quả Neo4j frozen đã lưu khớp hash câu hỏi, manifest và mã truy xuất hiện tại. Tôi chạy lại nhánh local với cùng chỉ mục và embedding E5. Nhánh local và Neo4j dùng cách tính hạng từ khóa và duyệt graph khác nhau, vì vậy báo riêng hai kết quả. Mẫu số là 48 câu có đáp án trong 80 câu frozen. [Benchmark Neo4j](../retrieval_v1/neo4j_frozen.json) · [Lượt chạy lại local](local_replay.json)

| Backend | Chế độ | Recall@5 theo đoạn tham chiếu | Recall@8 | MRR |
|---|---|---:|---:|---:|
| Neo4j | Vector | 44/48 | 44/48 | 0,641 |
| Neo4j | Hybrid | 43/48 | 44/48 | 0,630 |
| Neo4j | Hybrid + graph | 42/48 | 44/48 | 0,604 |
| Local | Vector | 44/48 | 44/48 | 0,655 |
| Local | Hybrid | 41/48 | 44/48 | 0,643 |
| Local | Hybrid + graph | 39/48 | 44/48 | 0,598 |
| Local | Graph riêng | 9/48 | 9/48 | 0,174 |

Neo4j hybrid + graph qua mục tiêu cũ Recall@5 ≥80%, song kém vector 2 câu ở top 5. Với mẫu 48 câu và mỗi câu một đoạn neo, chênh lệch này đủ để chọn mốc đối chứng, còn mức cải thiện tổng quát cần tập câu hỏi lớn và đa dạng hơn. Trong lượt local, truy vấn graph tạo đường đi cho cả 48 câu có đáp án. Chỉ 9 câu có đoạn chuẩn trong ứng viên graph, và 28 câu có ít nhất một đường đi gắn với top 8 cuối. Do vậy, số câu có đường đi và số cạnh hiển thị chưa đo được độ phù hợp. [Mục tiêu dự án](../../docs/full_system_plan.md:22) · [Số liệu local](local_replay.json)

| Ca local bỏ lỡ ở top 8 | Chẩn đoán từ lượt chạy lại |
|---|---|
| `a047` cơ chế tự miễn ở type 1 | Đoạn chuẩn có trong chỉ mục, hạng vector 46. Tập hợp ứng viên không chứa đoạn chuẩn. |
| `a057` yếu tố liên quan đến lựa chọn thuốc | Đoạn chuẩn hạng 1 theo vector và có trong tập ứng viên. Hợp hạng đã đẩy nó khỏi top 8. |
| `a058` mô tả của WHO | Đoạn chuẩn hạng vector 65 và không vào tập hợp ứng viên. Query đã nêu WHO nhưng chưa có định tuyến theo nguồn. |
| `a060` xét nghiệm và điều trị theo WHO | Đoạn chuẩn hạng vector 18, vào ứng viên nhưng rớt khỏi top 8. |

Với `a057`, vector đúng top 1 còn hybrid có thể ưu tiên đoạn nhận điểm từ cả kênh vector và từ khóa. Đây là vấn đề ở cách gộp hạng, trong khi `a047` và `a058` cần sửa bước lấy ứng viên. Một probe mới “Đường trong máu khi nhịn ăn được đo thế nào?” còn bị cổng từ khóa chặn, dù hàm graph nhận ra thực thể `fasting` khi gọi riêng. Cổng này cũng cho qua nhiều câu có từ y khoa nhưng thiếu đáp án trong corpus. Hybrid + graph local trả đoạn cho 14/16 câu loại unanswerable. Có đoạn liên quan chủ đề chưa đủ để trả lời. [Điều kiện lọc và RRF](../../src/retrieval/search.py:81) · [Phép thử từng câu](local_replay.json)

**Thiết kế nên thử trước:** giữ vector làm đối chứng. Thử giữ top vector trong tập cuối hoặc tăng độ rộng ứng viên, bổ sung định tuyến nguồn khi câu nêu đích danh nhà xuất bản. Thử rerank theo độ liên quan câu–đoạn trên hợp ứng viên, gộp đoạn chồng lấp và đa dạng hóa nguồn khi câu hỏi có nhiều vế. Với 344 đoạn, có thể thử exact vector trên toàn chỉ mục làm đường đối chứng cho ANN và giới hạn ứng viên. Tinh chỉnh trên dev và đo trên tập khóa mới có câu thực tế, giữ cùng ngân sách bằng chứng và đo p95. BEIR cung cấp lý do để thử rerank, còn kết quả của dự án phải đến từ A/B trên dữ liệu của mình. [BEIR](https://arxiv.org/abs/2104.08663)

## 4. Từ bằng chứng tới câu trả lời

- **Các lần tìm bổ sung có thể loại bằng chứng ban đầu mà chưa được xếp hạng lại.** Workflow đưa kết quả mới lên trước, ghép theo ID rồi cắt còn 8. Nếu lượt tìm mới có 8 đoạn mới, ngữ cảnh ban đầu có thể bị thay toàn bộ. Đề xuất giữ tập ứng viên chung, xếp lại theo câu gốc, chỉ tìm bổ sung khi thiếu một vế của câu hỏi. Với báo cáo tự động, truy vấn truy xuất có chủ đề từ hồ sơ nhưng prompt ReportAgent dùng câu chung nếu người dùng không hỏi. Truyền mục đích và chủ đề an toàn đã chọn vào cả tổng hợp lẫn kiểm chứng. [Lập kế hoạch và tổng hợp](../../src/agents/workflow.py:96)
- **Kiểm tra trích dẫn có ích, nhưng chưa kiểm tra được đủ ý nghĩa.** Kiểm tra xác định đối chiếu ID, câu trích và tập chữ số. Probe giả lập “10 giờ” thành “10 phút” lọt qua lớp kiểm tra xác định vì cùng số. VerificationAgent được yêu cầu kiểm tra đơn vị và điều kiện, nhưng dùng cùng client/model với bước tạo và chưa có số đo độc lập. Nên yêu cầu mỗi nhận định gắn đúng câu trích, kiểm tra số cùng đơn vị, chiều so sánh, phủ định và điều kiện áp dụng. Đánh giá cả nhận định sai dù có citation, lẫn các vế câu hỏi bị bỏ sót. Probe chỉ cho thấy giới hạn của lớp xác định, chưa kết luận Gemini sẽ duyệt lỗi đó. [Kiểm tra xác định](../../src/agents/contracts.py:71) · [Probe workflow](workflow_probes.json) · [Nghiên cứu ALCE](https://aclanthology.org/2023.emnlp-main.398/)
- **Hỏi tiếp theo hồ sơ còn hạn chế.** `assessment_id` hiện phục vụ nhánh giải thích điểm đã lưu theo một số cụm từ khóa. Với câu hỏi tri thức khác, workflow chỉ nhận câu mới. Probe “Còn trường hợp của tôi thì sao?” trả cùng trạng thái, bằng chứng và nhận định với và không có ID. Nên phân luồng rõ câu hỏi kiến thức chung, câu hỏi về điểm và câu hỏi liên quan báo cáo. Truyền chủ đề hoặc ID bằng chứng tối thiểu khi ngữ cảnh thực sự cần thiết. Lời hỏi tự do hiện đi vào payload Gemini khi bật tích hợp, nên cần kiểm tra cơ chế xử lý dữ liệu nhạy cảm trước khi mở cho hồ sơ thật. [Xử lý hỏi tiếp](../../src/service.py:93) · [Probe workflow](workflow_probes.json)
- **Hiển thị graph cần dẫn ngược tới bằng chứng.** Tab hiện khử trùng cạnh rồi vẽ hình từ các path gắn với đoạn top 8, không có chi tiết trích dẫn ngay tại cạnh. Với người dùng, nên hiển thị quan hệ, nguồn, câu trích, trạng thái duyệt và lý do đường đi liên quan câu hỏi. Tách chế độ xem toàn kho khỏi graph bằng chứng của một câu trả lời. [Hiển thị graph](../../app/ui.py:40)

## 5. Vận hành và đánh giá

- **Phân biệt thiếu bằng chứng với lỗi dịch vụ.** Probe backend lỗi và probe không có kết quả cho cùng trạng thái trả lời `insufficient_evidence` và cùng thông báo. Trường `knowledge_status` bên trong vẫn phân biệt được. Một probe khác dùng cùng đoạn và verdict giả lập nhận `partial` với local nhưng `complete` với Neo4j. Chất lượng bằng chứng và trạng thái backend nên được báo ở hai trường riêng. Startup có fallback local. Báo cáo thử dừng Neo4j ghi 0 đoạn trong thời gian mất kết nối và 8 đoạn sau khôi phục. Thử fallback local lúc truy vấn lỗi với chỉ mục cùng hash, đo parity và trả rõ backend đã dùng. [Probe workflow](workflow_probes.json) · [Thử lỗi Neo4j](../e2e/database_fault.json)
- **Độ sẵn sàng Gemini cần đo bằng lời gọi thành công.** Health hiện báo Gemini ready khi có client. Smoke lưu lại có **0/9 lời gọi hoàn tất**, nên chưa biết nút thắt nằm ở cấu hình, mạng, quota hay phản hồi có cấu trúc. Ghi phân loại lỗi đã loại thông tin nhạy cảm, kiểm tra một truy vấn tổng hợp và kiểm chứng, rồi mới chạy toàn bộ frozen. Offline có **284/284 ID trích dẫn hợp lệ**, **10/10 kết quả số giữ nguyên** và **0 nhận định sinh bởi LLM**. Những số này xác nhận luồng fallback và hợp đồng dữ liệu. [Health](../../src/service.py:55) · [Smoke Gemini](../agent_evaluation/gemini_unverified_frozen_smoke.json) · [Đánh giá offline](../agent_evaluation/offline_no_gemini_frozen.json)
- **Benchmark hiện thiên về khôi phục một đoạn neo do AI chọn.** 48/48 đoạn neo frozen có trong chỉ mục. Câu chuẩn dùng một đoạn theo mục, nên tài liệu tương đương có thể bị tính trượt và câu cần nhiều bằng chứng có thể được tính đạt khi chỉ thấy một đoạn. Phiên bản tiếp theo cần người chấm độc lập, nhiều nguồn tương đương, các vế bắt buộc, nhóm câu cần nối nhiều cạnh, câu hỏi thực tế tiếng Việt, câu thiếu đáp án, câu ngoài phạm vi và prompt injection. Tách dev/frozen theo họ câu và chủ đề hoặc nguồn khi hợp lý. Chấm cả đúng ý, đủ ý, trung thành với từng trích dẫn, từ chối đúng, hoàn tất, p95 và token. Mục tiêu dự án là ≥95% nhận định được người duyệt xác nhận và ≥95% hoàn tất ở ca bình thường. Hiện thiếu dữ liệu để kết luận hai mục tiêu này. [Cách tạo và chấm benchmark](../../src/evaluation/retrieval.py:30) · [Quy trình duyệt](../../evaluations/retrieval_v1/HUMAN_REVIEW.md) · [Mục tiêu dự án](../../docs/full_system_plan.md:22)

## Thứ tự cải thiện và tiêu chí quyết định

| Ưu tiên | Việc thực hiện | Điều kiện nghiệm thu |
|---|---|---|
| P0 | Tách lỗi hệ thống khỏi thiếu bằng chứng. Xác nhận Gemini gọi được. Thêm kiểm tra đơn vị và điều kiện vào ca kiểm thử nhận định. Duyệt bộ tham chiếu và thêm câu hỏi tiếng Việt thực tế. | Phân biệt được lỗi provider, lỗi DB, thiếu dữ liệu và từ chối. Có báo cáo live đầy đủ, chấm độc lập và đo độ trễ. |
| P1 | Lấy vector làm đối chứng. So vector, hybrid, mở rộng ứng viên, rerank và rerank có chọn đoạn kề. | So sánh cặp trên cùng câu, cùng ngân sách. Phân loại lỗi theo corpus, tạo ứng viên, rerank hoặc đóng gói. Chọn theo độ đầy đủ bằng chứng, chất lượng trả lời và p95. |
| P2 | Dùng KG theo ý định. Duyệt cạnh rủi ro cao, kèm bằng chứng cho từng bước và gắn nguồn trên giao diện. | Có lợi ích trên nhóm cần nối quan hệ so với vector + rerank, xét cả độ đủ bằng chứng và độ đúng câu trả lời. Kiểm tra hồi quy nhóm hỏi một bước. |
| P2 | Phiên bản hóa cập nhật corpus và luồng fallback runtime. | Dựng lại truy vết được, thử chuyển phiên bản và quay lại bản trước. Khi lỗi Neo4j, backend và trạng thái phục vụ phản ánh đúng bằng chứng thực nhận. |

Kiến trúc đích để đối chứng là **truy xuất vector và từ khóa → xếp hạng lại và chọn bằng chứng đủ cho từng vế → bổ sung KG khi câu hỏi cần quan hệ → tổng hợp → kiểm chứng → hiển thị nguồn**. Phần nâng cấp KG nên đi sau việc đo được lỗi truy xuất và lỗi tổng hợp. Kết quả hiện tại cho thấy mở rộng ứng viên và cải thiện xếp hạng giải quyết hai nhóm lỗi quan sát được, còn giá trị gia tăng của KG cần thí nghiệm riêng.

**Phạm vi xác minh của lượt này.** Đã đọc mã và artifact hiện tại, kiểm tra hash của benchmark Neo4j đã lưu, chạy 100 câu qua chỉ mục local bằng E5 và làm các probe workflow giả lập. **76 kiểm thử** liên quan đến ingestion, graph, retrieval, agents, Gemini adapter và human review đạt. Docker Engine local không khả dụng trong lượt rà soát, nên số Neo4j lấy từ benchmark đã lưu. Các probe workflow dùng backend và LLM giả lập, và chưa có chấm chuyên môn mới trong lượt này. [Dữ liệu chạy lại local](local_replay.json) · [Probe workflow](workflow_probes.json)
