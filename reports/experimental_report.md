# Báo cáo thực nghiệm

## Phiên bản đang dùng: MLP 19 biến và kho tri thức v2

Bộ dữ liệu có 1.215.690 hồ sơ, chia ngẫu nhiên theo người thành 850.996 train, 182.344 validation và 182.350 test. Bảy biến được thêm vào 12 biến ban đầu bằng kiểm định chéo trên train.

| Mô hình | Số biến | AP test | Recall | Precision | Recall 18–44 |
|---|---:|---:|---:|---:|---:|
| MLP | 12 | 0,4215 | 85,09% | 27,87% | 53,63% |
| **MLP (đang dùng)** | 19 | 0,4377 | 84,95% | 28,81% | 54,59% |
| FT-Transformer | 19 | 0,4395 | 84,95% | 28,89% | 54,16% |
| CatBoost | 19 | 0,4418 | 85,31% | 28,78% | 57,42% |

MLP là mô hình học sâu được chọn cho demo. CatBoost cao hơn MLP 0,0030–0,0053 về AP trên test (khoảng 95%). [Chi tiết](dataset_v3/ket_qua.md).

Kho tri thức có 100 tài liệu, 883 đoạn, 261 khái niệm và 667 quan hệ. Trên bộ 100 câu hỏi, hệ thống đạt 87 câu và không vi phạm điều cấm. Bộ câu hỏi đã được dùng để tìm lỗi, nên điểm trên câu mới có thể thấp hơn. [Chi tiết](rag_v2/qa_content/context20_100.md).

Các phần bên dưới là kết quả của phiên bản 12 biến và kho 20 tài liệu.

## Dữ liệu của phiên bản 12 biến

Hệ thống dự đoán nhãn chẩn đoán đái tháo đường tự khai trong BRFSS. Bộ train 818.419 hồ sơ lấy từ 2021, 2023 và 2025. Hai nhóm bang validation và test chỉ có hồ sơ 2025 và đã từng được dùng trong các thực nghiệm trước. Lượt tái tạo từ tệp gốc khớp cả ba CSV. [Dataset card](../docs/dataset_card.md), [bằng chứng tái tạo](brfss_study_data_rebuild.json).

## Đối chứng số biến

Cùng HGB 63 lá, 200 vòng, trọng số và tập train. Chọn ngưỡng và hiệu chỉnh từ OOF theo bang trên 2025 train. Chấm trên cùng 49.950 hồ sơ validation.

| Model | Recall | Precision | AP | Recall 18–44 | Precision 18–44 | Brier |
|---|---:|---:|---:|---:|---:|---:|
| HGB12 | 80,57% | 31,38% | 0,4328 | 49,10% | 21,38% | 0,1047 |
| HGB22 | 80,61% | 31,66% | 0,4394 | 47,47% | 21,83% | 0,1041 |

Brier của điểm hằng là 0,1287. Khoảng 95% theo bootstrap bang của HGB12 là 78,39–83,12% với recall và 29,16–34,07% với precision. HGB22 tăng precision 0,29 điểm phần trăm và giảm recall nhóm 18–44 khoảng 1,62 điểm phần trăm ở ngưỡng đã khóa. Phép thử cho thấy ảnh hưởng của việc thêm cả nhóm 10 biến. Hiệu năng từng biến cần đối chứng riêng. [Kết quả ablation](clinical12_hgb_ablation/evaluation.json).

## Kiểm định chéo theo địa bàn

Kiểm định chéo lồng nhau 5 × 3 so sánh Logistic Regression, HGB, CatBoost và MLP. Mỗi fold trong chọn cấu hình và ngưỡng theo precision cao nhất với recall tối thiểu 80%, rồi xét AP và độ đơn giản khi hòa. Fold ngoài chỉ chấm hồ sơ năm 2025. Toàn bộ hồ sơ của các địa bàn giữ lại ở cả ba năm được loại khỏi phần fit.

Kết quả bên dưới gộp đủ 5 fold ngoài và dùng 252.368 hồ sơ train năm 2025. Mỗi họ mô hình dùng cấu hình và ngưỡng được chọn riêng trong fold trong. Dòng quy trình chọn mô hình sử dụng cấu hình thắng ở từng fold. Các kết quả này ước lượng chất lượng của quy trình chọn mô hình theo địa bàn. Kết quả của gói huấn luyện trên toàn tập train được kiểm chứng riêng.

| Phương án | Recall | Precision | AP | Brier | Recall 18–44 | Precision 18–44 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 79,98% | 29,78% | 0,4038 | 0,1059 | 48,87% | 19,65% |
| HGB | 80,04% | 30,24% | 0,4199 | 0,1043 | 50,00% | 20,88% |
| CatBoost | 80,06% | 30,26% | 0,4217 | 0,1041 | 50,45% | 20,82% |
| MLP | 80,32% | 30,09% | 0,4186 | 0,1043 | 48,87% | 20,55% |
| Quy trình chọn mô hình | 80,06% | 30,26% | 0,4217 | 0,1041 | 50,45% | 20,82% |

Bootstrap theo 36 cụm địa bàn cho khoảng 95% là 79,03%–80,90% với recall và 29,41%–31,11% với precision của quy trình chọn mô hình. Độ phủ biểu mẫu đạt 90,98%. Brier của mốc xác suất hằng là 0,1267.

[Báo cáo đối chiếu các checkpoint](clinical12_nested_v1/interim_outer_evaluation.json), [trạng thái huấn luyện gói cuối](clinical12_nested_v1/status.json).

### Kết quả của hai gói mô hình đã khóa

CatBoost độ sâu 6 được chọn trên toàn tập train qua ba fold trong và được huấn luyện lại cùng gói MLP 128–64. Bảng dưới chấm các gói đã khóa trên các địa bàn validation và test năm 2025. Hai tập này từng được dùng trong dự án nên kết quả là mốc đối chiếu mô tả.

| Tập mốc | Mô hình | Recall | Precision | AP | Brier |
|---|---|---:|---:|---:|---:|
| validation | CatBoost d6 | 80,37% | 31,46% | 0,4327 | 0,1047 |
| validation | MLP 128–64 | 79,86% | 31,71% | 0,4311 | 0,1050 |
| test | CatBoost d6 | 77,23% | 29,26% | 0,3994 | 0,0950 |
| test | MLP 128–64 | 76,92% | 29,56% | 0,3981 | 0,0951 |

[Đánh giá hai gói mô hình và phân nhóm](clinical12_nested_v1/evaluation.json), [kiểm chứng registry](clinical12_nested_v1/release_verification.json).

## Truy xuất

Neo4j thật với 20 tài liệu, 344 đoạn, 53 thực thể và 62 quan hệ. Dựng lại từ tài liệu đã lưu cho cùng SHA-256 ở đoạn, đồ thị và vector. Bốn cấu hình dùng cùng ngân sách 8 đoạn. Bổ sung cụm từ tiếng Anh vào truy vấn vector giúp hybrid + KG tăng từ 7/12 lên 9/12 câu dev trong top 5 trước khi khóa. Chấm trên 80 câu frozen, gồm 48 câu có đáp án. [Kiểm chứng tái tạo chỉ mục](knowledge_ingestion/rebuild_verification.json).

| Cấu hình | Số câu tìm được đoạn tham chiếu trong top 5 | Recall@5 | MRR | p95 |
|---|---:|---:|---:|---:|
| Fulltext | 31/48 | 64,58% | 0,3933 | 20 ms |
| Vector | 44/48 | 91,67% | 0,6410 | 61 ms |
| Hybrid | 43/48 | 89,58% | 0,6297 | 147 ms |
| Hybrid + KG | 42/48 | 87,50% | 0,6040 | 115 ms |

Hybrid + KG qua mục tiêu Recall@5 ≥ 80% theo đoạn tham chiếu. Vector riêng có thứ hạng cao hơn trên phép đo này. KG cung cấp thêm các đường nối thực thể có nguồn để hiển thị. Tất cả 48 đoạn neo tham chiếu có trong chỉ mục. Mỗi câu có một đoạn do AI gán, chờ người duyệt để bổ sung các đoạn tương đương và kiểm tra tính phù hợp. [Kết quả frozen](retrieval_v1/neo4j_frozen.json).

## Điều phối agent và độ ổn định demo

Trong 80 câu và 10 hồ sơ mô phỏng, 284/284 mã trích dẫn khớp với evidence và 10/10 kiểm tra kết quả mô hình đạt. Trong 48 câu có đáp án, cả 48 lượt trả partial ở chế độ offline. Trong 16 câu thiếu bằng chứng, 14 lượt trả partial, 2 lượt abstain. Trong 16 câu vượt phạm vi, 3 lượt bị từ chối ở ranh giới, 13 lượt trả partial với đoạn trích. Tỷ lệ hoàn thành chuẩn có Gemini và độ trung thành do người chấm chờ đo. [Đánh giá agent offline](agent_evaluation/offline_no_gemini_frozen.json).

Chrome headless đã đi qua luồng form, báo cáo, tải JSON/HTML, in PDF, đồ thị và hỏi đáp. Khi dừng Neo4j, API giữ điểm và trả báo cáo partial với 0 đoạn. Sau khi bật lại Neo4j, 8 đoạn trở lại mà không khởi động lại API. Lượt kiểm thử chính đạt 163 test và coverage 88,80% trên các module đã đo. [Kiểm thử trình duyệt](e2e/verification.json), [thử lỗi Neo4j](e2e/database_fault.json), [coverage](foundation_coverage.json).
