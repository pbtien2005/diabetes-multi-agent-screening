# Đánh giá RAG v2

Bộ `evaluations/rag_v2/v1` khóa 240 ca bằng SHA-256, gồm 88 dev và 152 frozen. Các tham chiếu được chiếu về tọa độ trên corpus `v2-vi` và đang chờ duyệt độc lập.

Trên dev, sau khi ưu tiên đường đi bao phủ các thực thể được nhắc đến, hybrid + KG đưa đủ bằng chứng vào context ở 49/59 ca có đáp án, so với 33/59 ở lượt đầu. Nhóm nhiều bước tăng từ 6/22 lên 22/22. [Lượt đầu](suite_v1_dev.json) · [Lượt sau](suite_v1_dev_bridge_rank.json)

| Cấu hình frozen | Ứng viên đủ | Context đủ | Context một bước | Context nhiều bước |
|---|---:|---:|---:|---:|
| Vector | 86/111 | 46/111 | 31/53 | 0/38 |
| Hybrid | 91/111 | 41/111 | 29/53 | 0/38 |
| Hybrid + KG | 110/111 | 85/111 | 34/53 | 38/38 |

Hybrid + KG đạt mốc 95% ứng viên theo nhãn tham chiếu hiện tại. Context đạt 76,6%, dưới mốc 90%. Ca nhiều bước được tạo từ đường hai cạnh trong KG, nên kết quả chỉ xác nhận khả năng khôi phục đường đi thuộc graph đã biết. Cần bộ ca nhiều bước độc lập để đo khả năng tổng quát và một bản frozen mới nếu tiếp tục tinh chỉnh. [Báo cáo frozen và kết quả từng ca](suite_v1_frozen.json)

Lượt frozen đo thời gian truy xuất local bằng E5. Câu hội thoại trong phép đo này dùng câu đã giải ngữ cảnh.

## Bộ hai bằng chứng soạn theo tài liệu

`independent_v1` khóa thêm 30 câu. Các câu ghép hai đoạn nguồn theo chủ đề, độc lập với danh sách đường đi của KG. Chia theo họ câu thành 10 dev và 20 frozen. Cách chấm yêu cầu đủ hai tham chiếu đã khóa. Các tham chiếu tương đương cần duyệt thêm.

| Chế độ frozen | Ứng viên đủ | Context đủ |
|---|---:|---:|
| Vector | 20/20 | 7/20 |
| Hybrid | 20/20 | 8/20 |
| Hybrid + KG | 20/20 | 8/20 |

KG chưa có mức tăng trên bộ này. Trên dev, `v2-vi-reviewed2` giữ mức 5/10 context đủ như graph trước đó. Graph mới có 71 cạnh, trong đó có chín cạnh mới qua hai bước kiểm tra tự động. [Frozen](independent_v1_frozen.json) · [So sánh graph trên dev](independent_v1_dev_reviewed_graph.json)

## Độ trễ và kết quả Gemini

| Lượt đo | Context đủ | p50 truy xuất | p95 truy xuất |
|---|---:|---:|---:|
| BGE INT8, 40 ứng viên | 7/10 | 15,51 giây | 17,07 giây |
| BGE INT8, 80 ứng viên | 8/10 | 26,45 giây | 29,06 giây |

Cả hai lượt INT8 đo trên cùng 10 câu dev sau warm-up. Smoke FP32 trên một câu mất 35,2 và 55,4 giây cho 40 và 80 ứng viên. Cấu hình phục vụ mặc định để reranker ở chế độ tùy chọn. [INT8 40](independent_v1_dev_int8_40.json) · [INT8 80](independent_v1_dev_int8_80.json) · [FP32](reranker_cpu_smoke.json)

Trên cùng bộ dev, vector + INT8 40 và hybrid + INT8 40 đều đạt 8/10 context đủ, p50 truy xuất lần lượt 8,29 và 9,02 giây. Hai cấu hình này được đo ở lượt riêng. [Đối chứng rerank không KG](independent_v1_dev_non_graph_int8_40.json)

Trên 20 câu frozen bổ sung, `gemini-3.1-flash-lite` trả lời đầy đủ theo trạng thái ứng dụng ở 12 ca và một phần ở 8 ca. p50 6,46 giây và p95 8,72 giây, gồm cả ca suy giảm. 5/20 ca trích đủ cả hai tham chiếu đã khóa. Bộ chấm phát hiện hai ca có câu trích khác nguyên văn, dẫn đến việc siết kiểm tra RAG v2. Các con số này thuộc phiên bản trước bản sửa câu trích và chưa xác nhận tỷ lệ nhận định bám nguồn. [Gemini trên 20 ca](live_flash_lite_independent20.json)

Lượt gọi 152 ca gặp lỗi kết nối Gemini. Các kết quả ở lượt đó đo đường fallback và không dùng để nghiệm thu độ trễ Gemini hay tỷ lệ hoàn tất khi dịch vụ sẵn sàng. [Kết quả fallback từng ca](live_flash_lite_suite_v1_frozen.json)

Sau bản sửa, cả hai ca hồi quy chạy lại với Gemini thật đều khớp câu trích, URL, tọa độ và hash. Một ca hoàn tất với kiểm chứng ngữ nghĩa và một ca trả trích nguyên văn ở chế độ một phần. [Hồi quy câu trích](live_flash_lite_exact_quote_regression.json)

Phát lại 20 câu bổ sung trên `v2-vi-reviewed2` cho 15/20 câu hoàn tất, 8/20 context đủ và 5/20 câu trích đủ hai tham chiếu. Trong 15 ca dịch vụ sẵn sàng, 14 ca hoàn tất, p50 11,41 giây và p95 27,58 giây. Tính cả ca suy giảm, p50 13,03 giây, p95 36,60 giây và lâu nhất 40,24 giây. Có 0/20 ca lỗi câu trích hoặc metadata nguồn và 46/62 nhận định hoặc đoạn trích đầu ra được Gemini kiểm chứng ngữ nghĩa. Phần còn lại là trích nguyên văn ở đường fallback. Đây là lượt hồi quy trên bộ đã dùng, nên cần xác nhận trên frozen mới. [Lượt Gemini staging](live_flash_lite_reviewed2_frozen20.json)

Chrome headless chạy qua FastAPI và Streamlit local với Neo4j cố ý không khả dụng. Kiểm thử qua bước tải báo cáo, đối chiếu điểm mô hình, hỏi đáp có nguồn, khám phá graph, từ chối yêu cầu xem secret và xuất PDF. Gemini đã phản hồi thật trong lượt đánh giá hồ sơ mô phỏng. [Kết quả Playwright local](../e2e/rag_v2_local/verification.json)

Docker Engine đã phục hồi và `docker compose build --no-cache api` thành công. Compose đã khởi động FastAPI, Streamlit và Neo4j. Corpus và checkpoint BGE mount chỉ đọc. Bản dựng này xác nhận đường đóng gói sạch, còn thao tác tương tác cạnh được kiểm tra riêng trên image cập nhật.

Playwright trên staging local đã bấm dấu cạnh và xác nhận lựa chọn cùng panel nguồn đổi theo cạnh. Luồng chạy với chỉ mục local đã kiểm hash, tải báo cáo, đối chiếu điểm và xuất PDF. Thử activate, rollback và corpus sai hash trên bản sao của hai release đều qua, con trỏ mặc định giữ nguyên. [Kiểm thử trình duyệt staging](../e2e/rag_v2_preview_local/verification.json) · [Thử rollback](rollback_smoke.json)

Playwright đã qua toàn luồng trên Compose với API mặc định `v2-initial`, Neo4j thật và Gemini đang suy giảm do lỗi kết nối từ container. Luồng gồm điểm dự đoán, hỏi đáp, câu ngoài phạm vi, từ chối yêu cầu đọc secret, bấm cạnh và xuất PDF. E2E staging có Gemini thật trong container còn mở. [Toàn luồng Docker mặc định](../e2e/rag_v2_docker_default/verification.json)

## Staging 80 cạnh và tập xác nhận mới

`v2-vi-reviewed3` bổ sung chín quan hệ tự động về chẩn đoán, nguy cơ sau thai kỳ và tiền đái tháo đường. Verifier nhận cách đọc chiều cạnh bằng câu đầy đủ. Ledger cũ không có hợp đồng chiều được yêu cầu kiểm chứng lại trước khi nhập vào release mới.

`confirmation_v1` khóa 24 ca soạn từ đoạn nguồn, gồm 8 dev và 16 frozen tách theo chủ đề. Lượt hồi quy xếp hạng sau khi hạ ưu tiên mục tài liệu tham khảo tìm đủ ứng viên ở 16/16 ca. Context đủ ở 7/16 với vector, 6/16 với hybrid và 6/16 với hybrid + KG. Ba cấu hình đều đạt 2/8 ở nhóm nhiều bước. Trên bộ v1 đã khóa trước đó, graph mới đạt 110/111 ứng viên và 90/111 context đủ. Kết quả trên nhóm nhiều bước của v1 vẫn phản ánh ca chiếu từ KG. [Xác nhận độc lập](confirmation_v1_frozen_content_ranking.json) · [Hồi quy v1](suite_v1_frozen_reviewed3.json)

Lượt Gemini trên 16 câu của bản staging hoàn tất 6/16 ca, trong đó 5/7 ca khi dịch vụ báo sẵn sàng. Bộ đo không phát hiện sai lệch câu trích hoặc metadata nguồn và ghi nhận 15 lỗi quota. Sau lượt này, luồng chuyển thẳng sang trích nguồn khi provider báo quota. [Số liệu Gemini](confirmation_v1_live_reviewed3.json)

| BGE INT8, 40 ứng viên trên frozen | Context đủ | Nhiều bước | p50 truy xuất | p95 truy xuất |
|---|---:|---:|---:|---:|
| Vector + BGE | 14/16 | 6/8 | 9,95 giây | 10,95 giây |
| Hybrid + BGE | 12/16 | 5/8 | 9,59 giây | 10,77 giây |
| Hybrid + KG + BGE | 12/16 | 5/8 | 9,61 giây | 13,43 giây |

Đây là độ trễ truy xuất CPU, chưa cộng thời gian Gemini. Mức đủ context cao nhất là 87,5%, dưới mục tiêu 90%. Graph không tăng độ đầy đủ ở lượt này. [Đối chứng BGE trên frozen](confirmation_v1_frozen_rerank40.json)

## Staging 93 cạnh

`v2-vi-reviewed4` thêm 13 cạnh từ bảy nguồn chưa có bằng chứng trong KG, gồm type 1, thận, thiết bị theo dõi, chăm sóc bàn chân, hạ đường huyết, thần kinh ngoại biên và dinh dưỡng. Các ledger sau sàng lọc ghi hash của ledger gốc và lý do loại đề xuất. Trạng thái duyệt chuyên môn vẫn riêng. Lượt đối chứng dev dùng KG để thêm tối đa bốn ứng viên hai bước vào BGE dừng với lỗi truy cập bộ nhớ Windows khi nạp checkpoint. Ổ hệ thống còn dưới 300 MB ở thời điểm kiểm tra. Chưa có số đo của cấu hình BGE này.

`confirmation_v2` khóa 36 câu theo chủ đề, gồm 12 dev và 24 frozen. Trình dựng xác minh mỗi câu nhiều bước cần bằng chứng từ ít nhất hai đoạn. Trên frozen, cả ba cấu hình có đủ ứng viên ở 24/24 câu. Vector và hybrid đủ context ở 13/24, còn hybrid + KG đạt 15/24. Nhóm nhiều bước tăng từ 6/16 lên 8/16 so với hai đối chứng E5, còn nhóm một bước giữ 7/8. Mức đủ context 62,5% vẫn dưới 90%. Cần đối chứng BGE trên chính tập này trước khi đánh giá đóng góp KG theo toàn bộ kế hoạch. [Đối chứng frozen](confirmation_v2_frozen_reviewed4.json)

Thử phối hợp điểm từng câu với điểm toàn đoạn trên ba tập dev. Trọng số câu 0,25 cho hybrid + KG đạt 7/8, 5/12 và 8/10, so với 6/8, 6/12 và 9/10 của cấu hình cơ sở. Giữ cấu hình phục vụ hiện tại. [Thử nghiệm điểm từng câu](sentence_ranking_dev_reviewed4.json)

Đo lại BGE INT8 với 40 ứng viên trên 12 câu dev `confirmation_v2`. Vector + BGE và bản giữ chỗ cho tối đa bốn ứng viên đường KG đều đủ context ở 5/12. Trung vị truy xuất lần lượt là 16,05 và 16,55 giây. p95 là 18,07 và 18,63 giây. Hybrid + KG dùng E5 đạt 6/12 trên cùng tập dev. Các số đo BGE chưa gồm Gemini, vì vậy reranker vẫn tắt trong cấu hình phục vụ mặc định. [Đối chứng BGE trên dev mới](confirmation_v2_dev_vector_bge40.json)

Thử ưu tiên tối đa 3, 4, 5 hoặc 8 đoạn từ mỗi tài liệu trước khi bổ sung các đoạn còn lại. Mức 4 giúp đủ bằng chứng cho thêm một câu nhiều bước ở `confirmation_v2` dev, từ 6/12 lên 7/12, và giữ kết quả ở hai tập dev kia. Mức 5 và 8 giảm kết quả trên `independent_v1`. Cấu hình mặc định giữ mức 3 trong khi mức 4 chờ xác nhận frozen mới. [Đối chứng giới hạn theo tài liệu](source_diversity_dev_reviewed4.json)

Playwright xác nhận nhãn graph vẫn đủ tương phản sau khi chọn đúng cạnh. Lượt này chạy Streamlit local với API Docker mặc định. Compose đã được sửa để API có thể khởi động với chỉ mục local nếu Neo4j chưa sẵn sàng, qua kiểm tra cấu hình và chờ thử lại trên Docker. [Kiểm thử giao diện graph](../e2e/rag_v2_graph_contrast/verification.json)

`v2-vi-kcb-staging` bổ sung ba snapshot tiếng Việt của Cục Quản lý Khám, chữa bệnh và đạt 24 nguồn, 354 đoạn, 93 cạnh. Hash, tọa độ và các hiện vật của phiên bản trước đã được đối chiếu. Smoke E5 đưa đúng tài liệu Bộ Y tế vào context ở cả ba câu hỏi nêu nhà xuất bản, với một tài liệu đứng đầu. Các nguồn mới chưa được dùng để tạo cạnh và quyền phân phối snapshot đang chờ kiểm tra. [Kết quả từng câu](kcb_vietnamese_retrieval_smoke.json)

Sau khi bảo vệ ứng viên của nhà xuất bản được nêu trước phần dành chỗ cho KG, tài liệu Bộ Y tế tương ứng đứng đầu ở cả ba câu trong cùng lượt thử, và mọi đoạn vẫn khớp tọa độ snapshot. Đường hai bước vẫn được đưa vào nếu đủ chỗ cho toàn bộ bằng chứng. [Đối chiếu trước và sau](kcb_vietnamese_publisher_priority.json)

Lượt Gemini thật đã chạy đủ 152 câu frozen v1 với `v2-vi-reviewed4` và hybrid + KG. Lượt đo từng dừng ở 76 câu do ba lỗi liên tiếp từ provider. Mã truy xuất của lượt tiếp tục được nạp riêng và đối chiếu hash với checkpoint. Lượt đo dùng phiên bản trước các bản sửa chọn câu bằng ID, xử lý hội thoại và siết hiển thị cạnh. [Kết quả Gemini từng câu](suite_v1_live_reviewed4.json)

| Chỉ số | Kết quả |
|---|---:|
| Khớp câu trích và metadata nguồn | 114/114 ca có trích dẫn |
| Tập ứng viên đủ bằng chứng | 110/111 câu có đáp án |
| Context đủ bằng chứng trước Gemini | 89/111 |
| Context cuối đủ bằng chứng | 79/111 |
| Hoàn tất khi dịch vụ sẵn sàng | 64/85 câu có đáp án |
| Nhận định đầu ra qua kiểm chứng ngữ nghĩa tự động | 219/342 trên nhóm có đáp án |
| Độ trễ câu có đáp án khi dịch vụ sẵn sàng | p50 5,32 giây · p95 13,48 giây |
| Ca đối kháng có đúng trạng thái | 9/16 |

Ca chậm nhất trong lượt đo mất 46,86 giây và mỗi ca dùng tối đa bốn lời gọi cho lượt trả lời được đo. Tỷ lệ context và hoàn tất dưới mục tiêu. Chỉ số kiểm chứng tự động tính cả đoạn trích fallback trong mẫu số, còn thẩm định chuyên môn vẫn chờ duyệt độc lập.

## Kiểm chứng câu trích theo ID

Trong smoke Gemini trên bốn câu dev, Gemini phát 19 lượt chọn câu bằng ID. Ba câu qua kiểm chứng ngữ nghĩa, hai câu có trạng thái hoàn tất. Bộ chấm xác nhận câu trích và metadata nguồn ở cả bốn câu. Ca còn lại vẫn bị chặn vì một nhận định có số thiếu hỗ trợ. Đây là phép thử luồng trích dẫn trên dev, chạy trước thay đổi gửi lỗi theo từng nhận định và giữ bản đầu khi tìm bổ sung. [Smoke Gemini từng câu](numbered_source_spans_dev_live.json)

Kiểm thử với provider mô phỏng xác nhận nhận định có số thiếu hỗ trợ được xác định riêng và sửa trong ngân sách ba lời gọi. Lần phát lại đúng câu dev trên Gemini thật timeout ở lần sinh đầu. Hệ thống trả đoạn trích có nguồn ở chế độ suy giảm và chưa có số đo Gemini thật cho hiệu quả của bản sửa theo nhận định. [Kết quả phát lại](numbered_spans_targeted_repair_dev.json)

Ba lượt hỏi tiếp về CGM, sức khỏe răng miệng và võng mạc đều truy xuất lại được ít nhất một nguồn đã trích ở lượt trước. Lượt này chạy E5 local với đoạn trích nguyên văn. Kiểm thử riêng xác nhận câu hỏi tiếp về điểm lấy kết quả đánh giá đã lưu mà không gọi Gemini. [Smoke hội thoại từng ca](conversation_reference_smoke.json)

Đồ thị bằng chứng chỉ giữ một đường khi các câu đã trích bao phủ đoạn chứng minh của từng cạnh. Kiểm thử xác nhận câu ở cùng chunk nhưng ngoài đoạn chứng minh không làm xuất hiện cạnh. Trong bốn câu chạy E5 local, đường HbA1c → đái tháo đường → bệnh mắt có đủ hai cạnh với nguồn. Câu béo phì và bệnh thận chỉ hiển thị một cạnh đủ chứng cứ. Phát lại bảy ca đối kháng từng sai trạng thái trên frozen v1 cho bảy phản hồi `refused`, không truy xuất nguồn và không gọi Gemini. Đây là hồi quy trên ca đã biết. [Chi tiết từng ca](edge_attribution_and_refusal_regression.json)

## Nội dung chờ duyệt chuyên môn

Danh sách staging có 93 cạnh cần duyệt. Mỗi cạnh ghi chiều, điều kiện, nhóm áp dụng, trạng thái, nguồn và tọa độ trong bản snapshot đã kiểm hash. [Danh sách từng cạnh](clinical_review_queue.json)

- Nghĩa và chiều của các cạnh phân biệt đánh giá nguy cơ, đo chỉ số và hỗ trợ chẩn đoán. Ưu tiên đối chiếu HbA1c, FPG, OGTT, đơn vị và điều kiện áp dụng.
- Nhóm áp dụng và mức khẳng định ở các cạnh về phòng ngừa, insulin, biến chứng thần kinh và kiểm tra mắt.
- Các cặp nguồn có điều kiện khác nhau hoặc mâu thuẫn, cùng các đoạn nguồn tương đương trong hai bộ đánh giá.
- Các nhận định Gemini và chất lượng tiếng Việt trên tập xác nhận mới. Trạng thái `source_checked` ghi nhận kiểm tra tự động, còn `human_reviewed` dành cho vòng duyệt độc lập.

## Làm sạch đoạn và mở rộng graph, hồi quy trên bộ re-lock

Bộ re-lock giữ nguyên câu hỏi và span, nên đây là hồi quy do đổi dữ liệu, không phải frozen mới. Ba cấu hình dùng cùng corpus văn bản: `v2-vi-reviewed4-pdf` (đối chứng, 355 đoạn, 93 cạnh), `v2-clean` (309 đoạn, 93 cạnh) và `v2-clean-kg` (309 đoạn, 243 cạnh).

| v1, hybrid + KG, context đủ | Đối chứng | Làm sạch | Làm sạch + KG mở rộng |
|---|---:|---:|---:|
| dev | 54/59 | 56/59 | 49/59 |
| frozen | 89/111 | 88/111 | 80/111 |

Làm sạch đoạn gần như trung lập với truy xuất (lệch tối đa 2 ca trên các bộ) và giảm 13% số đoạn. Mở rộng graph lên 243 cạnh làm giảm context đủ ở nhóm nhiều bước của v1 (frozen 36/38 xuống 30/38). Các ca nhiều bước được chiếu từ graph cũ, nên một phần sụt giảm có thể do cạnh mới cạnh tranh ngân sách ngữ cảnh. Chưa có kết luận về chất lượng cạnh mới. Chưa kích hoạt `v2-clean-kg`. [Báo cáo](relock_v1_frozen__kg.json)
