# Hệ thống đa agent hỗ trợ sàng lọc bệnh đái tháo đường

**Đề tài:** Xây dựng hệ thống đa agent hỗ trợ sàng lọc bệnh đái tháo đường kết hợp học máy/học sâu, Knowledge Graph và RAG.

## Mô tả

Xây dựng hệ thống tiếp nhận thông tin sức khỏe của người dùng, sử dụng mô hình học máy/học sâu để đánh giá nguy cơ đái tháo đường, đồng thời truy xuất kiến thức y khoa để cung cấp bằng chứng và giải thích kết quả. Các agent phối hợp xử lý dữ liệu, gọi mô hình, tra cứu tri thức và tổng hợp báo cáo.

## Bản demo local và notebook đã chạy

Đầu ra chính là [notebook có code và output đã thực thi](notebooks/01_full_system.ipynb). Dùng [hướng dẫn gói nộp](docs/submission.md) để tái tạo demo trên máy mới và [kịch bản trình bày](docs/demo_walkthrough.md) để thử một hồ sơ mẫu.

Demo dùng mạng nơ-ron MLP với 19 câu trả lời sức khỏe, huấn luyện trên 850.996 hồ sơ BRFSS ba năm. Trên 182.350 hồ sơ test, mô hình đạt recall 84,95% và precision 28,81%. [Model card](docs/model_card.md), [so sánh ba mô hình](reports/dataset_v3/ket_qua.md).

Báo cáo mở đầu bằng kết luận có nên đi xét nghiệm. Luật cố định trong `src/screening.py` ghép cờ của mô hình với tiêu chí của Bộ Y tế (Quyết định 5481/QĐ-BYT). [Kết quả đo](reports/screening_rule/ket_qua.md).

Phần giải thích nêu các yếu tố nguy cơ của người dùng bằng câu soạn sẵn có nguồn (`src/factors.py`), không gọi mô hình ngôn ngữ. Nút **Viết tóm tắt cho tôi** gọi mô hình ngôn ngữ để viết một đoạn ngắn đã qua kiểm chứng. [Kết quả đo](reports/factor_explanation/ket_qua.md).

Kho tri thức `v2-bge-m3` có 100 tài liệu tiếng Việt và tiếng Anh, 883 đoạn, 261 khái niệm và 667 quan hệ. Hỏi đáp đạt 87/100 câu trên bộ kiểm thử của đề tài. [Kết quả](reports/rag_v2/qa_content/context20_100.md).

API điều phối năm agent bằng LangGraph với hai nhánh song song và tối đa một lượt sửa báo cáo. Mô hình ngôn ngữ được gọi theo thứ tự Groq rồi Claude Haiku 5.5. Khi không có mô hình nào dùng được, báo cáo đánh giá vẫn đầy đủ, còn đoạn tóm tắt không tạo được và phần hỏi đáp chỉ hiển thị đoạn trích. Bộ kiểm thử có 675 test đạt. [Trạng thái triển khai](docs/implementation_status.md).

Chạy demo từ thư mục dự án sau khi cấu hình `NEO4J_PASSWORD` trong `.env`:

```powershell
docker compose up --build -d
```

Mở [giao diện local](http://127.0.0.1:8501). Điền `GROQ_API_KEY`, `ANTHROPIC_API_KEY` và `LLM_PROVIDER=groq,claude` tại máy để bật mô hình ngôn ngữ. Gói Docker đã được dựng lại với mô hình 19 biến ngày 24/12/2026, xem `reports/docker_verification_screening19.json`. Mô hình tìm kiếm trong `knowledge/index` được gắn vào khi chạy, nên thư mục này phải có sẵn trên máy. Nếu `.env` đã tồn tại, sửa tệp đó, không chép đè mật khẩu Neo4j. Xem bằng chứng tại `reports/docker_verification.json` và `reports/e2e/verification.json`.

### Phần không có trong repo

Tải repo về là đọc được mã nguồn, mô hình 19 biến và kết quả đánh giá. Để chạy demo đầy đủ, cần chép thêm từ máy của tác giả:

- `knowledge/rag_v2/`: kho tri thức `v2-bge-m3`. Không đăng công khai vì chưa xác minh quyền đăng lại nguyên văn các trang y tế.
- `knowledge/index/embedding_model_bge_m3/`: mô hình tìm kiếm, khoảng 2,2 GB, vượt giới hạn 100 MB mỗi tệp của GitHub.
- `data/`: dữ liệu BRFSS, tải từ CDC. Chỉ cần khi huấn luyện lại.
- `.env`: tạo từ `.env.example` và điền khóa của bạn.

Tái tạo dữ liệu, mô hình 19 biến và báo cáo:

```powershell
python -m experiments.build_dataset_v3 build
python -m experiments.study_v3 select
python -m experiments.study_v3 fit mlp chosen
python -m experiments.study_v3 lock
python -m experiments.study_v3 test
python -m experiments.package_screening_model
python -m experiments.build_notebook --execute
```

Các lệnh của phiên bản 12 biến và kho 20 tài liệu:

```powershell
python -m experiments.train_clinical12
python -m experiments.fetch_knowledge --offline
python -m experiments.prepare_embedding --offline
python -m experiments.build_knowledge_index
python -m experiments.audit_knowledge_sources
python -m experiments.import_neo4j
python -m experiments.ablate_clinical_features
python -m experiments.run_clinical_study
python -m experiments.evaluate_clinical_study
python -m experiments.activate_clinical_model
python -m experiments.evaluate_retrieval --split frozen --backend neo4j
python -m experiments.evaluate_agents
```

Các lệnh offline yêu cầu bản chụp nguồn và embedding đã được tải. Khóa Groq và Claude được cấu hình tại máy qua `.env`; không nhập khóa vào notebook hoặc chat.

Lệnh huấn luyện lưu checkpoint theo fold. Lệnh đánh giá model chỉ đọc validation và test sau khi manifest ghi `selection_complete`. Lệnh kiểm tra kích hoạt đối chiếu kết quả nested, registry, bundle và các trọng số MLP độc lập. Dùng `--activate` sau khi bộ kiểm tra này đạt để cập nhật registry của phiên bản 12 biến. Lệnh đánh giá truy xuất frozen yêu cầu cấu hình khớp khóa đã ghi từ dev. [Kiến trúc](docs/architecture.md), [dataset card](docs/dataset_card.md), [model card](docs/model_card.md), [nguồn tri thức](knowledge/PROVENANCE.md), [kịch bản demo](docs/demo_walkthrough.md).

## Yêu cầu chính

1. **Xây dựng mô hình dự đoán:** Lựa chọn bộ dữ liệu có nhãn, xác định mục tiêu phân loại, tiền xử lý, huấn luyện và đánh giá mô hình; có ít nhất một mô hình học sâu. Mục tiêu dự đoán phải phù hợp với ý nghĩa nhãn của bộ dữ liệu.
2. **Xây dựng kho tri thức:** Thu thập tài liệu có nguồn rõ ràng và xây dựng Knowledge Graph biểu diễn các thực thể, quan hệ liên quan đến bệnh đái tháo đường.
3. **Xây dựng cơ chế truy xuất:** Sử dụng RAG kết hợp truy vấn đồ thị để tìm thông tin phù hợp với hồ sơ hoặc câu hỏi của người dùng.
4. **Thiết kế hệ đa agent:** Phân chia nhiệm vụ cho các agent, xác định cách trao đổi dữ liệu và phối hợp kết quả giữa nhánh dự đoán và nhánh tri thức.
5. **Xây dựng giao diện demo:** Cho phép nhập thông tin, thực hiện đánh giá và xem báo cáo gồm kết quả mô hình, phần giải thích, bằng chứng và nguồn tham khảo.
6. **Đánh giá hệ thống:** Đánh giá chất lượng dự đoán, mức độ phù hợp của thông tin truy xuất và khả năng hoàn thành nhiệm vụ của các agent.

## Cấu trúc thư mục

```text
diabetes_multi_agent_screening/
├── app/                 # Giao diện và ứng dụng demo
├── data/
│   ├── raw/             # Bộ dữ liệu gốc
│   └── processed/       # Dữ liệu sau tiền xử lý
├── docs/                # Thiết kế hệ thống và tài liệu kỹ thuật
├── evaluations/         # Kịch bản và kết quả đánh giá hệ thống
├── experiments/         # Notebook, cấu hình và nhật ký thực nghiệm
├── knowledge/
│   ├── sources/         # Tài liệu y khoa và thông tin nguồn
│   ├── graph/           # Lược đồ và dữ liệu Knowledge Graph
│   └── index/           # Chỉ mục phục vụ truy xuất RAG
├── models/              # Mô hình đã huấn luyện và thông tin phiên bản
├── reports/             # Báo cáo thực nghiệm, bảng và hình
└── src/
    ├── agents/          # Các agent và cơ chế điều phối
    ├── data/            # Đọc, kiểm tra và tiền xử lý dữ liệu
    ├── prediction/      # Huấn luyện, suy luận và đánh giá mô hình
    └── retrieval/       # RAG và truy vấn đồ thị
```

## Sản phẩm bàn giao

- [ ] Mã nguồn.
- [ ] Mô hình MLP 19 biến của demo, kèm FT-Transformer và CatBoost để so sánh.
- [ ] Kho tri thức có nguồn tham khảo và Knowledge Graph.
- [ ] Ứng dụng demo.
- [ ] Báo cáo thực nghiệm về dự đoán, truy xuất và hoạt động của các agent.

Bộ dữ liệu, thuật toán, số lượng agent và công nghệ triển khai do người thực hiện lựa chọn và giải thích.

## Lịch sử phát triển (trước mô hình 19 biến)

Đã khởi tạo cấu trúc thư mục, lưu yêu cầu đề tài và tải một bộ dữ liệu BRFSS 2025 từ CDC cùng codebook. Đã kiểm tra trực tiếp 356.158 bản ghi và đối chiếu các nhãn với codebook; xem [báo cáo kiểm tra dữ liệu](reports/brfss_2025_dataset_review.md) và script `experiments/inspect_brfss_2025.py`.

Đã chạy thử bài toán ba lớp và nhị phân trên cùng nhóm khảo sát. [Tập nhị phân](data/processed/brfss_2025_binary.csv) có 352.705 dòng. Nhãn `diabetes_reported` bằng 1 khi `DIABETE4=1`, bằng 0 khi `DIABETE4=3` hoặc `4`. Loại trường hợp chỉ mắc khi mang thai, không biết, từ chối và thiếu nhãn. Nhãn phản ánh chẩn đoán do người tham gia khai trong khảo sát.

Cột `split` đánh dấu `train`, `validation`, `test` theo bang hoặc vùng lãnh thổ. Khi huấn luyện, dùng 11 cột đặc trưng liệt kê trong [báo cáo nhị phân](reports/brfss_2025_binary.json). BMI đã đổi về kg/m². Ô trống biểu thị giá trị thiếu. Nếu cần điền khuyết, chuẩn hóa hoặc mã hóa biến phân loại cho MLP, chỉ học các tham số từ tập train. Có thể tái tạo dữ liệu và kết quả thử bằng `python experiments/prepare_binary.py` từ thư mục dự án.

Đã thực hiện [kế hoạch huấn luyện](docs/ke_hoach_huan_luyen.md) với 14 cấu hình gồm Logistic Regression, HistGradientBoosting và MLP. [Báo cáo huấn luyện và test](reports/binary_v1/ket_qua_huan_luyen.md) ghi tiêu chí chọn, ngưỡng, độ dao động theo seed và đánh giá theo nhóm. Mô hình được chọn là HistGradientBoosting cân bằng lớp, lưu tại `models/binary_v1/selected`. Recall test 70,99%, precision 30,53%, ROC-AUC 0,8134. Recall nhóm 18–44 tuổi là 22,92%. Điểm đầu ra được dùng dưới dạng điểm mô hình chưa hiệu chỉnh xác suất.

Chạy từ thư mục dự án trong môi trường theo `requirements-ml.txt`.

```powershell
python -m experiments.train_binary train
python -m experiments.train_binary evaluate
python -m experiments.verify_training
python -m src.prediction.predict --input experiments/example_profile.json
```

Lệnh train/evaluate đọc kết quả đã hoàn thành khi có sẵn. Các mô hình, ngưỡng và dữ liệu của lần chạy được lưu kèm mã băm. `PredictionAgent.run(profile)` là đầu vào cho nhánh dự đoán, nhận đúng 11 trường đặc trưng và hỗ trợ giá trị thiếu bằng `null`.

Vòng so sánh tiếp theo đã chạy 6 cấu hình HGB và 6 cấu hình CatBoost trên cùng 11 đặc trưng, cùng hai lượt thêm 5 đặc trưng với cấu hình cố định. [Báo cáo so sánh](reports/comparison_v2/ket_qua_so_sanh.md) ghi kết quả validation, phân tích người trẻ và kiểm tra mô hình đã lưu. Ứng viên CatBoost mở rộng đạt precision 32,94% ở recall toàn tập 75%, recall nhóm trẻ 27,08%. Các kết quả vòng này là kết quả phát triển trên validation đã sử dụng. Lệnh suy luận ứng viên nằm trong báo cáo.

## Chọn feature trên BRFSS gộp ba năm

Đã chuẩn hóa 22 biến chung của BRFSS 2021, 2023 và 2025, tạo 818.419 dòng train thuộc các bang train, cùng validation 49.950 và test 50.387 dòng 2025 theo thành viên cũ. Tệp mới nằm tại `data/processed/brfss_multiyear/`, có metadata năm, bang và số dòng nguồn.

[Báo cáo feature importance](reports/brfss_feature_selection/ket_qua.md) gồm Permutation Importance lặp 5 lần trong từng bang validation, phân tích riêng nhóm trẻ, ba lượt bỏ nhóm biến và ba lượt top-k. Bộ top15 được chọn theo dung sai định trước trên validation; bundle tại `models/brfss_feature_selection/top15/`. Recall test của bộ này là 77,47%, precision 29,74%, nên hai mốc 80%/40% chưa cùng đạt. Nghiên cứu này đánh giá bộ biến; tác dụng riêng của tăng số dòng cần đối chứng một năm và ba năm với cùng cấu hình.

## Nhánh NHANES lưu trữ, không dùng trong hệ thống BRFSS hiện tại

Sau khi người dùng chọn ưu tiên nhãn rõ và chấp nhận dưới 100.000 hồ sơ, đã tạo nhánh NHANES theo [báo cáo benchmark](reports/nhanes_benchmark/ket_qua.md). Nhãn bằng 1 khi khai từng được chẩn đoán hoặc HbA1c ≥6,5%. Đầu vào có đường huyết đói và loại các trường tạo nhãn. Chia phát triển 2017–3/2020 thành 3.052 train và 1.071 validation, giữ 3.302 hồ sơ 2021–2023 làm kiểm tra theo thời gian. Các CSV tại `data/processed/nhanes/`.

Logistic Regression được chọn trên validation đạt recall 82,23%, precision 57,42% và Brier 0,0634 trên test thời gian. Khoảng 95% của recall là 78,72–85,77%. Hai mốc 80%/40% đạt bằng ước lượng điểm. Các chỉ số NHANES cần được trình bày cùng định nghĩa nhãn và quần thể mới. Gói tại `models/nhanes_benchmark/lr_glucose/bundle.joblib`.

```powershell
python -m experiments.verify_nhanes
python -m src.prediction.nhanes_predict --input reports/nhanes_benchmark/example_profile.json
```
