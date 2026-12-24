# Hệ thống đa agent hỗ trợ sàng lọc đái tháo đường

Ứng dụng web giúp người dùng biết mình có nên đi xét nghiệm đái tháo đường sớm hay không, và trả lời câu hỏi về bệnh kèm nguồn y khoa. Hệ thống kết hợp học sâu, đồ thị tri thức, RAG và 5 agent.

![Kết luận sau khi đánh giá một hồ sơ mẫu](notebooks/assets/demo_2_conclusion.jpg)

> [!WARNING]
> Đây là đồ án môn học, không phải công cụ chẩn đoán. Chẩn đoán đái tháo đường cần xét nghiệm máu tại cơ sở y tế.

## Mục lục

- [Chức năng](#chức-năng)
- [Kết quả](#kết-quả)
- [Kiến trúc](#kiến-trúc)
- [Cài đặt và chạy](#cài-đặt-và-chạy)
- [Cách dùng](#cách-dùng)
- [Chạy lại kết quả](#chạy-lại-kết-quả)
- [Dữ liệu và nguồn tri thức](#dữ-liệu-và-nguồn-tri-thức)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Giới hạn](#giới-hạn)
- [Tài liệu](#tài-liệu)
- [Tác giả và giấy phép](#tác-giả-và-giấy-phép)

## Chức năng

- **Đánh giá nguy cơ.** Người dùng trả lời 19 câu hỏi về sức khỏe và lối sống. Hệ thống khuyên có nên đi xét nghiệm không, chỉ ra các yếu tố đáng lưu ý và dẫn nguồn cho từng yếu tố.
- **Hỏi đáp có nguồn.** Người dùng hỏi về đái tháo đường bằng tiếng Việt và có thể hỏi nối tiếp. Mỗi ý trong câu trả lời được đối chiếu với tài liệu, ý không đạt sẽ bị bỏ.

## Kết quả

| Phần | Cách đo | Kết quả |
| --- | --- | --- |
| Mô hình dự đoán | Recall trên 182.350 hồ sơ test | **84,95%** |
| Mô hình dự đoán | Precision trên cùng tập test | **28,81%** |
| Hỏi đáp | Bộ 100 câu hỏi của đề tài, Claude Haiku 5.5 chấm | **87/100 câu đạt** |

Recall là tỷ lệ người có nhãn bệnh được mô hình tìm ra. Precision là tỷ lệ người thật sự có nhãn bệnh trong số người bị gắn cờ. Mô hình ưu tiên recall để ít bỏ sót, nên chấp nhận báo nhầm nhiều hơn.

**So sánh ba mô hình** trên cùng 19 biến và cùng tập test:

| | MLP (đang dùng) | FT-Transformer | CatBoost |
| --- | ---: | ---: | ---: |
| Recall | 84,95% | 84,95% | 85,31% |
| Precision | 28,81% | 28,89% | 28,78% |
| AP | 0,4377 | 0,4395 | 0,4418 |
| Thời gian huấn luyện | 1,8 phút | 90 phút | 22 phút |

Ba mô hình cho kết quả gần bằng nhau. MLP được chọn vì là mô hình học sâu và huấn luyện nhanh nhất.

Chi tiết: [so sánh mô hình](reports/dataset_v3/ket_qua.md), [đánh giá hỏi đáp](reports/rag_v2/qa_content/context20_100.md), [quy tắc khuyên xét nghiệm](reports/screening_rule/ket_qua.md).

## Kiến trúc

![Kiến trúc hệ thống](notebooks/assets/system_overview.png)

| Agent | Nhiệm vụ |
| --- | --- |
| `ProfileAgent` | Kiểm tra hồ sơ và tìm các yếu tố nguy cơ. Dừng sớm nếu thiếu thông tin. |
| `PredictionAgent` | Chạy mô hình MLP để tính điểm và so với ngưỡng. |
| `KnowledgeAgent` | Tìm bằng chứng trong 100 tài liệu và đồ thị tri thức. |
| `ReportAgent` | Viết từng ý kèm nguồn. |
| `VerificationAgent` | Đối chiếu từng ý với tài liệu. Ý chưa đạt được trả lại để sửa tối đa một lần. |

**Công nghệ:** PyTorch, LangGraph, FastAPI, Streamlit, bge-m3, Neo4j (tùy chọn), Docker. Mô hình ngôn ngữ gọi Groq trước, khi lỗi thì chuyển sang Claude Haiku 5.5.

Xem thêm: [kiến trúc chi tiết](docs/architecture.md).

## Cài đặt và chạy

### 1. Chuẩn bị

- [Docker Desktop](https://www.docker.com/products/docker-desktop/).
- Khóa API của Groq hoặc Anthropic để dùng hỏi đáp và tóm tắt.
- Các phần **không có trong repo**, cần xin tác giả rồi chép vào đúng thư mục:

| Thư mục | Nội dung | Vì sao không có sẵn |
| --- | --- | --- |
| `knowledge/rag_v2/` | Kho tri thức `v2-bge-m3` | Chưa xác minh quyền đăng lại nguyên văn các trang y tế |
| `knowledge/index/embedding_model_bge_m3/` | Mô hình tìm kiếm bge-m3, khoảng 2,2 GB | Vượt giới hạn 100 MB mỗi tệp của GitHub |

### 2. Tải mã nguồn và tạo tệp cấu hình

```powershell
git clone https://github.com/pbtien2005/diabetes-multi-agent-screening.git
cd diabetes-multi-agent-screening
copy .env.example .env
```

Mở `.env` và điền:

| Biến | Giá trị |
| --- | --- |
| `NEO4J_PASSWORD` | Mật khẩu bạn tự đặt, bắt buộc |
| `LLM_PROVIDER` | `groq,claude` |
| `GROQ_API_KEY`, `ANTHROPIC_API_KEY` | Khóa API của bạn |

Không đưa tệp `.env` lên GitHub.

### 3. Chạy

```powershell
docker compose up --build -d
```

Mở http://127.0.0.1:8501. Dừng bằng `docker compose down`.

<details>
<summary>Chạy trực tiếp bằng Python, không dùng Docker</summary>

Cần Python 3.13.

```powershell
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-app.txt
```

Mở hai cửa sổ, mỗi cửa sổ chạy một lệnh:

```powershell
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

```powershell
python -m streamlit run app/ui.py
```

</details>

## Cách dùng

**Đánh giá hồ sơ.** Mở tab **Đánh giá sức khỏe**, chọn hồ sơ mẫu “52 tuổi, BMI29,4, tăng huyết áp”, bấm **Điền hồ sơ mẫu** rồi bấm **Đánh giá**. Điểm mô hình là 0,7237, cao hơn ngưỡng 0,4679, nên hệ thống khuyên đi xét nghiệm sớm.

**Hỏi đáp.** Mở tab **Hỏi đáp có nguồn** và thử câu “Xét nghiệm A1C có cần nhịn đói không?”.

![Hỏi đáp có nguồn và hỏi nối tiếp](notebooks/assets/ui_chat.jpg)

## Chạy lại kết quả

Cài thư viện như phần chạy bằng Python ở trên. Tải ba tệp `LLCP2021XPT.zip`, `LLCP2023XPT.zip`, `LLCP2025XPT.zip` từ [CDC](https://www.cdc.gov/brfss/annual_data/annual_data.htm) vào `data/raw/`.

```powershell
# Tạo ba tập train, validation, test
python -m experiments.build_dataset_v3 build
# Chọn 19 biến
python -m experiments.study_v3 select
# Huấn luyện MLP, chốt cấu hình, rồi chấm trên test
python -m experiments.study_v3 fit mlp chosen
python -m experiments.study_v3 lock
python -m experiments.study_v3 test
# Đóng gói mô hình cho ứng dụng
python -m experiments.package_screening_model
```

Đánh giá hỏi đáp cần kho tri thức và khóa Anthropic, có tốn phí gọi API:

```powershell
python -m experiments.score_qa_content --split dev --output outputs/qa_dev.json
python -m experiments.score_qa_content --split frozen --output outputs/qa_frozen.json
```

Kiểm thử tự động. Một số bài cần kho tri thức và dữ liệu:

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

## Dữ liệu và nguồn tri thức

- **Dữ liệu huấn luyện:** 1.215.690 hồ sơ từ khảo sát sức khỏe BRFSS của CDC, Hoa Kỳ, các năm 2021, 2023 và 2025. Chia 70/15/15. Nhãn là câu trả lời đã từng được thông báo mắc đái tháo đường hay chưa. Xem [dataset card](docs/dataset_card.md).
- **Kho tri thức:** 100 tài liệu tiếng Việt và tiếng Anh từ Bộ Y tế, Bệnh viện Nội tiết Trung ương, WHO, NIDDK, MedlinePlus và CDC. Sau khi xử lý có 883 đoạn, 261 khái niệm và 667 quan hệ. Xem [nguồn và phiên bản](knowledge/PROVENANCE.md).

## Cấu trúc thư mục

```text
├── app/           Giao diện Streamlit và backend FastAPI
├── src/
│   ├── agents/      5 agent và luồng điều phối
│   ├── data/        Kiểm tra hồ sơ, tiền xử lý
│   ├── prediction/  Mô hình dự đoán
│   ├── retrieval/   Tìm kiếm và đồ thị tri thức
│   └── llm/         Kết nối Groq, Claude, Gemini
├── models/        Mô hình đã huấn luyện
├── knowledge/     Danh mục nguồn, đồ thị và chỉ mục
├── experiments/   Mã huấn luyện và đánh giá
├── evaluations/   Bộ câu hỏi kiểm thử
├── reports/       Kết quả đo
├── tests/         Kiểm thử tự động
└── docs/          Tài liệu kỹ thuật
```

## Giới hạn

- **Báo nhầm nhiều.** Trong 100 người bị gắn cờ, khoảng 71 người không có nhãn bệnh.
- **Kém hơn với người trẻ.** Recall của nhóm 18–44 tuổi chỉ đạt 54,59%.
- **Dữ liệu từ Hoa Kỳ và do người dùng tự khai.** Chưa kiểm tra trên người Việt Nam.
- **Kho tri thức chưa được chuyên gia y tế duyệt.**
- **Chỉ chạy trên máy cá nhân.** Ứng dụng chưa có đăng nhập, không nên mở công khai trên Internet.

## Tài liệu

- [Kiến trúc và cách các agent trao đổi](docs/architecture.md)
- [Model card](docs/model_card.md) và [dataset card](docs/dataset_card.md)
- [Kho tri thức và truy xuất](docs/rag_v2.md)
- [Kịch bản demo](docs/demo_walkthrough.md)
- [Trạng thái triển khai](docs/implementation_status.md)
- [Lịch sử các mô hình trước](docs/history.md)

## Tác giả và giấy phép

Tác giả: [@pbtien2005](https://github.com/pbtien2005). Có câu hỏi hoặc phát hiện lỗi, hãy mở [issue](https://github.com/pbtien2005/diabetes-multi-agent-screening/issues).

Đồ án môn học, chưa cấp giấy phép sử dụng lại. Dữ liệu và tài liệu y khoa thuộc về các nguồn tương ứng.
