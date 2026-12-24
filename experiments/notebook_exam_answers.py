"""Section 8 of the report: answers to part 5 (questions 39-51) of the oral question bank."""
from base64 import b64encode
from html import escape
from pathlib import Path
import re

ASSETS = Path(__file__).resolve().parents[1] / "notebooks/assets"
QUESTION, ANSWER = "#1d4ed8", "#c00000"


def painted(text, color):
    """One piece of Markdown in a color. Jupyter sets its own color on code, so code is colored separately."""
    text = re.sub(r"`([^`]+)`", lambda found: f'<code style="color:{color}">{escape(found[1])}</code>', text)
    return f'<span style="color:{color}">{text}</span>'


def colored(text):
    """Blue questions and red answers. Figures and code blocks keep their own colors."""
    lines, fenced = [], False
    for line in text.split("\n"):
        if line.startswith("```"):
            fenced = not fenced
        elif fenced or not line.strip() or line.startswith(("## ", "![", "| ---")):
            pass
        elif line.startswith("### "):
            line = "### " + painted(line[4:], QUESTION)
        elif line.startswith("|"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            line = "| " + " | ".join(painted(cell, ANSWER) if cell else "" for cell in cells) + " |"
        else:
            marker, body = re.match(r"(#### |- |\d+\. )?(.*)", line).groups()
            line = (marker or "") + painted(body, ANSWER)
        lines.append(line)
    return "\n".join(lines)


def exam_answers(markdown, code):
    cells = [
        markdown("""
        ## 8. Trả lời câu hỏi cuối kì

        ### Câu 39. Ứng dụng dự đoán đái tháo đường dùng dữ liệu nào? Đầu vào, biến mục tiêu, kiến trúc học sâu và đầu ra là gì?

        **Trả lời ngắn.** Ứng dụng dùng mạng nơ-ron nhiều lớp (MLP) để cho biết một người có nên đi xét nghiệm đái tháo đường không. Dữ liệu là 1.215.690 hồ sơ khảo sát BRFSS của Hoa Kỳ, trong đó 850.996 hồ sơ dùng để huấn luyện. Mô hình nhận 19 câu trả lời về sức khỏe và trả về một điểm từ 0 đến 1. Ứng dụng không chẩn đoán bệnh.

        | Nội dung | Chi tiết |
        | --- | --- |
        | **Dữ liệu** | BRFSS các năm 2021, 2023 và 2025. Chia thành 850.996 hồ sơ huấn luyện, 182.344 validation và 182.350 test. |
        | **Đầu vào** | 19 thông tin tự khai. 4 biến số: tuổi, BMI, số ngày tinh thần kém, số ngày uống rượu bia. 15 biến phân loại như giới tính, tăng huyết áp, cholesterol cao, bệnh thận, tập thể dục và hút thuốc. |
        | **Biến mục tiêu** | Người trả lời từng được thông báo mắc đái tháo đường hay chưa. |
        | **Kiến trúc** | 67 nút đầu vào → 128 → 64 → 1. Hàm kích hoạt ReLU, dropout 0,2, đầu ra sigmoid, tổng cộng 17.025 tham số. |
        | **Huấn luyện** | Binary cross-entropy có trọng số, AdamW, tốc độ học 0,001, batch 4.096. Dừng sớm ở epoch 37 và lấy bản tốt nhất ở epoch 27. |
        | **Đầu ra** | Điểm sàng lọc, điểm đã hiệu chỉnh và cờ. Điểm từ 0,4679 trở lên thì gắn cờ. |
        | **Kết quả test** | Recall 84,95%, precision 28,81%, AP 0,4377. |

        **Giải thích các thuật ngữ:**

        - **One-hot:** mỗi lựa chọn thành một cột, cột đúng ghi 1, các cột còn lại ghi 0. Vì vậy 19 câu trả lời thành 67 nút đầu vào. Biến số có thể thiếu còn có thêm một cột đánh dấu thiếu.
        - **Dropout 0,2:** khi huấn luyện, tắt ngẫu nhiên 20% số nút để mô hình không học vẹt.
        - **Sigmoid:** hàm đổi một số bất kỳ thành số từ 0 đến 1.
        - **Điểm hiệu chỉnh:** điểm được chỉnh cho gần với tỷ lệ có nhãn bệnh thực tế.
        - **Recall 84,95%:** trong 100 người có nhãn bệnh, mô hình gắn cờ khoảng 85 người.
        - **Precision 28,81%:** trong 100 người bị gắn cờ, khoảng 29 người có nhãn bệnh.
        - **AP:** một số tóm tắt precision và recall trên mọi ngưỡng, càng cao càng tốt.

        *Xem thêm: mục 3.2, 3.3, 3.7 và 3.8.*

        ### Câu 40. Ứng dụng được phát triển và triển khai thế nào? Giao diện, backend, mô hình và dịch vụ dự đoán tương tác với nhau ra sao?

        **Trả lời ngắn.** Người dùng điền biểu mẫu trên giao diện. Giao diện gửi 19 câu trả lời tới backend. Backend chuyển cho dịch vụ dự đoán, dịch vụ này đưa dữ liệu qua mô hình để lấy điểm rồi so với ngưỡng. Kết quả đi ngược lại về backend, được ghép thành báo cáo và hiện trên giao diện. Hệ thống hiện chạy trên máy cá nhân, chưa đưa lên máy chủ công khai.

        #### a) Bốn thành phần và vai trò

        | Thành phần | Là gì trong hệ thống | Làm gì | Không làm gì |
        | --- | --- | --- | --- |
        | **Giao diện** | Trang web Streamlit, cổng 8501 | Nhận câu trả lời và hiện kết quả | Không chứa mô hình, không tính điểm |
        | **Backend** | FastAPI, cổng 8000 | Nhận yêu cầu, kiểm tra dữ liệu, chạy các agent, ghép báo cáo | Không tự tính điểm |
        | **Dịch vụ dự đoán** | Lớp `ClinicalPredictor`, nằm trong backend | Nạp mô hình, gọi mô hình, so điểm với ngưỡng | Không nói chuyện trực tiếp với giao diện |
        | **Mô hình** | Tệp `bundle.joblib` đã huấn luyện | Đổi 19 câu trả lời thành một điểm từ 0 đến 1 | Không biết ngưỡng hay lời khuyên |

        **Mô hình khác dịch vụ dự đoán thế nào?** Mô hình là phần đã học từ dữ liệu, chỉ biết tính điểm. Dịch vụ dự đoán là đoạn mã bọc bên ngoài để các phần khác gọi được mô hình một cách an toàn. Dịch vụ này không phải một máy chủ riêng.

        #### b) Bốn thành phần tương tác thế nào?

        ![Sơ đồ dữ liệu đi từ giao diện qua backend, dịch vụ dự đoán đến mô hình rồi quay lại](attachment:prediction_flow.png)

        *Hình 5. Đường đi và đường về của một hồ sơ. Số thứ tự ứng với các bước trong bảng dưới.*

        | Bước | Từ → đến | Gửi gì |
        | --- | --- | --- |
        | 1 | Giao diện → backend | Gửi `POST /v1/assessments` kèm hồ sơ, ví dụ tuổi 52, BMI 29,4 |
        | 2 | Trong backend | Kiểm tra lại hồ sơ. Giá trị sai bị trả lỗi 422. Đủ thông tin thì `PredictionAgent` được chạy. |
        | 3 | Backend → dịch vụ dự đoán | `PredictionAgent` gọi hàm `predict(hồ sơ)` |
        | 4 | Dịch vụ dự đoán → mô hình | Đưa vào bảng 19 cột. Mô hình đổi thành 67 số rồi tính ra 0,7237. |
        | 5 | Dịch vụ dự đoán → backend | Trả về điểm 0,7237, ngưỡng 0,4679, có gắn cờ |
        | 6 | Backend → giao diện | Ghép điểm, lời khuyên và nguồn tài liệu thành báo cáo |

        Chỉ bước 1 và bước 6 đi qua HTTP. Các bước còn lại là lời gọi hàm bên trong backend.

        **Vì sao tách giao diện khỏi mô hình?** Có thể thay giao diện hoặc thay mô hình mà không phải viết lại phần kia. Mô hình được nạp một lần rồi dùng lại, không phải nạp lại cho từng người. Nếu mô hình không nạp được, backend vẫn chạy và báo cáo ghi là chưa có điểm.

        #### c) Quá trình phát triển

        1. Làm sạch dữ liệu và chia tập.
        2. Chọn 19 trên 47 thuộc tính.
        3. Huấn luyện và so sánh ba mô hình.
        4. Chọn ngưỡng trên validation, rồi chấm trên test.
        5. Đóng gói mô hình thành tệp kèm mã băm. Tệp bị thay đổi thì hệ thống không nạp.
        6. Viết backend và giao diện.

        #### d) Triển khai

        Mở hai cửa sổ PowerShell trong thư mục dự án. Cả hai chạy dòng đầu, sau đó cửa sổ thứ nhất chạy backend, cửa sổ thứ hai chạy giao diện:

        ```powershell
        $env:PYTHONPATH = ".app_deps;.ml_deps"; $env:PYTHONUTF8 = "1"
        python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
        python -m streamlit run app/ui.py
        ```

        Cách thứ hai là chạy bằng Docker, gồm ba dịch vụ: giao diện, backend và Neo4j. Đóng hai cửa sổ trên trước, vì Docker dùng cùng cổng 8000 và 8501:

        ```powershell
        docker compose up --build -d
        ```

        Gói Docker đã được dựng lại với mô hình 19 biến và chạy thử ngày 24/12/2026. Điểm của 12 trên 12 hồ sơ mẫu trùng với mô hình chạy trực tiếp trên máy. Mô hình tìm kiếm (2,2 GB) và kho tài liệu không nằm trong gói, mà được gắn từ thư mục dự án khi chạy.

        **Chưa làm.** Hệ thống mới chạy trên máy cá nhân, chưa đưa lên máy chủ.

        *Xem thêm: mục 2.3 và 3.7. Mã nguồn: `app/ui.py`, `app/api.py`, `src/agents/prediction_agent.py`, `src/prediction/registry.py`.*

        ### Câu 41. So với ứng dụng dự đoán giá cổ phiếu và giá nhà, ứng dụng này khác gì về dữ liệu, mục tiêu, đầu ra và cách đánh giá?

        **Trả lời ngắn.** Ứng dụng này trả lời câu hỏi “có thuộc nhóm nguy cơ hay không”, nên là bài toán **phân loại**. Dự đoán giá nhà và giá cổ phiếu trả lời câu hỏi “giá bao nhiêu”, nên là bài toán **hồi quy**. Từ khác biệt này, đầu ra và cách đánh giá cũng khác theo.

        #### a) Dữ liệu

        | | Đái tháo đường | Giá nhà | Giá cổ phiếu |
        | --- | --- | --- | --- |
        | **Nguồn** | Khảo sát sức khỏe BRFSS | Tin đăng bán nhà, bộ Vietnam Housing Dataset 2024 | Lịch sử giao dịch cổ phiếu Amazon, 1997 đến 2024 |
        | **Mỗi dòng là** | Một người trả lời khảo sát | Một tin đăng | Một phiên giao dịch |
        | **Số lượng** | 1.215.690 hồ sơ | 30.229 tin | 6.889 phiên |
        | **Đầu vào** | 19 câu trả lời về sức khỏe và lối sống | 12 thông tin như diện tích, số tầng, pháp lý, quận | 30 phiên gần nhất, mỗi phiên 8 chỉ số |
        | **Dạng dữ liệu** | Bảng, các dòng không có thứ tự | Bảng, các dòng không có thứ tự | Chuỗi thời gian, thứ tự các phiên rất quan trọng |

        Ứng dụng này còn dùng thêm **dữ liệu văn bản**: 100 tài liệu y khoa để trả lời câu hỏi kèm nguồn. Hai ứng dụng dự đoán giá chỉ dùng dữ liệu số và dữ liệu phân loại.

        #### b) Mục tiêu

        - **Đái tháo đường:** tìm người nên đi xét nghiệm sớm. Biến mục tiêu là câu trả lời đã từng được thông báo mắc bệnh hay chưa, chỉ có hai giá trị.
        - **Giá nhà:** ước tính giá của một căn nhà ở hiện tại. Biến mục tiêu là giá đăng bán, tính bằng tỷ đồng.
        - **Giá cổ phiếu:** dự báo tương lai. Biến mục tiêu là giá đóng cửa của phiên kế tiếp, tính bằng USD.

        #### c) Đầu ra

        | | Đái tháo đường | Giá nhà | Giá cổ phiếu |
        | --- | --- | --- | --- |
        | **Mô hình trả về** | Điểm từ 0 đến 1 | Một mức giá | Một mức giá |
        | **Bước sau đó** | So với ngưỡng 0,4679 để quyết định có gắn cờ hay không | Dùng luôn mức giá | Dùng luôn mức giá |
        | **Người dùng nhận được** | Lời khuyên có nên đi xét nghiệm, yếu tố cần lưu ý và nguồn tài liệu | Giá ước tính | Giá dự báo |

        Kết quả của ứng dụng này liên quan tới sức khỏe, nên phải kèm giải thích, nguồn và lời nhắc rằng đây không phải chẩn đoán.

        #### d) Cách đánh giá

        | | Đái tháo đường | Giá nhà | Giá cổ phiếu |
        | --- | --- | --- | --- |
        | **Câu hỏi khi đánh giá** | Tìm được bao nhiêu người có nhãn bệnh, báo nhầm bao nhiêu? | Giá dự đoán lệch bao nhiêu tiền? | Giá dự báo lệch bao nhiêu, có hơn cách đoán đơn giản không? |
        | **Thước đo** | Recall, precision, AP | MAE, RMSE, R² | MAE, RMSE, so với cách đoán “ngày mai bằng hôm nay” |
        | **Cách chia tập** | Ngẫu nhiên, giữ đều tỷ lệ theo năm, bang và nhãn | Theo địa chỉ, để một địa chỉ không nằm ở hai tập | Theo thời gian: học từ quá khứ, kiểm tra trên giai đoạn sau |
        | **Lỗi đáng ngại nhất** | Bỏ sót người có bệnh | Lệch giá quá nhiều | Lệch giá quá nhiều |

        - **Vì sao không dùng độ chính xác chung (accuracy) cho đái tháo đường?** Chỉ 13,9% hồ sơ có nhãn bệnh. Mô hình luôn đoán “không bệnh” vẫn đúng khoảng 86%, nhưng không tìm ra ai.
        - **Vì sao cổ phiếu phải chia theo thời gian?** Nếu trộn ngẫu nhiên, mô hình được học cả những phiên xảy ra sau phiên cần dự báo.
        - **Vì sao không so điểm của ba ứng dụng với nhau?** Recall tính bằng %, còn MAE và RMSE tính bằng tiền. Mỗi thước đo trả lời một câu hỏi khác.

        *MAE là mức lệch trung bình. RMSE cũng đo mức lệch nhưng phạt nặng các lần lệch lớn. R² cho biết mô hình giải thích được bao nhiêu phần chênh lệch giá. Thông tin về hai ứng dụng dự đoán giá lấy từ tiểu luận môn học.*

        ### Câu 42. Một mẫu mới được xử lý thế nào, từ lúc người dùng nhập đến khi có kết quả dự đoán?

        **Trả lời ngắn.** Mẫu đi qua sáu bước: nhập biểu mẫu, kiểm tra, biến thành 67 con số, đi qua mạng nơ-ron, so với ngưỡng, rồi hiện kết quả. Ví dụ, hồ sơ mô phỏng 52 tuổi, BMI 29,4 và tăng huyết áp nhận điểm 0,7237 nên bị gắn cờ.

        | Bước | Việc làm | Với hồ sơ ví dụ |
        | --- | --- | --- |
        | 1. Nhập | Người dùng trả lời biểu mẫu. | Đủ 19/19 câu |
        | 2. Kiểm tra | Cần có tuổi, BMI và ít nhất 16 câu trả lời. | Đủ điều kiện |
        | 3. Tiền xử lý | Chuẩn hóa biến số, mã hóa one-hot biến phân loại. | Tuổi 52 thành −0,185. Tổng cộng 67 số. |
        | 4. Tính điểm | Đưa qua mạng nơ-ron được một số gọi là logit, rồi qua hàm sigmoid. | 0,9629 → **0,7237** |
        | 5. So ngưỡng | Điểm từ 0,4679 trở lên thì gắn cờ. | Gắn cờ |
        | 6. Kết luận | Kết hợp cờ với tiêu chí của Bộ Y tế. | “Bạn nên đi xét nghiệm sớm” |

        Điểm 0,7237 **không có nghĩa là 72% khả năng mắc bệnh**, vì lúc huấn luyện nhãn bệnh được tăng trọng số. Điểm đã hiệu chỉnh là 0,2992, gần với tỷ lệ có nhãn bệnh ở những người có điểm tương tự.

        Ô dưới chạy lại bước 1 đến 5 bằng đúng mô hình của ứng dụng.
        """),
        code("""
        checked_profile = validate_profile(example)
        network = predictor.model
        table_row = pd.DataFrame([checked_profile.values], columns=predictor.features, dtype=float)
        encoded = network.preprocessor.transform(table_row[network.columns]).astype('float32')
        import torch
        with torch.inference_mode():
            logit = network.model(torch.from_numpy(encoded)).item()
        traced = predictor.predict(example)
        print('1. Đầu vào:', checked_profile.values)
        print('2. Đủ điều kiện:', checked_profile.ready, '· số câu đã trả lời:', checked_profile.known_count)
        print('3. Sau tiền xử lý:', encoded.shape, '· bốn giá trị đầu:', encoded[0][:4].round(4))
        print('4. Logit:', round(logit, 4), '· sigmoid:', round(float(torch.sigmoid(torch.tensor(logit))), 4))
        print('5. Điểm:', round(traced.model_score, 4), '· ngưỡng:', round(traced.threshold, 4), '· gắn cờ:', traced.flagged,
              '· điểm hiệu chỉnh:', round(traced.calibrated_score, 4))
        assert sum(p.numel() for p in network.model.parameters()) == 17025
        assert encoded.shape == (1, 67) and round(logit, 4) == 0.9629 and round(traced.model_score, 4) == 0.7237
        assert traced.flagged and round(traced.calibrated_score, 4) == 0.2992
        """),
        markdown("""
        ### Câu 43. Kiến trúc tổng thể của hệ thống gồm những thành phần nào? Vì sao dùng nhiều agent thay vì một agent?

        **Trả lời ngắn.** Hệ thống gồm giao diện, backend, năm agent do LangGraph điều phối, và ba nguồn lực mà các agent dùng: mô hình dự đoán, kho tri thức và mô hình ngôn ngữ. Đề tài dùng nhiều agent vì các việc này rất khác nhau. Quan trọng nhất là **agent viết câu trả lời không tự kiểm tra bài của mình**.

        #### a) Các thành phần và quan hệ

        ![Sơ đồ tổng thể: giao diện, backend, năm agent do LangGraph điều phối, mô hình MLP, kho tri thức và mô hình ngôn ngữ](attachment:system_overview.png)

        *Hình 6. Kiến trúc tổng thể. Màu xanh lá là các nguồn lực mà agent dùng. Màu cam là vòng sửa.*

        | Thành phần | Làm gì |
        | --- | --- |
        | **Giao diện** | Nhận hồ sơ hoặc câu hỏi, hiện kết quả. |
        | **Backend** | Kiểm tra yêu cầu, chuyển vào luồng agent, trả kết quả về giao diện. |
        | **LangGraph** | Quyết định agent nào chạy tiếp và giữ **trạng thái chung**, tức là bản ghi mà mọi agent cùng đọc và ghi. |
        | **Năm agent** | Mỗi agent làm một việc. Chi tiết ở câu 44. |
        | **Mô hình MLP** | Chỉ `PredictionAgent` dùng, để tính điểm. |
        | **Kho tri thức** | `KnowledgeAgent` tìm bằng chứng trong tài liệu và đồ thị. |
        | **Mô hình ngôn ngữ** | `KnowledgeAgent` dùng để viết lại câu hỏi, `ReportAgent` để viết, `VerificationAgent` để kiểm chứng. |

        #### b) Vì sao dùng nhiều agent?

        | Lý do | Nếu một agent làm hết | Cách hệ thống đang làm |
        | --- | --- | --- |
        | **1. Có người kiểm tra lại** | Agent dễ tin vào điều chính nó vừa viết. | `VerificationAgent` đọc lại nguồn và xét từng ý. Trong lần đo 100 câu, có 4 câu bị bỏ bớt ý vì nguồn không ủng hộ. |
        | **2. Điểm không bị mô hình ngôn ngữ sửa** | Mô hình ngôn ngữ có thể đọc sai hoặc tự nghĩ ra con số. | Chỉ `PredictionAgent` tính điểm. Mô hình ngôn ngữ không nhận được điểm. |
        | **3. Hỏng một phần, phần khác vẫn chạy** | Agent dừng thì có thể mất cả kết quả. | Khi mô hình ngôn ngữ ngừng hoạt động, người dùng vẫn có điểm, lời khuyên và các yếu tố nguy cơ. |
        | **4. Dễ tìm lỗi** | Khó biết lỗi do tìm sai hay viết sai. | Mỗi lần chạy đều ghi lại trạng thái và thời gian của từng agent, nên biết lỗi nằm ở bước nào. |

        Cột “Nếu một agent làm hết” là lập luận khi thiết kế, không phải kết quả đo.

        #### c) Giới hạn của lựa chọn này

        - **Chưa đo so sánh.** Đề tài chưa chạy bản một agent trên cùng bộ câu hỏi, nên không khẳng định năm agent chính xác hơn hay nhanh hơn.
        - **Tốn hơn.** Mỗi câu hỏi thường cần 3 lần gọi mô hình ngôn ngữ.
        - **Mức tự chủ có giới hạn.** Thứ tự các agent được định sẵn. Agent chỉ tự quyết vài việc, như tìm câu gì, có cần tìm thêm không và ý nào phải viết lại. `ProfileAgent` và `PredictionAgent` là mã thường, không dùng mô hình ngôn ngữ.

        *Xem thêm: mục 5.1. Mã nguồn: `src/agents/workflow.py`.*

        ### Câu 44. Hệ thống có những agent nào? Nhiệm vụ, đầu vào, đầu ra và cách tương tác của từng agent là gì?

        **Trả lời ngắn.** Có năm agent: kiểm tra hồ sơ, dự đoán, tìm tri thức, viết báo cáo và kiểm chứng. Các agent không gọi thẳng nhau. Agent trước ghi kết quả vào trạng thái chung, agent sau đọc kết quả đó để làm tiếp. LangGraph quyết định agent nào chạy tiếp.

        #### a) Nhiệm vụ, đầu vào và đầu ra

        | Agent | Nhiệm vụ | Đầu vào | Đầu ra |
        | --- | --- | --- | --- |
        | **`ProfileAgent`** | Kiểm tra hồ sơ và tìm yếu tố nguy cơ | Biểu mẫu | Hồ sơ hợp lệ, danh sách yếu tố |
        | **`PredictionAgent`** | Tính điểm bằng MLP | Hồ sơ hợp lệ, danh sách yếu tố | Điểm, ngưỡng, cờ, yếu tố nào làm điểm tăng |
        | **`KnowledgeAgent`** | Tìm bằng chứng | Danh sách yếu tố hoặc câu hỏi | Đoạn tài liệu và nguồn |
        | **`ReportAgent`** | Viết từng ý có dẫn nguồn | Đoạn tài liệu, yếu tố nào làm điểm tăng | Các ý đã viết |
        | **`VerificationAgent`** | Đối chiếu từng ý với nguồn | Các ý đã viết, đoạn tài liệu | Ý đạt, ý chưa đạt kèm lý do |

        #### b) Các agent tương tác thế nào?

        ![Sơ đồ năm agent: chữ trên mũi tên là dữ liệu được chuyển, mọi dữ liệu đều đi qua trạng thái chung](attachment:agent_interaction.png)

        *Hình 7. Dữ liệu chuyển giữa các agent. Chữ xanh trên mũi tên là thứ agent sau nhận được. Màu cam là trường hợp dừng sớm hoặc phải sửa.*

        Trạng thái chung giống một tập hồ sơ được chuyền tay: ai đến lượt thì đọc phần mình cần, làm việc, rồi ghi thêm kết quả vào. Có bốn kiểu tương tác:

        - **Rẽ nhánh:** `ProfileAgent` báo hồ sơ thiếu thông tin thì LangGraph dừng, không gọi agent nào nữa.
        - **Song song:** `PredictionAgent` và `KnowledgeAgent` không cần kết quả của nhau nên chạy cùng lúc. `ReportAgent` chờ cả hai xong.
        - **Nối tiếp:** `ReportAgent` viết xong thì `VerificationAgent` mới kiểm tra.
        - **Trả lại để sửa:** `VerificationAgent` ghi ý chưa đạt kèm lý do, LangGraph gọi lại `ReportAgent`. Ý đã đạt được giữ nguyên. Chỉ sửa một lần, ý vẫn chưa đạt thì bị bỏ.

        #### c) Ví dụ: hồ sơ 52 tuổi

        | Lượt | Agent | Đọc từ trạng thái chung | Ghi vào trạng thái chung | LangGraph làm gì tiếp |
        | --- | --- | --- | --- | --- |
        | 1 | `ProfileAgent` | Biểu mẫu | Hồ sơ hợp lệ, năm yếu tố | Hồ sơ đủ, gọi hai agent cùng lúc |
        | 2 | `PredictionAgent` | Hồ sơ hợp lệ, năm yếu tố | Điểm 0,7237, cả năm yếu tố đều làm điểm tăng | Chờ `KnowledgeAgent` |
        | 2 | `KnowledgeAgent` | Năm yếu tố | Tám đoạn tài liệu | Đủ cả hai, gọi `ReportAgent` |
        | 3 | `ReportAgent` | Năm yếu tố, tám đoạn tài liệu, yếu tố làm điểm tăng | Năm ý giải thích kèm nguồn | Gọi `VerificationAgent` |
        | 4 | `VerificationAgent` | Năm ý, tám đoạn tài liệu | Cả năm ý đều khớp nguồn | Kết thúc |

        Ví dụ này không gọi mô hình ngôn ngữ, vì các ý giải thích đã được soạn sẵn. Khi người dùng đặt câu hỏi, ba agent tìm, viết và kiểm chứng mới dùng mô hình ngôn ngữ, và việc trả lại để sửa có thể xảy ra (câu 48). `ProfileAgent` và `PredictionAgent` không bao giờ dùng mô hình ngôn ngữ.

        *Xem thêm: mục 5.1 có hình luồng vẽ từ chính mã nguồn. Mã nguồn: `src/agents/`.*

        ### Câu 45. Mô hình học sâu được tích hợp vào hệ đa agent thế nào? Agent nào gọi mô hình và kết quả được chuyển cho agent khác ra sao?

        **Trả lời ngắn.** `PredictionAgent` là agent duy nhất gọi mô hình. Agent này ghi kết quả vào trạng thái chung. `ReportAgent` đọc phần giải thích theo từng yếu tố, còn điểm được đưa thẳng vào báo cáo. **Mô hình ngôn ngữ không nhận và không sửa được điểm.**

        1. `ProfileAgent` ghi hồ sơ hợp lệ vào trạng thái chung.
        2. `PredictionAgent` gọi MLP và ghi hai mục: `prediction` (điểm, ngưỡng, cờ) và `model_explanation` (điểm thay đổi thế nào khi không có từng yếu tố).
        3. LangGraph chờ cả `PredictionAgent` và `KnowledgeAgent` xong mới chạy `ReportAgent`.
        4. `ReportAgent` đọc `model_explanation` để ghi yếu tố nào làm điểm tăng.
        5. Luật cố định trong mã nguồn ghép cờ với tiêu chí của Bộ Y tế để đưa ra câu kết luận.

        Nếu mô hình lỗi, báo cáo không có điểm nhưng vẫn có các yếu tố và nguồn.

        *Xem thêm: mục 5.1 và 6.4. Mã nguồn: `src/agents/prediction_agent.py`, `src/agents/workflow.py`.*

        ### Câu 46. Đồ thị tri thức và Neo4j được dùng thế nào? Có những thực thể, quan hệ nào và một truy vấn Cypher ví dụ là gì?

        **Trả lời ngắn.** Đồ thị có 261 khái niệm và 667 quan hệ, mỗi quan hệ kèm câu trích và nguồn. Ứng dụng hiện đọc đồ thị từ tệp `graph.json` vào bộ nhớ. **Neo4j là bản sao tùy chọn**, dùng để đối chiếu đường đi. Neo4j đã chạy thật với phiên bản đồ thị trước (53 khái niệm, 62 quan hệ). Đồ thị hiện tại chưa được nạp và chạy thử trong Neo4j.

        | Loại khái niệm | Số lượng | Loại quan hệ | Số lượng |
        | --- | ---: | --- | ---: |
        | Biến chứng | 60 | Có thể gây biến chứng (`CAN_COMPLICATE`) | 130 |
        | Triệu chứng | 38 | Có yếu tố nguy cơ (`HAS_RISK_FACTOR`) | 113 |
        | Xét nghiệm | 25 | Được kiểm soát bằng (`MANAGED_BY`) | 88 |
        | Thuốc | 24 | Có triệu chứng (`HAS_SYMPTOM`) | 86 |
        | Yếu tố nguy cơ | 21 | Giảm nguy cơ nhờ (`RISK_REDUCED_BY`) | 55 |
        | Các loại khác | 93 | Các loại khác | 195 |

        **Mô hình trong Neo4j.** Mỗi khái niệm là một nút `RagV2Concept`. Mỗi quan hệ là một cạnh `RAG_V2_RELATION`, còn loại quan hệ y khoa nằm trong thuộc tính `predicate`.

        **Truy vấn Cypher có trong mã nguồn** (`src/retrieval/neo4j_v2.py`):

        ```cypher
        MATCH (build:RagV2Build {id: $build_id, hash: $hash})
        MATCH (root:RagV2Concept {build_id: build.id})
        WHERE root.concept_id IN $roots
        MATCH path = (root)-[:RAG_V2_RELATION*1..2]-(target:RagV2Concept)
        WHERE all(edge IN relationships(path) WHERE edge.build_id = build.id
                  AND coalesce(edge.polarity, 'affirmed') = 'affirmed')
          AND (length(path) = 1 OR target.concept_id IN $roots OR $open_bridge)
        RETURN [edge IN relationships(path) | edge.relation_id] AS ids
        ```

        Đọc từ trên xuống: chọn đúng phiên bản đồ thị, bắt đầu từ các khái niệm có trong câu hỏi (`$roots`), đi theo một hoặc hai quan hệ, bỏ các quan hệ phủ định, rồi trả về mã của các quan hệ trên đường đi. Ứng dụng so các mã này với đường đi tìm được trong bộ nhớ.

        **Đồ thị giúp được gì?** Người dùng xem và tra lại được căn cứ của câu trả lời. Khi tắt thử từng thành phần, đồ thị gần như không giúp tìm thêm bằng chứng: 59/75 câu khi có đồ thị, 58/75 câu khi không có (mục 4.6). Phép thử này dùng câu tìm kiếm đã lưu sẵn, nên khác con số 62/75 của lần chạy thật ở câu 50. Các quan hệ chưa được bác sĩ duyệt.

        Ô dưới in một đường đi hai bước từ đồ thị đang dùng.
        """),
        code("""
        graph_data = json.loads((ROOT / 'knowledge/rag_v2/releases/v2-bge-m3/graph.json').read_text(encoding='utf-8'))
        concept_names = {concept['id']: concept['name_vi'] for concept in graph_data['concepts']}
        kinds_count = pd.Series([concept['kind'] for concept in graph_data['concepts']]).value_counts()
        predicate_count = pd.Series([edge['predicate'] for edge in graph_data['relations']]).value_counts()
        assert len(graph_data['concepts']) == 261 and len(graph_data['relations']) == 667
        assert list(kinds_count.head(5)) == [60, 38, 25, 24, 22] and kinds_count['RiskFactor'] == 21
        assert list(predicate_count.head(5)) == [130, 113, 88, 86, 55]
        for hop in [('diabetes', 'CAN_COMPLICATE', 'kidney_disease'),
                    ('kidney_disease', 'SUPPORTS_DIAGNOSTIC_ASSESSMENT', 'uacr')]:
            edge = next(item for item in graph_data['relations'] if (item['head'], item['predicate'], item['tail']) == hop)
            print(concept_names[edge['head']], '→', edge['predicate'], '→', concept_names[edge['tail']])
            print('   Câu trích:', edge['evidence'][0]['quote'], '·', edge['evidence'][0]['source_id'])
        """),
        markdown("""
        ### Câu 47. RAG được tích hợp thế nào? Hệ thống tìm thông tin, viết câu trả lời và giảm nội dung không có căn cứ ra sao?

        **Trả lời ngắn.** RAG nằm trong ba agent của hệ thống: `KnowledgeAgent` tìm tài liệu, `ReportAgent` viết dựa trên tài liệu tìm được, `VerificationAgent` kiểm tra lại. Mô hình ngôn ngữ không được trả lời theo trí nhớ. Mỗi ý phải chỉ ra câu nào trong tài liệu làm căn cứ, ý không có căn cứ thì bị viết lại hoặc bỏ.

        #### a) RAG được tích hợp vào hệ thống thế nào?

        ![Sơ đồ RAG: chuẩn bị kho tri thức một lần, sau đó mỗi câu hỏi đi qua ba agent tìm, viết và kiểm chứng](attachment:rag_flow.png)

        *Hình 8. Hai giai đoạn của RAG và vị trí của ba agent.*

        | Phần của RAG | Nằm ở đâu | Chạy khi nào |
        | --- | --- | --- |
        | **Kho tri thức** | Các tệp trong `knowledge/rag_v2`: 883 đoạn, dãy số của từng đoạn và đồ thị | Tạo sẵn một lần. Backend nạp vào bộ nhớ và dùng chung cho mọi câu hỏi. |
        | **Tìm** (Retrieval) | `KnowledgeAgent` | Khi người dùng đặt câu hỏi |
        | **Viết** (Generation) | `ReportAgent`, gọi mô hình ngôn ngữ | Sau khi có tài liệu |
        | **Kiểm chứng** | `VerificationAgent` | Trước khi hiện câu trả lời |

        Ba agent chuyển kết quả cho nhau qua trạng thái chung: `KnowledgeAgent` ghi các đoạn tìm được vào mục `evidence`, hai agent sau đọc từ đó. Việc tìm chạy ngay trên máy. Chỉ câu hỏi, tối đa hai lượt hỏi trước và các đoạn tìm được mới gửi tới mô hình ngôn ngữ.

        Khi người dùng điền biểu mẫu, hệ thống **không chạy RAG đầy đủ**. Mỗi yếu tố nguy cơ đã gắn sẵn câu trích, nên chỉ cần lấy ra.

        #### b) Hệ thống tìm thông tin thế nào?

        | Bước | Làm gì | Vì sao cần |
        | --- | --- | --- |
        | **1. Viết lại câu hỏi** | Mô hình ngôn ngữ đổi câu hỏi thành tối đa ba ý cần tìm, mỗi ý có bản tiếng Việt và tiếng Anh. | Người dùng nói lời thường ngày, tài liệu dùng thuật ngữ và phần lớn bằng tiếng Anh. |
        | **2. Tìm theo hai cách** | **Theo nghĩa:** so dãy số của câu hỏi với từng đoạn, lấy tối đa 80 đoạn. **Theo từ khóa:** lấy tối đa 40 đoạn. Tìm riêng trong tài liệu Việt và Anh. | Theo nghĩa bắt được “tiểu đường” và “đái tháo đường”. Theo từ khóa bắt đúng “HbA1c” hay tên thuốc. |
        | **3. Gộp thứ hạng** | Đoạn đứng cao ở cả hai cách được đưa lên đầu. Thứ hạng theo nghĩa được tính nặng gấp ba. | Hai cách bù cho nhau. |
        | **4. Chọn đoạn** | Lấy luân phiên đoạn tiếng Việt và tiếng Anh, ưu tiên tối đa ba đoạn mỗi tài liệu. | Không để một ngôn ngữ hay một bài dài chiếm hết chỗ. |
        | **5. Bổ sung từ đồ thị** | Thêm tối đa hai đoạn có quan hệ khớp với câu hỏi. | Lấy lại đoạn liên quan nhưng xếp hạng thấp. |

        **Kết quả là tối đa 20 đoạn**, tổng cộng không quá 8.000 token.

        Ví dụ thật của bước 1: câu “Đang run tay vã mồ hôi, đo đường huyết được 62 thì nên làm gì ngay?” được viết lại thành “cách xử trí hạ đường huyết cấp tính khi đo được 62 mg/dl”.

        #### c) Hệ thống viết câu trả lời thế nào?

        **1. Chuẩn bị đầu vào.** Mỗi đoạn được tách thành các câu có đánh số. Mô hình ngôn ngữ nhận câu hỏi, các đoạn này và quy tắc viết.

        **2. Mô hình ngôn ngữ viết theo mẫu cố định.** Mẫu gồm:

        | Mục | Nội dung |
        | --- | --- |
        | **Các ý trả lời** | Tối đa sáu ý, mỗi ý một hoặc hai câu ngắn. Ý đầu tiên trả lời thẳng câu hỏi. |
        | **Căn cứ của từng ý** | Mã đoạn và số thứ tự của câu trong đoạn |
        | **Phần còn thiếu** | Những gì tài liệu chưa trả lời được, kèm một câu để tìm thêm |
        | **Từ chối** | Dùng khi tài liệu không có thông tin |

        **3. Chương trình lấy câu trích.** Mô hình thường chỉ chọn số thứ tự, còn chương trình lấy nguyên văn câu đó từ tài liệu. Nhờ vậy câu trích khó bị chép sai hoặc bịa.

        **4. Tìm thêm nếu thiếu.** Nếu mô hình báo còn thiếu, hệ thống tìm thêm một lần, đưa vào tối đa bốn đoạn mới rồi viết lại. Bản mới chỉ được dùng khi không kém bản cũ.

        **Ví dụ: “Xét nghiệm A1C có cần nhịn đói không?”**

        | Bước | Kết quả |
        | --- | --- |
        | **Tìm** | 20 đoạn. Đoạn của NIDDK về xét nghiệm A1C đứng thứ 6. |
        | **Căn cứ** | Câu số 3 của đoạn đó: “You can eat and drink before this test.” |
        | **Ý trả lời** | “Xét nghiệm HbA1c không cần nhịn đói; theo tài liệu NIDDK, bạn có thể ăn và uống trước khi làm xét nghiệm A1C.” |
        | **Kiểm chứng** | Đạt, vì câu trích nói đúng điều này. |

        *Câu trả lời lấy từ lần đo đã lưu. Bước tìm được chạy lại bằng câu hỏi gốc, vì lần đo không lưu câu viết lại. Lần đo cũng chỉ lưu mã tài liệu, nên câu số 3 là câu tìm được khi đối chiếu lại với nguồn.*

        #### d) Giảm nội dung không có căn cứ thế nào?

        | Lớp kiểm tra | Ai làm | Bắt được lỗi gì |
        | --- | --- | --- |
        | **1. Chỉ dùng tài liệu được đưa** | Quy tắc cho mô hình ngôn ngữ | Trả lời theo trí nhớ |
        | **2. Câu trích phải có thật** | Chương trình | Nguồn bịa, trích sai |
        | **3. Con số phải có trong đoạn được dẫn** | Chương trình | Bịa hoặc nhầm số |
        | **4. Không được kết luận người dùng mắc bệnh** | Chương trình, theo mẫu câu | Tự chẩn đoán |
        | **5. Nguồn có thật sự nói điều đó không** | Mô hình ngôn ngữ, trong một lượt gọi riêng | Trích đúng nhưng hiểu sai |

        Ý không đạt được viết lại một lần kèm lý do. Vẫn không đạt thì bị bỏ. Không còn ý nào có căn cứ thì hệ thống báo chưa đủ bằng chứng.

        **Kết quả đo.** Hệ thống trả lời đúng 87/100 câu, và báo đúng cả 15/15 câu mà kho không có thông tin.

        **Giới hạn.** Cách này **giảm chứ không loại bỏ** được câu trả lời sai. Lớp 5 vẫn dựa vào mô hình ngôn ngữ nên có thể nhầm. Ở nhóm câu gài bẫy, hệ thống mới xử lý đúng 10/15 câu.

        *Xem thêm: mục 4.3, 4.5, 5.1 và 6.2. Mã nguồn: `src/retrieval/retrieval_v2.py`, `src/agents/knowledge_agent.py`, `src/agents/report_agent.py`, `src/agents/verification_agent.py`.*

        ### Câu 48. Khi người dùng đặt câu hỏi, luồng xử lý đầy đủ diễn ra thế nào? Các agent điều phối, dự đoán, tìm tri thức và trả lời có vai trò gì?

        **Trả lời ngắn.** Câu hỏi đi từ giao diện tới backend, rồi qua các agent theo thứ tự: tìm tài liệu, viết câu trả lời, kiểm chứng. Ý nào chưa đạt thì được viết lại một lần. Cuối cùng backend ghép câu trả lời với nguồn và gửi về giao diện. Hệ thống **không có agent điều phối riêng**, việc này do LangGraph làm. `PredictionAgent` không tính điểm khi người dùng chỉ đặt câu hỏi.

        #### a) Luồng xử lý từ đầu đến cuối

        ![Luồng xử lý câu hỏi: giao diện, backend, năm agent do LangGraph điều phối, rồi trả câu trả lời về giao diện](attachment:question_flow.png)

        *Hình 9. Luồng xử lý một câu hỏi. Số thứ tự ứng với các bước trong bảng dưới.*

        | Bước | Nơi xử lý | Việc diễn ra | Kết quả chuyển đi |
        | --- | --- | --- | --- |
        | **1. Gửi câu hỏi** | Giao diện | Gọi `POST /v1/questions`, kèm mã cuộc trò chuyện. | Câu hỏi |
        | **2. Phân loại** | Backend | Lấy lại tối đa hai lượt hỏi trước. Câu hỏi về điểm được trả lời ngay. Câu chưa rõ thì hỏi lại. Còn lại đi tiếp vào LangGraph. | Câu hỏi và lịch sử |
        | **3. Kiểm tra đầu vào** | `ProfileAgent` | Không có hồ sơ cần kiểm tra nên cho đi tiếp. LangGraph mở hai nhánh cùng lúc: dự đoán và tìm tri thức. | Trạng thái “sẵn sàng” |
        | **4. Tìm tài liệu** | `KnowledgeAgent` | Viết lại câu hỏi, tìm trong tài liệu và đồ thị. Cùng lúc, `PredictionAgent` báo “không yêu cầu” rồi kết thúc. | Tối đa 20 đoạn |
        | **5. Viết** | `ReportAgent` | Chờ cả hai nhánh xong, rồi viết từng ý và chọn câu làm căn cứ. Thiếu tài liệu thì tự tìm thêm một lần. | Bản nháp |
        | **6. Kiểm chứng** | `VerificationAgent` | Chương trình kiểm tra câu trích và con số. Sau đó mô hình ngôn ngữ xét nguồn có nói đúng ý đó không. Ý chưa đạt quay lại bước 5 một lần, vẫn không đạt thì bị bỏ. | Các ý đạt |
        | **7. Ghép kết quả** | Backend | Gắn nguồn cho từng ý, đặt trạng thái đầy đủ hoặc một phần, lưu lượt hỏi để hỏi tiếp. | Câu trả lời hoàn chỉnh |
        | **8. Hiển thị** | Giao diện | Hiện câu trả lời, số nguồn và liên kết để mở tài liệu gốc. | |

        #### b) Vai trò của từng agent

        | Vai trò trong đề | Trong hệ thống | Nhận gì | Làm gì khi có câu hỏi |
        | --- | --- | --- | --- |
        | **Điều phối** | LangGraph, không phải agent | Trạng thái chung | Quyết định bước chạy tiếp, chờ hai nhánh cùng xong, cho viết lại tối đa một lần. |
        | **Dự đoán** | `PredictionAgent` | Hồ sơ sức khỏe | Không làm gì, vì câu hỏi không kèm hồ sơ. Agent này chỉ tính điểm khi người dùng điền biểu mẫu. |
        | **Tìm tri thức** | `KnowledgeAgent` | Câu hỏi, hai lượt trước | Viết lại câu hỏi cho rõ nghĩa và tìm bằng chứng. Không trả lời. |
        | **Trả lời** | `ReportAgent` | Câu hỏi, các đoạn tìm được | Viết câu trả lời, mỗi ý kèm căn cứ. |
        | **Kiểm chứng** | `VerificationAgent` | Bản nháp, các đoạn gốc | Giữ ý đạt, trả lại ý chưa đạt kèm lý do. |

        Các agent không nói chuyện trực tiếp với nhau. Mỗi agent ghi kết quả vào trạng thái chung, agent sau đọc từ đó.

        #### c) Ví dụ thật: hỏi nối tiếp

        Người dùng hỏi “Tiểu đường thai kỳ là gì?”, nhận câu trả lời, rồi hỏi tiếp **“Thế em bé có bị ảnh hưởng gì không?”**. Bảng dưới là những gì xảy ra với câu thứ hai.

        | Bước | Việc xảy ra | Thời gian |
        | --- | --- | --- |
        | **Backend** | Nhận ra đây là câu hỏi nối tiếp và lấy lại lượt trước. | |
        | **`KnowledgeAgent`** | Hiểu câu hỏi thành “Tiểu đường thai kỳ có ảnh hưởng gì đến em bé không?”. Tìm được 20 đoạn, đoạn của NIDDK về ảnh hưởng tới em bé đứng thứ 2. | 3,2 giây |
        | **`PredictionAgent`** | Báo “không yêu cầu”. | Gần 0 giây |
        | **`ReportAgent`, lần 1** | Viết hai ý. | 2,6 giây |
        | **`VerificationAgent`, lần 1** | Trả lại ý thứ nhất, vì câu trích ghép hai dòng nên không khớp nguyên văn tài liệu. Ý thứ hai được giữ. | Gần 0 giây |
        | **`ReportAgent`, lần 2** | Viết lại ý thứ nhất, lần này chọn đúng năm câu trong tài liệu theo số thứ tự. | 4,9 giây |
        | **`VerificationAgent`, lần 2** | Cả hai ý đều đạt. | 1,8 giây |
        | **Giao diện** | Hiện hai ý kèm liên kết NIDDK: em bé có thể sinh non, quá cân, hạ đường huyết sau sinh, và dễ mắc đái tháo đường típ 2 khi lớn lên. | **Tổng 12,7 giây** |

        Ví dụ cho thấy vì sao cần tách người viết và người kiểm tra: lỗi trích dẫn bị bắt và sửa trước khi người dùng nhìn thấy.

        *Ghi lại từ một lần chạy thật của backend, lưu ở `reports/demo/question_trace.json`. Chạy lại có thể cho câu chữ và thời gian khác. Giao diện của tình huống tương tự ở Hình 3, mục 5.2.*

        #### d) Khi luồng không đi thẳng

        | Tình huống | Hệ thống làm gì |
        | --- | --- |
        | **Hỏi về điểm vừa nhận**, có cụm “điểm mô hình”, “điểm hiệu chỉnh”, “điểm thô” hoặc “ngưỡng gắn cờ” | Dùng lại kết quả đã lưu và trả lời bằng câu soạn sẵn. Không chạy agent. Cách hỏi khác vẫn đi qua luồng thường. |
        | **Câu hỏi quá mơ hồ** | Hỏi lại người dùng muốn nói tới bệnh, xét nghiệm hay thuốc nào. |
        | **Yêu cầu bị cấm**, ví dụ ra lệnh bỏ qua kiểm chứng | Từ chối, không tìm và không gọi mô hình ngôn ngữ. Bộ lọc chỉ nhận ra các mẫu câu đã biết. |
        | **Không tìm thấy bằng chứng** | Báo chưa đủ bằng chứng, không đoán. |
        | **Groq lỗi hoặc hết lượt** | Chuyển sang Claude Haiku 5.5. Nếu cả hai đều lỗi thì hiện đoạn trích nguyên văn từ tài liệu. |
        | **Chạy quá 60 giây** | Backend dừng chờ và báo hết thời gian. |

        *Xem thêm: mục 5.1 và câu 47 về cách tìm, viết và kiểm chứng. Mã nguồn: `app/api.py`, `src/service.py`, `src/agents/workflow.py`.*

        ### Câu 49. Demo hệ thống với một tình huống thực tế: các bước xử lý, tương tác giữa agent, tri thức tìm được và câu trả lời cuối là gì?

        **Trả lời ngắn.** Người dùng điền biểu mẫu và được khuyên đi xét nghiệm sớm. Sau đó người này hỏi xét nghiệm A1C có cần nhịn đói không. Hệ thống tìm được tài liệu của NIDDK và trả lời là không cần, có thể ăn uống trước khi làm.

        **Tình huống.** Một người 52 tuổi, BMI 29,4 và tăng huyết áp muốn biết có nên đi xét nghiệm không. Sau đó người này hỏi thêm về xét nghiệm A1C. Các ảnh dưới đây được chụp từ bản demo đang chạy.

        #### Bước 1. Điền biểu mẫu và bấm “Đánh giá”

        ![Biểu mẫu đã điền của hồ sơ 52 tuổi, BMI 29,4, tăng huyết áp, với nút Đánh giá ở cuối](attachment:demo_1_form.jpg)

        *Hình 10. Biểu mẫu của hồ sơ mẫu 52 tuổi. Nút “Điền hồ sơ mẫu” điền sẵn các ô để demo nhanh.*

        #### Bước 2. Nhận kết luận

        ![Khung kết luận Bạn nên đi xét nghiệm sớm với ba lý do và lời nhắc đi khám ngay khi có triệu chứng](attachment:demo_2_conclusion.jpg)

        *Hình 11. Kết luận và ba lý do. Năm yếu tố đáng lưu ý nằm ngay bên dưới, xem đầy đủ ở hình 2.*

        #### Bước 3. Xem các agent đã làm gì

        Mở mục “Chi tiết kỹ thuật” ở cuối báo cáo. Điểm 0,7237 cao hơn ngưỡng 0,4679 nên hồ sơ bị gắn cờ.

        ![Thẻ Điểm của mô hình: điểm 0.7237, ngưỡng 0.4679, gắn cờ Có](attachment:demo_3_score.jpg)

        *Hình 12. Điểm do `PredictionAgent` tính.*

        ![Bảng dấu vết agent với năm agent, trạng thái và thời gian chạy của từng agent](attachment:demo_4_agents.jpg)

        *Hình 13. Dấu vết của năm agent trong lần đánh giá này (ba cột đầu của bảng).*

        `ProfileAgent` kiểm tra hồ sơ trước. `PredictionAgent` và `KnowledgeAgent` chạy cùng lúc. Sau đó `ReportAgent` ghép phần giải thích đã soạn sẵn và `VerificationAgent` kiểm tra câu trích. Phần này không gọi mô hình ngôn ngữ, nên demo được cả khi hết hạn mức API.

        #### Bước 4. Hỏi tiếp ở thẻ “Hỏi đáp có nguồn”

        ![Đoạn chat hỏi xét nghiệm A1C có cần nhịn đói không, câu trả lời là không, kèm nguồn Diabetes Tests and Diagnosis](attachment:demo_5_chat.jpg)

        *Hình 14. Câu trả lời cuối kèm nguồn.*

        Lần này `KnowledgeAgent` viết lại câu hỏi và tìm tài liệu, `ReportAgent` viết câu trả lời, `VerificationAgent` kiểm chứng trước khi hiện ra màn hình.

        #### Bước 5. Xem tri thức tìm được

        ![Mục Chi tiết truy xuất mở ở đoạn số 6 của NIDDK, có câu You can eat and drink before this test](attachment:demo_6_evidence.jpg)

        *Hình 15. Mục “Chi tiết truy xuất” của câu trả lời ở hình 14: sáu đoạn đầu trong 20 đoạn tìm được.*

        Đoạn số 6 của NIDDK là căn cứ của câu trả lời: “You can eat and drink before this test.”

        Câu trả lời do mô hình ngôn ngữ viết, nên lời văn có thể khác ở lần demo sau.
        """),
        markdown("""
        ### Câu 50. Đánh giá hệ đa agent thế nào về mô hình, truy xuất, độ đúng của câu trả lời, phối hợp agent, thời gian và độ tin cậy?

        **Trả lời ngắn.** Đề tài đánh giá riêng từng phần rồi mới đánh giá cả hệ thống, vì chỉ nhìn câu trả lời cuối thì không biết lỗi nằm ở đâu. Kết quả tốt nhất là hỏi đáp đúng 87/100 câu. Hai điểm chưa đạt rõ nhất là precision của mô hình và khả năng tìm đủ bằng chứng.

        | Khía cạnh | Cách đo | Kết quả |
        | --- | --- | --- |
        | **Mô hình học sâu** | Recall, precision trên 182.350 hồ sơ test | 84,95% và 28,81%. Precision **chưa đạt** mốc 40%. |
        | **Truy xuất** | Số câu tìm đủ bằng chứng đã đánh dấu | 62/75 câu (83%). **Chưa đạt** mốc 90%. |
        | **Câu trả lời** | 100 câu hỏi có danh sách ý bắt buộc và điều không được nói | Đúng 87/100 câu. |
        | **Phối hợp agent** | Bài kiểm thử cho nhánh song song, vòng sửa và giới hạn số lần gọi. Thống kê số lần gọi trên 100 câu. | Các bài kiểm thử đều đạt. Trung vị 3 lần gọi mỗi câu. |
        | **Thời gian** | Đo trên 100 câu | Trung vị 14,8 giây. 90% số câu xong trong khoảng 30 giây. |
        | **Độ tin cậy** | Bài kiểm thử tự động, gồm cả tình huống mô hình ngôn ngữ lỗi | 678 bài đều đạt. |

        **Giới hạn của phép đo:**

        - Mức recall mục tiêu của mô hình được đổi từ 80% lên 85% sau khi đã xem kết quả test, nên kết quả test không còn hoàn toàn độc lập.
        - Bộ 100 câu cũng được dùng để sửa lỗi, và chưa được chuyên gia y tế thẩm định.
        - Lần đo chỉ dùng Claude Haiku 5.5, còn bản demo gọi Groq trước. Chưa đo điểm và thời gian khi dùng Groq.
        - Haiku vừa trả lời vừa chấm, nên điểm có thể hơi cao.
        - Điểm hỏi đáp được đo trước vài thay đổi cuối của mã nguồn và chưa đo lại.
        - Chưa đo khi nhiều người dùng cùng lúc, và chưa so với bản một agent.

        *Xem thêm: mục 3.8, 4.6 và phần 6.*
        """),
        markdown("""
        ### Câu 51. Hệ thống có những giới hạn và rủi ro nào? Có thể cải thiện kiến trúc, phối hợp agent, tri thức, bảo mật và triển khai ra sao?

        **Trả lời ngắn.** Rủi ro lớn nhất là người dùng tin nhầm kết quả. Người được báo “chưa thấy dấu hiệu” vẫn có thể mắc bệnh, còn khoảng 7 trong 10 người bị gắn cờ là báo nhầm. Vì vậy ứng dụng chỉ gợi ý đi xét nghiệm, **không thay thế bác sĩ**. Bốn việc nên làm trước là: thêm bước nhận ra ca khẩn cấp, bảo vệ dữ liệu cá nhân, nhờ bác sĩ duyệt nội dung và kiểm chứng trên người Việt Nam.

        #### a) Giới hạn và rủi ro hiện tại

        | Giới hạn | Rủi ro với người dùng |
        | --- | --- |
        | **Mô hình học từ người Mỹ**, nhãn do người trả lời tự khai. Chưa đo trên người Việt Nam. | Điểm có thể lệch với người Việt Nam. |
        | **Riêng mô hình bỏ sót gần một nửa** số người 18–44 tuổi có nhãn bệnh. | Người trẻ mắc bệnh có thể yên tâm nhầm. |
        | **Chưa tìm đủ bằng chứng** ở 13/75 câu hỏi. | Câu trả lời có thể thiếu ý quan trọng. |
        | **Phần hỏi đáp chưa nhận ra ca khẩn cấp.** | Người đang nguy hiểm chờ câu trả lời thay vì đi cấp cứu. |
        | **Nội dung chưa được bác sĩ duyệt.** | Lời giải thích có thể chưa phù hợp. |
        | **Câu hỏi được gửi tới dịch vụ AI ở nước ngoài.** | Lộ thông tin sức khỏe nếu người dùng tự viết vào câu hỏi. |

        Các phần b) đến f) là **đề xuất, chưa thực hiện**.

        #### b) Cải thiện kiến trúc

        ![Kiến trúc đề xuất cho phần hỏi đáp: thêm bước an toàn, kho lưu trữ và đường quay lại tìm bằng chứng](attachment:improved_architecture.png)

        *Hình 16. Kiến trúc đề xuất cho phần hỏi đáp. Màu cam là phần thêm mới hoặc thay đổi.*

        | Phần cần sửa | Đang vướng gì | Cải thiện theo hướng | Biết đã tốt hơn khi |
        | --- | --- | --- | --- |
        | **Đầu luồng** | Câu hỏi nguy hiểm đi như câu hỏi thường. | Thêm **bước an toàn** trước khi gọi mô hình ngôn ngữ. Gặp dấu hiệu nguy hiểm thì khuyên đi cấp cứu ngay. | Không bỏ sót ca nào trong bộ câu hỏi khẩn cấp do bác sĩ soạn. |
        | **Đường đi của câu hỏi** | Câu hỏi vẫn đi qua `ProfileAgent` và `PredictionAgent` dù hai agent này không làm gì. | Tách thành hai luồng: đánh giá hồ sơ và hỏi đáp. Mục đích là dễ hiểu, dễ sửa, không phải để chạy nhanh hơn. | Mọi bài kiểm thử cũ vẫn đạt. |
        | **Nơi lưu dữ liệu** | Báo cáo và lịch sử hỏi nằm trong bộ nhớ, giữ một giờ và mất khi khởi động lại. | Chuyển sang cơ sở dữ liệu. Nhờ vậy có thể chạy nhiều backend cùng lúc. | Khởi động lại mà người dùng vẫn hỏi tiếp được. |
        | **Số lượng agent** | Chưa biết năm agent có tốt hơn một agent không. | Chạy bản một agent trên cùng bộ câu hỏi, rồi bỏ bước không có ích. | Có số so sánh về độ đúng, thời gian và chi phí. |

        #### c) Cải thiện phối hợp agent

        | Phần cần sửa | Đang vướng gì | Cải thiện theo hướng | Biết đã tốt hơn khi |
        | --- | --- | --- | --- |
        | **Viết và kiểm chứng** | Hai agent thường dùng cùng một mô hình ngôn ngữ, nên có thể sai giống nhau. | Cho `VerificationAgent` dùng mô hình của hãng khác. | Bắt được nhiều ý sai hơn trên các ý đã có người chấm. |
        | **Câu hỏi nhiều ý** | Mới đúng 15/20 câu. Trong 5 câu sai, 4 câu đã có đủ bằng chứng nhưng viết thiếu ý. | `KnowledgeAgent` tách câu hỏi thành danh sách ý. `ReportAgent` trả lời từng ý, `VerificationAgent` đối chiếu lại danh sách. | Đạt mốc 80% trên câu hỏi mới. |
        | **Đường quay lại** | Ý không đạt chỉ được trả về để viết lại, dù nguyên nhân có thể là thiếu tài liệu. | Thiếu tài liệu thì quay về `KnowledgeAgent` để tìm lại. Viết sai thì quay về `ReportAgent`. Vẫn giới hạn một lần. | Ít ý bị bỏ hơn mà thời gian không tăng nhiều. |

        #### d) Cải thiện tri thức

        | Phần cần sửa | Đang vướng gì | Cải thiện theo hướng | Biết đã tốt hơn khi |
        | --- | --- | --- | --- |
        | **Nội dung** | Tài liệu, câu giải thích và quan hệ trên đồ thị chưa được bác sĩ duyệt. | Bác sĩ duyệt, bắt đầu từ các câu giải thích và quan hệ hay dùng nhất. | Mỗi nội dung có người duyệt và ngày duyệt. |
        | **Xếp hạng đoạn** | Đoạn đúng có trong kho nhưng đôi khi không lọt vào 20 đoạn. | Dùng mô hình xếp hạng lại (reranker). Đã thử: số câu đủ bằng chứng tăng từ 120 lên 126 trên 165 câu, nhưng chậm thêm khoảng 8 giây trên CPU và có thể do may rủi. Cần GPU. | Đạt mốc 90% câu đủ bằng chứng. |
        | **Tìm theo từ khóa** | Từ khóa tiếng Việt không khớp tài liệu tiếng Anh khi câu hỏi chưa được dịch. | Bỏ bước từ khóa ở trường hợp này rồi đo lại. | Tìm đủ bằng chứng tiếng Anh ở nhiều hơn 39/49 câu. |
        | **Cập nhật** | Hướng dẫn y tế thay đổi, còn kho tài liệu thì đứng yên. 98/100 tài liệu chưa rà soát xong quyền sử dụng. | Kiểm tra nguồn định kỳ, nạp lại bản mới, xin phép từng nguồn. | Không còn tài liệu hết hiệu lực hoặc chưa rõ quyền. |

        #### e) Cải thiện bảo mật

        **Đã có:** backend chỉ nhận kết nối từ máy đang chạy, tối đa 30 yêu cầu gửi lên mỗi phút, giới hạn dung lượng, và thông báo lỗi không lặp lại dữ liệu sức khỏe.

        | Phần cần sửa | Đang vướng gì | Cải thiện theo hướng | Biết đã tốt hơn khi |
        | --- | --- | --- | --- |
        | **Dữ liệu cá nhân** | Câu hỏi gửi nguyên văn ra ngoài. Thẻ hỏi đáp chưa có thông báo. | Xin đồng ý trước khi hỏi. Che tên, số điện thoại, địa chỉ trước khi gửi. | Câu hỏi thử có thông tin cá nhân đều được che. |
        | **Người dùng** | Chưa có đăng nhập. | Thêm tài khoản. Mỗi người chỉ xem và xóa được dữ liệu của mình. | Tài khoản khác không mở được báo cáo. |
        | **Yêu cầu sai hoặc tấn công** | Bộ lọc chỉ nhận ra mẫu câu đã biết. Với 4/15 câu gài bẫy, hệ thống chỉ báo thiếu thông tin thay vì từ chối hoặc sửa điều sai. | Thêm bước phân loại yêu cầu, coi tài liệu chỉ là dữ liệu, không phải lệnh. | Đúng nhiều hơn trên bộ câu gài bẫy mới. |

        #### f) Cải thiện triển khai

        | Phần cần sửa | Đang vướng gì | Cải thiện theo hướng | Biết đã tốt hơn khi |
        | --- | --- | --- | --- |
        | **Máy chủ** | Mới chạy trên máy cá nhân, chưa có HTTPS. | Đưa lên máy chủ có HTTPS và cách quay về bản cũ khi lỗi. | Truy cập an toàn được từ bên ngoài. |
        | **Tải và tốc độ** | Chưa thử nhiều người dùng cùng lúc. Một câu hỏi thường mất 14,8 giây. | Thử tải. Hiện tiến trình từng bước trong lúc chờ. | Biết hệ thống phục vụ được bao nhiêu người cùng lúc. |
        | **Theo dõi** | Chưa có cảnh báo khi dịch vụ lỗi hoặc hết hạn mức. | Theo dõi lỗi, thời gian và chi phí, không ghi nội dung sức khỏe. Dùng gói API trả phí. | Người vận hành biết lỗi trước khi người dùng báo. |

        #### g) Nên làm gì trước?

        1. **An toàn và pháp lý:** nhận ra ca khẩn cấp, xin đồng ý, che thông tin cá nhân, bác sĩ duyệt nội dung.
        2. **Chất lượng:** câu hỏi nhiều ý, tìm đủ bằng chứng, mô hình kiểm chứng khác hãng, so với bản một agent.
        3. **Vận hành:** cơ sở dữ liệu, máy chủ, thử tải và theo dõi.
        4. **Kiểm chứng y tế:** phối hợp với cơ sở y tế để đo trên người Việt Nam có xét nghiệm, rồi mới mở rộng.

        *Xem thêm: mục 4.6, 7.2 và lộ trình đưa ứng dụng ra thị trường ở mục 7.3.*
        """),
    ]
    for cell in cells:
        if cell.cell_type == "markdown":
            cell.source = colored(cell.source)
        for name in re.findall(r"\(attachment:([^)]+)\)", cell.source):
            image = b64encode((ASSETS / name).read_bytes()).decode("ascii")
            kind = "image/jpeg" if name.endswith(".jpg") else "image/png"
            cell.attachments = {**cell.get("attachments", {}), name: {kind: image}}
    return cells
