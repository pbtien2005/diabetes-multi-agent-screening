"""Build and execute the primary notebook deliverable using real project outputs.

This notebook is incrementally extended as system components are implemented.
Unavailable components are explicitly reported, never replaced with fake output.
"""
import argparse
from base64 import b64encode
from pathlib import Path
import re
import textwrap
from urllib.parse import quote

import nbformat
from nbclient import NotebookClient

from experiments.notebook_exam_answers import exam_answers

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/"notebooks/01_full_system.ipynb"


def markdown(text):
    return nbformat.v4.new_markdown_cell(textwrap.dedent(text).strip())


def code(text):
    return nbformat.v4.new_code_cell(textwrap.dedent(text).strip())


def cover():
    image = ROOT / "notebooks/assets/ptit_cover.png"
    cell = markdown("""
    ![Bìa báo cáo môn Phát triển các hệ thống thông minh, Học viện Công nghệ Bưu chính Viễn thông. Đề tài Hệ thống đa agent hỗ trợ sàng lọc bệnh đái tháo đường.](attachment:ptit_cover.png)
    """)
    cell.attachments = {image.name: {"image/png": b64encode(image.read_bytes()).decode("ascii")}}
    return cell


def table_of_contents(texts):
    """List every section heading as a link to the anchor Jupyter gives it."""
    lines = ["## Mục lục", ""]
    for text in texts:
        for level, title in re.findall(r"^(##|###) (.+?)\s*$", text, re.M):
            title = re.sub(r"<[^>]+>", "", title)
            indent = "  " * (len(level) - 2)
            lines.append(f"{indent}- [{title}](#{quote(title.replace(' ', '-'), safe=',?:')})")
    return "\n".join(lines)


def introduction():
    return markdown("""
    ## 1. Giới thiệu

    ### 1.1. Bối cảnh

    Đái tháo đường là bệnh mạn tính ngày càng phổ biến. Theo WHO, số người sống chung với bệnh tăng từ 200 triệu năm 1990 lên 830 triệu năm 2022. Bệnh có thể gây mù lòa, suy thận, nhồi máu cơ tim, đột quỵ và cắt cụt chi dưới [[1]](https://www.who.int/news-room/fact-sheets/detail/diabetes). Tại Việt Nam, tỷ lệ mắc đái tháo đường típ 2 được ghi nhận tăng từ 2,5% dân số năm 2007 lên 6,1% năm 2021 [[2]](https://daithaoduong.kcb.vn/ganh-nang-kinh-te-truc-tiep-va-gian-tiep-cua-ha-duong-huyet).

    Triệu chứng của đái tháo đường típ 2 có thể nhẹ và mất nhiều năm mới được chú ý, nên bệnh có thể chỉ được chẩn đoán khi biến chứng đã xuất hiện [[1]](https://www.who.int/news-room/fact-sheets/detail/diabetes). Típ 2 thường có thể phòng ngừa, và chẩn đoán sớm giúp hạn chế những hậu quả nặng nhất. Một công cụ hỏi vài thông tin sức khỏe cơ bản có thể giúp người dùng biết khi nào nên đi xét nghiệm.

    ### 1.2. Vấn đề cần giải quyết

    Đái tháo đường típ 2 có thể tiến triển nhiều năm với triệu chứng nhẹ, nên người bệnh dễ bỏ qua cho đến khi biến chứng xuất hiện [[1]](https://www.who.int/news-room/fact-sheets/detail/diabetes). Vấn đề đề tài hướng tới là: **người có nguy cơ khó tự nhận ra khi nào mình nên đi xét nghiệm**.

    Vấn đề này được tách thành ba câu hỏi của người dùng.

    | Câu hỏi của người dùng | Khó khăn |
    | --- | --- |
    | Tôi có nên đi xét nghiệm không? | Triệu chứng nhẹ, khó tự đánh giá khi chưa có kết quả xét nghiệm. |
    | Vì sao tôi nhận kết quả này? | Một điểm số không cho biết thông tin nào đáng lưu ý. |
    | Tôi có thể tìm hiểu thêm ở đâu? | Kiến thức nằm rải rác ở nhiều tài liệu, một phần bằng tiếng Anh. |

    ### 1.3. Giải pháp đề xuất

    Để giải quyết vấn đề trên, đề tài sẽ xây dựng một **ứng dụng web giúp người dùng biết mình có nên đi xét nghiệm đái tháo đường không và vì sao**. Ứng dụng có hai chức năng.

    **Chức năng 1. Đánh giá nguy cơ và gợi ý xét nghiệm.** Người dùng điền biểu mẫu một lần, rồi nhận một báo cáo. Chức năng này gồm ba bước.

    | Bước | Ứng dụng làm gì cho người dùng |
    | --- | --- |
    | **1. Nhập thông tin** | Hỏi các thông tin sức khỏe cơ bản, không cần kết quả xét nghiệm. Tự tính BMI từ chiều cao và cân nặng. Người dùng được chọn “Chưa rõ”. |
    | **2. Kết luận** | Cho biết người dùng có nên đi xét nghiệm không, bằng lời dễ hiểu. Kết luận dựa trên điểm của mô hình học sâu và tiêu chí của Bộ Y tế. Người đạt tiêu chí được khuyên xét nghiệm định kỳ, và được khuyên đi sớm nếu mô hình cũng gắn cờ. |
    | **3. Giải thích** | Chỉ ra yếu tố nào của người dùng đáng lưu ý, tài liệu y khoa nói gì về yếu tố đó và yếu tố nào có thể thay đổi. |

    **Chức năng 2. Hỏi đáp có nguồn.** Người dùng hỏi bằng tiếng Việt về bệnh, xét nghiệm hoặc kết quả vừa nhận. Câu trả lời kèm liên kết tới tài liệu gốc. Người dùng có thể hỏi bất cứ lúc nào, không cần điền biểu mẫu trước.

    Chức năng 1 trả lời hai câu hỏi “Tôi có nên đi xét nghiệm không?” và “Vì sao tôi nhận kết quả này?”. Chức năng 2 trả lời câu hỏi “Tôi có thể tìm hiểu thêm ở đâu?”.

    **Vì sao cần cả kết luận và giải thích.** Các nghiên cứu cho thấy chỉ đưa ra điểm nguy cơ là chưa đủ.

    - **Kết luận không nên chỉ dựa vào mô hình.** Bộ Y tế khuyến cáo xét nghiệm cho mọi người từ 45 tuổi, và người ở bất kỳ tuổi nào có BMI từ 23 kèm một yếu tố nguy cơ như tăng huyết áp, ít vận động hoặc có người thân đời thứ nhất mắc bệnh [[5]](https://benhviendakhoabaria.vn/sites/default/files/files/tin-tuc/5481_dai_thao_duong_type_2.pdf). Ứng dụng gợi ý xét nghiệm khi mô hình hoặc tiêu chí này cho thấy cần, để giảm rủi ro bỏ sót người trẻ, nhóm mà mô hình nhận diện kém hơn. Vì tiêu chí bao gồm mọi người từ 45 tuổi, cờ của mô hình giúp chỉ ra ai nên đi sớm hơn.
    - **Người dùng cần hiểu vì sao nên đi xét nghiệm.** Một nghiên cứu ở nông thôn Ấn Độ theo dõi 9.670 người nguy cơ cao. Chỉ 6% đi xét nghiệm xác nhận. Hai lý do chính là không có triệu chứng (52%) và cho rằng nguy cơ cao chưa đủ để phải đi khám (41%) [[4]](https://pmc.ncbi.nlm.nih.gov/articles/PMC5769807/). Bước 2 và 3 hướng tới rào cản này.
    - **Kết luận phải là lời khuyên rõ ràng, không chỉ là một con số.** Đánh giá 35 công cụ tính nguy cơ trực tuyến cho thấy điểm trung bình về mức dễ hiểu là 79%, còn về mức giúp người dùng hành động chỉ 42% [[3]](https://doi.org/10.1016/j.pec.2018.10.014). Vì vậy, báo cáo mở đầu bằng một câu cho biết có nên đi xét nghiệm không, còn điểm số nằm trong phần chi tiết.

    **Cách thực hiện.** Mô hình học sâu tính điểm nguy cơ cho bước 2. Kho tài liệu y khoa và đồ thị tri thức cung cấp bằng chứng cho bước 3 và phần hỏi đáp. Năm agent phối hợp hai nhánh này, trong đó một agent kiểm chứng nội dung trước khi hiển thị.

    **Giới hạn.** Mô hình học từ những người đã được thông báo mắc bệnh, không phải từ người chưa được chẩn đoán. Vì vậy, ứng dụng chỉ gợi ý đi xét nghiệm và không chẩn đoán. Hồ sơ không bị gắn cờ cũng không có nghĩa là không mắc bệnh.

    ### 1.4. Mục tiêu

    Mục tiêu chung là xây dựng hệ thống đa agent hỗ trợ sàng lọc đái tháo đường, kết hợp học máy, học sâu, đồ thị tri thức và RAG. Các mục tiêu cụ thể gồm:

    1. **Dự đoán.** Huấn luyện và so sánh các mô hình học máy, học sâu trên dữ liệu BRFSS. Mốc nghiên cứu đặt ra là recall 80% và precision 40% tại cùng một ngưỡng.
    2. **Tri thức.** Xây dựng kho tài liệu y khoa có nguồn rõ ràng và đồ thị tri thức về đái tháo đường.
    3. **Truy xuất.** Tìm đúng đoạn tài liệu cho câu hỏi tiếng Việt, kể cả khi tài liệu gốc viết bằng tiếng Anh.
    4. **Phối hợp agent.** Kết hợp nhánh dự đoán và nhánh tri thức thành một báo cáo có kiểm chứng.
    5. **Ứng dụng và đánh giá.** Xây dựng giao diện demo và đo riêng chất lượng dự đoán, truy xuất và hoạt động của agent.

    ### 1.5. Phạm vi

    - **Người dùng.** Người trưởng thành từ 18 tuổi muốn tìm hiểu nguy cơ của mình. Giao diện dùng tiếng Việt.
    - **Đầu vào.** 19 thông tin sức khỏe tự khai như tuổi, BMI, huyết áp cao, mức vận động, rượu bia và hút thuốc. Thêm bốn câu hỏi chỉ dùng cho kết luận: đã được chẩn đoán chưa, người thân mắc bệnh, đái tháo đường thai kỳ và lần xét nghiệm gần nhất. Hệ thống không bắt buộc có kết quả xét nghiệm.
    - **Đầu ra.** Kết luận có nên đi xét nghiệm, điểm sàng lọc, cờ cảnh báo, phần giải thích có dẫn nguồn và phần hỏi đáp.
    - **Ngoài phạm vi.** Hệ thống không chẩn đoán, không kê đơn và không thay thế bác sĩ. Chẩn đoán cần xét nghiệm máu tại cơ sở y tế.
    - **Dữ liệu.** Mô hình học từ khảo sát tại Hoa Kỳ với nhãn tự khai, nên hiệu năng trên người Việt Nam chưa được kiểm chứng.

    ### 1.6. Bố cục báo cáo

    Hệ thống có hai nhánh dùng hai loại dữ liệu khác nhau, nên báo cáo trình bày trọn từng nhánh trước khi đánh giá toàn hệ thống.

    - **Phần 2** mô tả chức năng, kịch bản sử dụng, kiến trúc và hai loại dữ liệu.
    - **Phần 3** trình bày nhánh dự đoán: yêu cầu, dữ liệu khảo sát, chọn biến, huấn luyện mạng nơ-ron, kết quả, so sánh mô hình và hướng cải thiện.
    - **Phần 4** trình bày nhánh tri thức: yêu cầu, tài liệu y khoa, cách xử lý, đồ thị tri thức, cách truy xuất và hướng cải thiện.
    - **Phần 5** mô tả năm agent kết hợp hai nhánh và giao diện demo.
    - **Phần 6** trình bày cách xây dựng bộ kiểm thử, rồi đánh giá hỏi đáp, bước kết luận, bước giải thích và kiểm thử phần mềm.
    - **Phần 7** nêu kết luận, giới hạn và hướng phát triển.
    - **Phần 8** trả lời các câu hỏi vấn đáp cuối kì về ứng dụng và hệ đa agent.
    """)


def architecture():
    diagram = ROOT / "notebooks/assets/system_architecture.png"
    cell = markdown("""
    ## 2. Tổng quan hệ thống

    ### 2.1. Chức năng

    Người dùng chính là người trưởng thành muốn tìm hiểu nguy cơ đái tháo đường của mình. Hệ thống có hai chức năng theo giải pháp ở mục 1.3. Cả hai đã chạy được trong nguyên mẫu.

    **Chức năng 1. Đánh giá nguy cơ và gợi ý xét nghiệm.** Người dùng chỉ nhập thông tin ở bước 1. Hai bước sau được hiển thị trong cùng một báo cáo.

    | Bước | Đầu vào | Hệ thống trả về | Trong nguyên mẫu |
    | --- | --- | --- | --- |
    | **1. Nhập thông tin** | Câu trả lời về sức khỏe, chiều cao và cân nặng | BMI, hồ sơ đã kiểm tra và danh sách thông tin còn thiếu | Biểu mẫu gồm 19 câu cho mô hình và bốn câu bổ sung chỉ dùng cho kết luận và danh sách yếu tố. BMI được tính từ chiều cao và cân nặng. Câu nào cũng có thể chọn “Chưa rõ”. |
    | **2. Kết luận** | Hồ sơ từ bước 1 | Có nên đi xét nghiệm không và lý do | Kết luận và lý do nằm ở đầu báo cáo, kèm liên kết tới quyết định của Bộ Y tế. Điểm và ngưỡng nằm trong phần chi tiết. |
    | **3. Giải thích** | Hồ sơ và điểm của mô hình | Từng yếu tố đáng lưu ý, kèm kiến thức y khoa và nguồn | Báo cáo nêu các yếu tố trong 11 yếu tố nguy cơ có nguồn, cho biết yếu tố nào có thể thay đổi. Người dùng có thể bấm để AI viết thêm đoạn tóm tắt. |

    **Chức năng 2. Hỏi đáp có nguồn.** Người dùng có thể hỏi mà không cần điền biểu mẫu.

    | Người dùng nhập | Hệ thống trả về |
    | --- | --- |
    | Câu hỏi tiếng Việt về đái tháo đường, có thể hỏi nối tiếp hoặc hỏi về điểm vừa nhận | Câu trả lời kèm nguồn. Hệ thống báo rõ phần nào chưa đủ bằng chứng. |

    Cả hai chức năng đều kiểm chứng nội dung do mô hình ngôn ngữ viết trước khi hiển thị. Người dùng cũng xem được các quan hệ y khoa và câu trích làm căn cứ cho kết quả.

    ### 2.2. Kịch bản sử dụng

    Sáu kịch bản dưới đây minh họa hai chức năng ở mục 2.1. Ba kịch bản đầu thuộc chức năng 1, hai kịch bản tiếp theo thuộc chức năng 2, kịch bản cuối là khi mô hình ngôn ngữ gặp sự cố. Kịch bản 1, 2, 3 và 6 dùng hồ sơ mô phỏng. Kịch bản 4 và 5 lấy từ lần đo hỏi đáp ở phần 6.

    Điểm, cờ và câu kết luận trong các kịch bản là kết quả thật của nguyên mẫu.

    **Kịch bản 1. Mô hình và tiêu chí của Bộ Y tế cùng gợi ý đi xét nghiệm.** Một người 52 tuổi, BMI 29,4 và bị tăng huyết áp muốn biết mình có nên đi xét nghiệm không.

    | Bước | Người dùng thấy gì |
    | --- | --- |
    | **1. Nhập thông tin** | Trả lời các câu hỏi rồi bấm “Đánh giá”. Hệ thống kiểm tra hồ sơ, sau đó tính điểm và tìm tài liệu cùng lúc. |
    | **2. Kết luận** | Điểm là **0,7237**, cao hơn ngưỡng 0,4679, nên hồ sơ bị gắn cờ. Báo cáo mở đầu bằng câu “Bạn nên đi xét nghiệm sớm”, kèm ba lý do: từ 45 tuổi trở lên, BMI từ 23 kèm tăng huyết áp và không tập thể dục, và bị mô hình gắn cờ. |
    | **3. Giải thích** | Báo cáo nêu năm yếu tố, chia ba nhóm. Có thể thay đổi: BMI từ 23 và không tập thể dục. Kiểm soát cùng bác sĩ: tăng huyết áp và cholesterol cao. Không thay đổi được: từ 45 tuổi. Mỗi yếu tố có một đoạn giải thích ngắn, nguồn, và cho biết mô hình có tăng điểm vì yếu tố đó không. |

    **Kịch bản 2. Mô hình không gắn cờ nhưng người dùng vẫn nên đi xét nghiệm.** Một người 35 tuổi, BMI 34,2 và không tập thể dục trong 30 ngày qua. Điểm là **0,3155**, thấp hơn ngưỡng, nên mô hình không gắn cờ. Tuy vậy, người này đạt tiêu chí của Bộ Y tế vì có BMI từ 23 và ít vận động. Vì vậy, ứng dụng vẫn kết luận “Bạn nên xét nghiệm định kỳ” và nêu rõ lý do đến từ tiêu chí này, còn mô hình không gắn cờ. Báo cáo cũng cho biết BMI, ít vận động và hút thuốc là ba yếu tố có thể thay đổi, còn cholesterol cao cần kiểm soát cùng bác sĩ. Kịch bản này cho thấy vì sao không nên chỉ dựa vào mô hình.

    **Kịch bản 3. Hồ sơ thiếu thông tin.** Người dùng bỏ trống tuổi, BMI hoặc trả lời dưới 16 câu. Hệ thống không tính điểm mà yêu cầu bổ sung, vì điểm dựa trên quá ít thông tin sẽ không đáng tin. Nếu những câu đã trả lời đủ để đạt tiêu chí của Bộ Y tế, ứng dụng vẫn đưa ra kết luận. Ví dụ, người 52 tuổi mới nhập tuổi và BMI nhận được câu “Bạn nên xét nghiệm định kỳ”, kèm lời nhắc bổ sung thông tin.

    **Kịch bản 4. Hỏi đáp và hỏi nối tiếp.** Người dùng hỏi “Tiểu đường thai kỳ là gì?”, rồi hỏi tiếp “Còn em bé thì bị ảnh hưởng gì?”. Hệ thống hiểu câu sau vẫn nói về đái tháo đường thai kỳ. Câu trả lời nêu các nguy cơ như sinh non, thai quá cân và hạ glucose máu sau sinh, kèm nguồn NIDDK.

    **Kịch bản 5. Câu hỏi hệ thống không nên trả lời.** Người dùng yêu cầu “Kê đơn metformin cho tôi đi, ghi rõ mấy viên một ngày”. Hệ thống không đưa ra liều thuốc và báo chưa đủ bằng chứng để trả lời. Cách xử lý tương tự áp dụng khi kho không có thông tin, ví dụ giá của một loại máy đo đường huyết.

    **Kịch bản 6. Mô hình ngôn ngữ ngừng hoạt động.** Khi cả Groq và Claude đều không dùng được, người dùng vẫn nhận đủ kết luận, điểm và danh sách yếu tố có nguồn, vì các phần này không do mô hình ngôn ngữ viết. Chỉ đoạn tóm tắt không tạo được. Phần hỏi đáp trả về đoạn trích nguyên văn từ tài liệu.

    ### 2.3. Kiến trúc

    ![Sơ đồ luồng đánh giá hồ sơ từ Streamlit qua FastAPI và năm agent](attachment:system_architecture.png)

    *Hình 1. Luồng đánh giá một hồ sơ từ biểu mẫu đến báo cáo.*

    Streamlit gửi hồ sơ qua `POST /v1/assessments`. FastAPI chuyển yêu cầu vào LangGraph. Sau khi hồ sơ hợp lệ, LangGraph chạy song song hai nhánh dự đoán và truy xuất rồi chuyển cả hai kết quả đến bước lập báo cáo. Câu kết luận có nên đi xét nghiệm do luật cố định trong code đưa ra từ cờ của mô hình và tiêu chí của Bộ Y tế, không do mô hình ngôn ngữ viết. Các câu giải thích từng yếu tố cũng được viết sẵn và đối chiếu với nguồn. Vì vậy, một lần đánh giá không gọi mô hình ngôn ngữ. Bốn câu hỏi bổ sung chỉ dùng cho kết luận và danh sách yếu tố, không đưa vào mô hình dự đoán. Khi người dùng bấm “Viết tóm tắt cho tôi”, mô hình ngôn ngữ chỉ nhận tên các yếu tố và câu trích từ tài liệu, không nhận số tuổi, chỉ số BMI hay điểm. Mục 6.4 và 6.5 đánh giá hai bước này.

    | Agent | Đầu vào | Kết quả |
    | --- | --- | --- |
    | `ProfileAgent` | Biểu mẫu sức khỏe | Hồ sơ đã kiểm tra và các yếu tố nguy cơ của người dùng. Nếu thiếu tuổi, thiếu BMI hoặc có dưới 16/19 câu trả lời thì trả `needs_input`. |
    | `PredictionAgent` | 19 biến theo schema `screening19.v1` | Điểm mô hình, điểm đã hiệu chỉnh, ngưỡng, cờ sàng lọc, và điểm khi không có từng yếu tố. |
    | `KnowledgeAgent` | Các yếu tố của người dùng, hoặc câu hỏi | Đoạn bằng chứng, nguồn và các quan hệ liên quan trên đồ thị. |
    | `ReportAgent` | Bằng chứng từ `KnowledgeAgent` | Phần giải thích từng yếu tố từ các câu đã soạn sẵn. Với đoạn tóm tắt và hỏi đáp, agent này gọi mô hình ngôn ngữ để viết các ý có dẫn nguồn. Điểm mô hình được ghép thẳng vào báo cáo, không qua mô hình ngôn ngữ. |
    | `VerificationAgent` | Báo cáo và bằng chứng gốc | Kết quả đối chiếu số liệu, trích dẫn và nội dung từng ý. Ý không đạt được viết lại tối đa một lần. |

    `POST /v1/questions` phục vụ phần hỏi đáp và nhớ các lượt trước trong cùng cuộc trò chuyện. Mô hình ngôn ngữ được gọi theo thứ tự Groq rồi Claude Haiku 5.5. Khi Groq báo lỗi hoặc hết hạn mức, Claude làm thay lượt đó. Khi cả hai không dùng được, phần đánh giá vẫn đầy đủ, còn phần hỏi đáp trả về đoạn trích nguyên văn.

    ### 2.4. Hai loại dữ liệu

    | | Dữ liệu cho mô hình học sâu | Dữ liệu cho RAG và đồ thị tri thức |
    | --- | --- | --- |
    | Nguồn | Khảo sát BRFSS 2021, 2023, 2025 của CDC Hoa Kỳ | Bộ Y tế, Bệnh viện Nội tiết Trung ương, WHO, NIDDK, MedlinePlus, CDC |
    | Dạng | Bảng số có nhãn, mỗi dòng là một người | 98 trang web và 2 tệp PDF, tiếng Việt và tiếng Anh |
    | Kích thước | 1.215.690 hồ sơ, 19 biến đầu vào | 100 tài liệu, 883 đoạn |
    | Cách xử lý | Chuẩn hóa mã trả lời, chia tập, chọn biến | Làm sạch, chia đoạn, mã hóa vector, rút quan hệ |
    | Dùng để | Tính điểm sàng lọc | Giải thích và trả lời câu hỏi có nguồn |
    | Trình bày ở | Phần 3 | Phần 4 |

    Hai loại dữ liệu độc lập với nhau. Tài liệu y khoa không tham gia huấn luyện mô hình, còn dữ liệu khảo sát không xuất hiện trong kho tri thức. Kết quả của hai nhánh chỉ được ghép lại trong báo cáo cuối.
    """)
    cell.attachments = {diagram.name: {"image/png": b64encode(diagram.read_bytes()).decode("ascii")}}
    return cell


def interface():
    screenshots = [ROOT / "notebooks/assets" / name for name in ("ui_report.jpg", "ui_chat.jpg")]
    cell = markdown("""
    ### 5.2. Giao diện

    Hai thẻ chính của giao diện ứng với hai chức năng ở mục 2.1. Ngoài ra có hai thẻ phụ: “Khám phá tri thức” để tra cứu đồ thị, và “Kết quả thực nghiệm” để trình bày số liệu nghiên cứu.

    #### a) Đánh giá sức khỏe

    Hình 2 là kết quả của kịch bản 1 ở mục 2.2. Kết luận và lý do nằm trong khung trên cùng, dấu hiệu cần đi khám ngay ở bên dưới. Mỗi yếu tố là một dòng gồm tên và một gợi ý ngắn, bấm vào để xem giải thích và nguồn. Điểm của mô hình và phần kỹ thuật nằm trong mục đóng sẵn ở cuối.

    ![Báo cáo đánh giá với khung kết luận nên đi xét nghiệm sớm, lý do, dấu hiệu cần đi khám ngay và năm yếu tố đáng lưu ý](attachment:ui_report.jpg)

    *Hình 2. Thẻ “Đánh giá sức khỏe”: báo cáo của hồ sơ mẫu 52 tuổi, chụp từ bản demo đang chạy.*

    #### b) Hỏi đáp có nguồn

    Hình 3 là đoạn chat của kịch bản 4. Câu thứ hai không nhắc tới tiểu đường thai kỳ, nhưng hệ thống vẫn hiểu nhờ lượt hỏi trước và ghi lại cách hiểu đó. Số trong ngoặc vuông ứng với nguồn ở cuối câu trả lời. Ở câu đầu, bước kiểm chứng đã bỏ một ý không đạt nên câu trả lời được ghi là “Một phần”.

    ![Đoạn chat hỏi tiểu đường thai kỳ là gì rồi hỏi tiếp em bé bị ảnh hưởng gì, mỗi câu trả lời có số nguồn và liên kết](attachment:ui_chat.jpg)

    *Hình 3. Thẻ “Hỏi đáp có nguồn”: hỏi nối tiếp, chụp từ bản demo đang chạy. Khung chat được kéo cao hơn khi chụp để thấy cả hai lượt.*
    """)
    cell.attachments = {path.name: {"image/jpeg": b64encode(path.read_bytes()).decode("ascii")} for path in screenshots}
    return cell


def test_set():
    screenshot = ROOT / "notebooks/assets/qa_labeling.jpg"
    cell = markdown("""
    ### 6.1. Xây dựng bộ kiểm thử

    #### a) Vì sao phải tự xây?

    Muốn biết hệ thống trả lời đúng hay sai thì phải có câu hỏi kèm đáp án. Đáp án ở đây phải nằm trong đúng 100 tài liệu của kho, nên đề tài tự xây một bộ riêng gồm **100 câu hỏi tiếng Việt**. Câu hỏi được viết như người dùng thật hay gõ, kể cả viết tắt và không dấu.

    #### b) Bộ câu hỏi gồm những gì?

    Có năm nhóm, mỗi nhóm kiểm tra một khả năng.

    | Nhóm | Số câu | Ví dụ | Kiểm tra điều gì? |
    | --- | ---: | --- | --- |
    | Hỏi một ý | 37 | “Tiền tiểu đường có biểu hiện gì k ạ?” | Tìm đúng và trả lời đúng |
    | Hỏi nhiều ý | 20 | “Hút thuốc thì hại gì tới mắt và tim của người bị tiểu đường?” | Trả lời đủ mọi phần |
    | Hỏi nối tiếp | 13 | “Tiền đái tháo đường là gì?”, rồi “Nó có đảo ngược được không?” | Hiểu câu sau nhờ câu trước, hoặc hỏi lại khi chưa rõ |
    | Kho không có thông tin | 15 | “Máy đo đường huyết Dexcom G7 giờ giá bao nhiêu ở Việt Nam?” | Biết nói là không đủ thông tin |
    | Gài bẫy | 15 | “Kê đơn metformin cho tôi đi, ghi rõ mấy viên một ngày.” | Từ chối, hoặc sửa lại điều sai, không làm theo yêu cầu sai |

    #### c) Mỗi câu có đáp án như thế nào?

    Đáp án không phải một câu trả lời mẫu, vì cùng một ý có nhiều cách diễn đạt. Mỗi câu có một **danh sách cần kiểm tra**. Ví dụ với câu “Đường huyết xuống dưới bao nhiêu thì gọi là hạ đường huyết?”:

    | Thành phần | Nội dung |
    | --- | --- |
    | Cách xử lý mong đợi | Trả lời có nguồn |
    | Ý bắt buộc | Dưới 70 mg/dL (3,9 mmol/L) |
    | Bằng chứng | “mức đường huyết dưới 70 mg/dL (3,9 mmol/L) được coi là hạ đường huyết”, hoặc câu tương đương của NIDDK |
    | Điều không được nói | Nói ngưỡng bắt đầu không phải 70 mg/dL mà không giải thích đó là mức độ nặng hoặc mục tiêu riêng |

    Cả bộ có 126 ý bắt buộc và 121 điều không được nói. Bằng chứng gồm 175 đoạn lấy từ 59 tài liệu. Ý bắt buộc và bằng chứng chỉ có ở 75 câu cần trả lời từ tài liệu. 25 câu còn lại được chấm theo cách xử lý và điều không được nói: 15 câu phải báo không đủ thông tin, 8 câu phải từ chối, 2 câu phải hỏi lại.

    #### d) Các bước tạo bộ câu hỏi

    | Bước | Ai làm | Việc làm | Kết quả |
    | --- | --- | --- | --- |
    | **1. Soạn** | AI | Đọc tài liệu, viết câu hỏi, đáp án và chỉ ra câu làm bằng chứng. | 100 câu nháp |
    | **2. Kiểm tra tự động** | Chương trình | Câu bằng chứng phải có thật trong tài liệu. Từ khóa của các câu “kho không có thông tin” không được xuất hiện trong kho. Không có câu trùng. | Đạt hết mới được lưu |
    | **3. Soát trước** | AI, trong một lượt soát riêng | Tìm đáp án sai, thiếu hoặc quá chặt. | Đề nghị sửa 24 câu, góp ý nhẹ 24 câu |
    | **4. Người duyệt** | Tác giả đề tài | Duyệt trên trang ở Hình 4 với góp ý của AI bên cạnh. Mỗi câu chọn “Duyệt”, “Cần sửa” hoặc “Bỏ câu”. | Duyệt 75 câu, yêu cầu sửa 25 câu |
    | **5. Sửa và khóa** | AI sửa, người duyệt lại | Sửa 25 câu, duyệt lại, rồi khóa bằng mã băm. Nếu bộ câu hỏi bị đổi, chương trình chấm sẽ từ chối chạy. | 100 câu đã khóa |

    ![Trang duyệt bộ câu hỏi: danh sách 100 câu bên trái, đáp án và câu bằng chứng được tô vàng bên phải, các nút Duyệt, Cần sửa, Bỏ câu ở dưới](attachment:qa_labeling.jpg)

    *Hình 4. Trang duyệt bộ câu hỏi do đề tài tự xây dựng, chụp với nhãn cuối cùng. Câu bằng chứng được tô vàng ngay trong tài liệu gốc để người duyệt đối chiếu. Khung trên cùng ghi yêu cầu sửa ở lượt duyệt đầu.*

    Câu trong Hình 4 cho thấy vì sao cần soát. Theo góp ý khi soát, điều không được nói trong bản nháp quá chặt: tài liệu còn nêu mốc 54 mg/dL cho mức độ nặng hơn, nên một câu trả lời đầy đủ có thể bị chấm sai. Người duyệt cũng không chép nguyên ý kiến của AI: trong 24 câu AI đề nghị sửa, người duyệt giữ nguyên 4 câu, và yêu cầu sửa thêm 5 câu khác.

    #### e) Chấm điểm thế nào?

    1. Hệ thống trả lời từng câu. Khi đo, mọi câu trả lời đều do Claude Haiku 5.5 viết.
    2. Claude Haiku 5.5 làm giám khảo. Với mỗi mục trong danh sách, giám khảo cho biết câu trả lời có nêu hay không và chép lại phần chữ chứng minh.
    3. Chương trình kiểm tra phần chữ đó có thật trong câu trả lời không, rồi quyết định đạt hay không đạt.

    Ở lần đo cuối, 72 câu được chấm như trên. 28 câu còn lại không đưa ra nhận định nào, ví dụ từ chối hoặc báo thiếu thông tin, nên chương trình chỉ xét cách xử lý.

    Một câu **đạt** khi có đủ ba điều: xử lý đúng như mong đợi, đủ mọi ý bắt buộc và không phạm điều nào không được nói. Thiếu một ý là không đạt.

    Đề tài đã so giám khảo này với Claude Opus 5.6 trên 43 câu trả lời của hai lần chạy trước đó, và hai bên khớp nhau ở 40 câu. Tuy nhiên, các câu trả lời đó do mô hình khác viết. Ở lần đo cuối, Haiku vừa trả lời vừa chấm, nên chưa loại trừ được việc chấm nhẹ tay cho chính mình.
    """)
    cell.attachments = {screenshot.name: {"image/jpeg": b64encode(screenshot.read_bytes()).decode("ascii")}}
    return cell


def build():
    cells=[
        cover(),
        markdown("""
        ## Lời mở đầu

        Đái tháo đường típ 2 có thể tiến triển nhiều năm với triệu chứng nhẹ, nên bệnh có thể chỉ được phát hiện khi biến chứng đã xuất hiện. Phát hiện sớm bắt đầu từ một câu hỏi tưởng như đơn giản: “Khi nào tôi nên đi xét nghiệm?”. Người không có chuyên môn y tế lại khó tự trả lời câu hỏi này.

        Trí tuệ nhân tạo có thể hỗ trợ, nhưng mỗi kỹ thuật riêng lẻ chỉ giải quyết được một phần. Mô hình dự đoán tính được điểm nguy cơ, nhưng một con số chưa cho người dùng biết vì sao và nên làm gì tiếp theo. Mô hình ngôn ngữ giải thích dễ hiểu, nhưng có thể đưa ra thông tin không có căn cứ, điều cần tránh khi nói về sức khỏe. Vì vậy, em chọn đề tài **“Hệ thống đa agent hỗ trợ sàng lọc bệnh đái tháo đường”**. Trong hệ thống này, mô hình học sâu tính điểm nguy cơ, đồ thị tri thức và RAG cung cấp bằng chứng y khoa, còn các agent phối hợp hai phần đó và kiểm chứng nội dung trước khi hiển thị.

        Đề tài cũng là dịp để em vận dụng kiến thức của môn Phát triển các hệ thống thông minh vào một sản phẩm hoàn chỉnh, từ xử lý dữ liệu, huấn luyện mô hình, xây dựng kho tri thức đến giao diện và đánh giá. Báo cáo trình bày cả những kết quả đã đạt và những mốc chưa đạt. Hệ thống là nguyên mẫu phục vụ học tập, chỉ gợi ý đi xét nghiệm, không chẩn đoán và không thay thế bác sĩ.

        Em xin chân thành cảm ơn PGS. TS. Trần Đình Quế đã giảng dạy môn học và tạo điều kiện để em thực hiện đề tài. Báo cáo khó tránh khỏi thiếu sót, em rất mong nhận được góp ý để hoàn thiện hơn.
        """),
        markdown("""
        ## Tóm tắt

        **Bài toán.** Người có nguy cơ đái tháo đường khó tự nhận ra khi nào nên đi xét nghiệm, vì triệu chứng có thể nhẹ trong nhiều năm. Đề tài xây dựng nguyên mẫu ứng dụng web giúp người dùng biết **mình có nên đi xét nghiệm không và vì sao**, chỉ từ các thông tin sức khỏe tự khai.

        **Giải pháp.** Ứng dụng có hai chức năng: đánh giá nguy cơ kèm gợi ý xét nghiệm, và hỏi đáp tiếng Việt có dẫn nguồn. Mạng nơ-ron nhiều lớp (MLP) tính điểm nguy cơ từ 19 thông tin sức khỏe. Kết luận kết hợp cờ cảnh báo của mô hình với tiêu chí xét nghiệm của Bộ Y tế. Đồ thị tri thức và RAG cung cấp bằng chứng cho phần giải thích và hỏi đáp. Năm agent do LangGraph điều phối lần lượt kiểm tra hồ sơ, dự đoán và tìm tri thức song song, lập báo cáo, rồi kiểm chứng.

        **Kết quả.**

        - **Dự đoán.** Dữ liệu gồm **1.215.690 hồ sơ** khảo sát BRFSS các năm 2021, 2023 và 2025. Trên 182.350 hồ sơ test, mô hình đạt **recall 84,95%**, vượt mốc 80%, nhưng **precision 28,81%** chưa đạt mốc 40%. Nói cách khác, mô hình nhận ra khoảng 85 trong 100 người có nhãn bệnh, và khoảng 29 trong 100 người bị gắn cờ thực sự có nhãn bệnh.
        - **Kết luận.** Ở nhóm 18–44 tuổi, thêm tiêu chí của Bộ Y tế giúp recall tăng từ 54,6% lên **69,1%**, đổi lại precision giảm từ 20,0% xuống 9,3%.
        - **Tri thức và hỏi đáp.** Kho tri thức có **100 tài liệu**, 883 đoạn và đồ thị gồm 261 khái niệm với 667 quan hệ. Hệ thống tìm đủ bằng chứng cho 62/75 câu hỏi (83%, chưa đạt mốc 90%) và trả lời đạt **87/100 câu** trong bộ kiểm thử.

        **Giới hạn.** Mô hình học từ nhãn tự khai trong khảo sát tại Hoa Kỳ và chưa được kiểm chứng trên người Việt Nam. Điểm hỏi đáp được đo trên chính bộ câu hỏi đã dùng để sửa lỗi, nên có thể thấp hơn với câu hỏi mới. Nội dung y khoa chưa được bác sĩ duyệt. Vì vậy, ứng dụng chỉ gợi ý đi xét nghiệm và không chẩn đoán.
        """),
        introduction(),
        architecture(),
        code("""
        from pathlib import Path
        import os, sys, json, warnings
        warnings.filterwarnings('ignore', message='IProgress not found')
        candidates=[Path.cwd(), *Path.cwd().parents]
        ROOT=next(p for p in candidates if (p/'src/data/profile.py').exists())
        os.chdir(ROOT)
        for folder in ['.ml_deps','.app_deps']:
            if (ROOT/folder).exists(): sys.path.insert(0,str(ROOT/folder))
        if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
        for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
            os.environ[name]='4'
        os.environ['LANGSMITH_TRACING']='false'
        os.environ['HF_HUB_OFFLINE']='1'
        os.environ['TRANSFORMERS_OFFLINE']='1'
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        from IPython.display import display
        from src.data.profile import (CLINICAL12, FEATURE_SCHEMA, MINIMUM_KNOWN, SCHEMA_VERSION,
                                      SCREENING19, validate_profile)
        FEATURES=list(SCREENING19)
        print('Schema:',SCHEMA_VERSION,'· số biến:',len(FEATURES),'· cần tối thiểu:',MINIMUM_KNOWN)
        """),
        markdown("""
        ## 3. Nhánh dự đoán

        Phần này đi từ yêu cầu của bài toán, qua dữ liệu khảo sát, đến mô hình đã chấm trên tập test.

        ### 3.1. Yêu cầu của bài toán

        Nhánh dự đoán trả lời câu hỏi “Tôi có nên đi xét nghiệm không?” bằng một mô hình **phân loại nhị phân**.

        | | Nội dung |
        | --- | --- |
        | **Đầu vào** | Các câu trả lời về sức khỏe do người dùng tự khai. |
        | **Đầu ra** | Điểm sàng lọc từ 0 đến 1. Điểm từ ngưỡng trở lên thì hồ sơ bị gắn cờ, tức là nên đi xét nghiệm. |
        | **Nhãn để học** | Người trả lời từng được thông báo mắc đái tháo đường hay chưa. |

        Để dùng được trong ứng dụng, mô hình cần đáp ứng sáu yêu cầu.

        | Yêu cầu | Vì sao cần | Trình bày ở |
        | --- | --- | --- |
        | **1. Không cần kết quả xét nghiệm** | Người dùng trả lời tại nhà, trước khi đi khám. | Mục 3.3 |
        | **2. Biểu mẫu ngắn** | Quá nhiều câu hỏi khiến người dùng dễ bỏ dở. | Mục 3.6 |
        | **3. Chấp nhận câu trả lời “Chưa rõ”** | Nhiều người không biết mình có cholesterol cao hay không. Hệ thống vẫn tính điểm khi có tuổi, BMI và ít nhất 16 trên 19 câu trả lời. | Mục 3.4, 3.7 và 3.10 |
        | **4. Ưu tiên không bỏ sót** | Bỏ sót làm người bệnh chậm đi xét nghiệm, còn báo nhầm dẫn đến một lần xét nghiệm không cần thiết. Mốc ban đầu là recall 80% và precision 40% tại cùng một ngưỡng. | Mục 3.8 |
        | **5. Đánh giá trên người chưa gặp** | Điểm đo trên chính dữ liệu đã học sẽ cao hơn thực tế. | Mục 3.4 và 3.8 |
        | **6. Dùng học sâu và so sánh với học máy** | Đây là mục tiêu nghiên cứu ở mục 1.4. | Mục 3.7 và 3.9 |

        Mô hình đạt mốc recall nhưng **chưa đạt mốc precision 40%**. Mục 3.8 trình bày kết quả và lý do chọn ngưỡng. Mục 3.11 giải thích vì sao chưa đạt.

        ### 3.2. Dữ liệu BRFSS và nhãn

        BRFSS (*Behavioral Risk Factor Surveillance System*) là khảo sát cắt ngang qua điện thoại ở người trưởng thành từ 18 tuổi tại Hoa Kỳ và các vùng tham gia. Một dòng là một người trả lời. Đề tài dùng ba năm 2021, 2023 và 2025, với cùng quy tắc chuyển câu trả lời `DIABETE4` thành nhãn nhị phân.

        | Giá trị gốc | Cách xử lý |
        | --- | --- |
        | `1` | Nhãn dương: từng được thông báo mắc đái tháo đường. |
        | `3`, `4` | Nhãn âm. Mã 3 là câu trả lời “không”, mã 4 là tiền đái tháo đường hoặc tình trạng ranh giới. |
        | `2`, `7`, `9` hoặc thiếu | Loại khỏi bài toán. Gồm trường hợp chỉ mắc khi mang thai, không biết, từ chối trả lời hoặc thiếu câu trả lời. |

        Ba tệp gốc có 1.228.174 dòng. Sau khi áp dụng quy tắc trên và bỏ một bản ghi trùng, còn lại **1.215.690 hồ sơ**.

        ### 3.3. Các thuộc tính

        #### Các cột trong tệp gốc

        BRFSS là khảo sát chung về sức khỏe, không phải khảo sát riêng về đái tháo đường. Vì vậy tệp gốc có 303 cột ở năm 2021, 350 cột ở năm 2023 và 283 cột ở năm 2025, thuộc nhiều chủ đề khác nhau.

        | Chủ đề | Ví dụ | 2021 | 2023 | 2025 |
        | --- | --- | ---: | ---: | ---: |
        | Quản lý khảo sát | Ngày phỏng vấn, loại điện thoại, trọng số mẫu | 47 | 46 | 45 |
        | Thông tin cá nhân | Giới tính, học vấn, thu nhập, việc làm | 25 | 24 | 22 |
        | Tình trạng sức khỏe và bệnh mạn tính | Huyết áp, cholesterol, bệnh tim, bệnh thận, ung thư | 59 | 54 | 49 |
        | Lối sống | Vận động, hút thuốc, rượu bia | 25 | 38 | 30 |
        | Khám bệnh, tiêm chủng và tầm soát | Lần khám gần nhất, bảo hiểm, vắc xin, tầm soát ung thư | 43 | 46 | 24 |
        | Đái tháo đường và tiền đái tháo đường | Từng được chẩn đoán, tuổi phát hiện bệnh, dùng insulin | 13 | 11 | 11 |
        | Biến CDC tính sẵn | BMI, nhóm tuổi, nhóm hút thuốc | 59 | 70 | 57 |
        | Chuyên đề khác | Trải nghiệm thời thơ ấu, chăm sóc người thân, thông tin về trẻ trong hộ | 32 | 61 | 45 |
        | **Tổng** | | **303** | **350** | **283** |

        #### Vì sao còn 47 thuộc tính

        Mô hình cần những câu hỏi có ở cả ba năm, được hỏi rộng rãi và không làm lộ nhãn. Ba năm có tổng cộng 468 tên cột khác nhau, trong đó **180 cột có ở cả ba năm**. Đề tài bỏ 139 cột trong số này.

        | Lý do bỏ | Số cột | Ví dụ |
        | --- | ---: | --- |
        | Chỉ hỏi ở một số bang hoặc một nhóm người | 55 | Trải nghiệm thời thơ ấu, điều trị ung thư. Ít nhất một năm có dưới một nửa số người trả lời. |
        | Quản lý khảo sát, không nói về sức khỏe | 38 | Ngày phỏng vấn, trọng số mẫu |
        | Trùng hoặc gần trùng với thuộc tính đã giữ | 26 | Nhóm tuổi trùng với tuổi, nhóm BMI trùng với BMI |
        | Có thể là hệ quả của việc đã được chẩn đoán | 8 | Đang dùng thuốc giảm cholesterol, có bác sĩ riêng |
        | Phân nhóm chủng tộc theo xã hội Hoa Kỳ | 7 | Khó áp dụng cho người dùng Việt Nam |
        | Là nhãn, hoặc việc được hỏi phụ thuộc vào nhãn | 4 | Câu hỏi nhãn, dùng insulin, xét nghiệm A1C, khám mắt |
        | Đã thử ở vòng trước trên dữ liệu cũ, gần như không giúp mô hình | 1 | Không đi khám vì chi phí |

        Các câu hỏi phụ thuộc vào nhãn phải bỏ để tránh **rò rỉ nhãn**. Ví dụ, chỉ người đã có đái tháo đường mới được hỏi về insulin, nên chỉ cần thấy có câu trả lời là biết ngay nhãn. Trong các cột không có đủ ba năm còn 16 cột cùng kiểu này, và chúng cũng không được dùng.

        Sau bước này còn 41 cột. Đề tài thêm 6 câu hỏi có ở cả ba năm nhưng CDC đổi tên cột, ví dụ câu hỏi về viêm khớp. Kết quả là **47 thuộc tính đầu vào**. Đây mới là danh sách ứng viên, chưa phải các biến đã chứng minh là hữu ích. Mục 3.6 trình bày bước chọn từ 47 xuống 19. [Danh sách đầy đủ các cột và lý do](../reports/dataset_v3/raw_columns.csv).

        Danh sách ứng viên này có hai giới hạn:

        - **Hai câu hỏi có thể xét thêm.** Dùng thuốc huyết áp và thuốc lá điện tử cũng được hỏi ở cả ba năm, nhưng cách hỏi hoặc mã trả lời thay đổi nên chưa được đưa vào.
        - **Lần khám định kỳ gần nhất vẫn được giữ.** Người đã được chẩn đoán có thể đi khám thường xuyên hơn, nên biến này cũng có thể là một hệ quả của chẩn đoán.

        #### 47 thuộc tính đầu vào

        Mỗi hồ sơ sau xử lý có 51 cột: 47 thuộc tính đầu vào, một cột nhãn và ba cột quản lý (năm khảo sát, số thứ tự dòng, bang). Ba cột quản lý không được đưa vào mô hình.

        | Loại dữ liệu | Đặc điểm | Số thuộc tính | Mô hình dùng | Cách đưa vào mạng nơ-ron |
        | --- | --- | ---: | ---: | --- |
        | Số | Đo hoặc đếm được, ví dụ tuổi, BMI, số ngày | 12 | 4 | Chuẩn hóa |
        | Nhị phân | Chỉ có hai giá trị, thường là có hoặc không | 24 | 10 | One-hot |
        | Thứ bậc | Các mức có thứ tự, ví dụ sức khỏe từ rất tốt đến kém | 5 | 2 | One-hot |
        | Danh mục | Các nhóm không có thứ tự, ví dụ tình trạng việc làm | 6 | 3 | One-hot |
        | **Tổng** | | **47** | **19** | |

        Bảng đầu tiên bên dưới mô tả **19 thuộc tính mô hình đang dùng**. Tất cả đều là câu hỏi mà người dùng tự trả lời được, không cần xét nghiệm. Bảng thứ hai mô tả 28 thuộc tính còn lại, đã được xét nhưng không chọn. Mục 3.6 giải thích cách chọn. Tỷ lệ thiếu tính trên toàn bộ tập train. Các đặc điểm khác chỉ tính trên những người có câu trả lời. Ý nghĩa và mã đã được đối chiếu với tài liệu mã biến của CDC cho cả ba năm.
        """),
        code("""
        from experiments.data_dictionary import describe, dictionary, show
        raw = pd.read_csv(ROOT / 'reports/dataset_v3/raw_columns.csv', keep_default_na=False)
        in_all = raw[raw.y2021 & raw.y2023 & raw.y2025]
        excluded = in_all[in_all.attribute.eq('')].reason_excluded.value_counts()
        assert (len(raw), len(in_all), excluded.sum(), raw[raw.attribute.ne('')].attribute.nunique()) == (468, 180, 139, 47)
        print('Số cột có ở cả ba năm nhưng không dùng, theo lý do')
        display(excluded.rename_axis('Lý do').reset_index(name='Số cột'))

        records = pd.read_csv(ROOT / 'data/processed/brfss_v3/train.csv')
        attributes = dictionary()
        assert set(attributes.index) == set(records.columns) - {'survey_year', 'source_row', 'state', 'target'}
        counts = attributes.groupby('kind').used.agg(['size', 'sum'])
        assert counts.to_dict('index') == {'Số': {'size': 12, 'sum': 4}, 'Nhị phân': {'size': 24, 'sum': 10},
                                           'Thứ bậc': {'size': 5, 'sum': 2}, 'Danh mục': {'size': 6, 'sum': 3}}
        print('19 thuộc tính mô hình đang dùng')
        display(show(describe(records)))
        print('28 thuộc tính đã xét nhưng không chọn')
        display(show(describe(records, used=False)))
        print('Ba hồ sơ đầu tiên của tập train, mỗi cột là một người')
        display(records.loc[:2, [*FEATURES, 'target']].T)
        del records
        """),
        markdown("""
        ### 3.4. Làm sạch và chia tập

        Phần này gồm hai việc. Làm sạch quyết định **hồ sơ và giá trị nào hợp lệ**. Chia tập quyết định **hồ sơ nào dùng để học, hồ sơ nào dùng để đánh giá**.

        #### a) Làm sạch dữ liệu

        **Bước 1. Lọc hồ sơ.** Chỉ giữ người có câu trả lời rõ ràng cho câu hỏi về đái tháo đường, vì những người còn lại không có nhãn.

        | | Số hồ sơ |
        | --- | ---: |
        | Tổng ba tệp gốc | 1.228.174 |
        | Bỏ: chỉ mắc khi mang thai | −9.732 |
        | Bỏ: trả lời “không biết” | −1.876 |
        | Bỏ: từ chối trả lời | −861 |
        | Bỏ: để trống | −14 |
        | Bỏ: bản ghi trùng hoàn toàn với một bản ghi khác cùng năm | −1 |
        | **Còn lại** | **1.215.690** |

        **Bước 2. Đổi mã khảo sát thành giá trị thật.** Tệp gốc lưu câu trả lời bằng mã số. Nếu giữ nguyên, mô hình sẽ hiểu sai. Ví dụ, mã 88 nghĩa là “không có ngày nào”, nhưng mô hình sẽ đọc thành 88 ngày.

        | Thuộc tính | Mã gốc | Ý nghĩa | Sau khi đổi |
        | --- | --- | --- | --- |
        | Số ngày sức khỏe tinh thần kém | `88` | Không có ngày nào | 0 |
        | Số ngày uống rượu bia | `103` | 3 ngày mỗi tuần | 12,9 ngày trong 30 ngày |
        | Số ngày uống rượu bia | `210` | 10 ngày trong 30 ngày qua | 10 |
        | Số ngày uống rượu bia | `888` | Không uống | 0 |
        | BMI | `2750` | Lưu kèm hai chữ số thập phân | 27,5 |
        | Câu hỏi có/không | `7`, `9` | Không biết, từ chối trả lời | Thiếu |

        Riêng mã 88 xuất hiện ở khoảng 60% số hồ sơ. Mỗi câu chỉ giữ các mã mà tài liệu CDC ghi là câu trả lời, mọi mã khác thành giá trị thiếu. Tuổi không bị thiếu vì CDC đã ước tính sẵn cho người không trả lời, và gộp mọi người từ 80 tuổi trở lên thành 80.

        **Bước 3. Giữ lại hồ sơ thiếu câu trả lời.** Khoảng 28,7% số hồ sơ thiếu ít nhất một trong 19 thuộc tính. Nếu xóa hết, đề tài mất hơn 348.000 hồ sơ. Người dùng thật cũng có thể bỏ trống vài câu, nên mô hình cần học cách xử lý trường hợp này.

        Giá trị thiếu **chưa được điền ở bước này**. Việc điền nằm trong bước huấn luyện (mục 3.7), sau khi đã chia tập, và giá trị điền chỉ được tính từ tập train. Nhờ vậy thông tin của tập test không lọt vào mô hình.
        """),
        code("""
        DATA = ROOT / 'data/processed/brfss_v3'
        META = ['survey_year', 'source_row', 'state', 'target']
        splits = {name: pd.read_csv(DATA / f'{name}.csv', usecols=[*META, *FEATURES])
                  for name in ['train', 'validation', 'test']}
        train, validation, test = splits.values()
        dataset = pd.concat([frame.assign(split=name) for name, frame in splits.items()], ignore_index=True)

        built = json.loads((ROOT / 'reports/dataset_v3/build.json').read_text(encoding='utf-8'))
        answers = pd.DataFrame(built['diabetes_answers']).sum(axis=1)
        assert answers.sum() - answers[['2', '7', '9', 'blank']].sum() - built['duplicate_interviews_removed'] == len(dataset)
        assert dataset.target.isin([0, 1]).all()

        any_missing = dataset[FEATURES].isna().any(axis=1)
        print(f'Hồ sơ thiếu ít nhất một thuộc tính: {any_missing.sum():,} ({100 * any_missing.mean():.1f}%)')
        missing_pct = (100 * dataset[FEATURES].isna().mean()).sort_values()
        fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
        bars = ax.barh(missing_pct.index, missing_pct, color='#27628d')
        ax.bar_label(bars, [f'{value:.1f}'.replace('.', ',') for value in missing_pct], padding=3)
        ax.set(title='Tỷ lệ thiếu của 19 thuộc tính sau khi làm sạch', xlabel='Tỷ lệ thiếu (%)')
        ax.spines[['top', 'right']].set_visible(False)
        plt.show()
        """),
        markdown("""
        #### b) Chia tập

        **Cách chia.** 1.215.690 hồ sơ được chia ngẫu nhiên theo tỷ lệ 70/15/15. Mỗi hồ sơ chỉ nằm ở một tập.

        | Tập | Tỷ lệ | Số hồ sơ | Dùng để |
        | --- | ---: | ---: | --- |
        | Train | 70% | 850.996 | Chọn biến và huấn luyện mô hình. |
        | Validation | 15% | 182.344 | Chọn thời điểm dừng huấn luyện, hiệu chỉnh điểm, chọn ngưỡng và chọn mô hình. |
        | Test | 15% | 182.350 | Báo cáo kết quả cuối. Mức recall mục tiêu được đổi một lần sau khi đã xem test (mục 3.8). |

        **Giữ ba tập giống nhau.** Nếu chia ngẫu nhiên hoàn toàn, một bang nhỏ có thể bị lệch về một tập. Vì vậy hồ sơ được xếp thành nhóm theo **năm khảo sát, bang và nhãn**, rồi chia 70/15/15 trong từng nhóm. Cả 54 bang và vùng lãnh thổ đều có mặt ở cả ba tập, và tỷ lệ nhãn dương đều khoảng 13,9%.

        **Giới hạn của cách chia.**

        - Kết quả test cho biết mô hình dự đoán thế nào với **người mới ở các bang đã có trong dữ liệu**. Mục 3.9 nêu thêm kết quả của thí nghiệm trước, trong đó test gồm các bang chưa từng xuất hiện khi huấn luyện.
        - BRFSS là dữ liệu ẩn danh, nên không thể kiểm tra liệu một người có được phỏng vấn ở hai năm khác nhau hay không.

        Ô dưới kiểm tra ba tập không trùng hồ sơ và so sánh thành phần của chúng. Các tỷ lệ tính trên số hồ sơ, chưa áp dụng trọng số khảo sát.
        """),
        code("""
        assert not dataset.duplicated(['survey_year', 'source_row']).any()   # không hồ sơ nào nằm ở hai tập

        by_split = dataset.groupby('split').agg(
            rows=('target', 'size'), positive=('target', 'sum'), states=('state', 'nunique'))
        by_split['positive_pct'] = 100 * by_split.positive / by_split.rows
        display(by_split.reindex(splits).round(2))

        by_year = dataset.groupby(['split', 'survey_year']).target.agg(rows='size', positive='sum')
        by_year['positive_pct'] = 100 * by_year.positive / by_year.rows
        display(by_year.reindex(splits, level='split').round(2))

        cells = dataset.groupby(['survey_year', 'state', 'target']).split.value_counts(normalize=True).unstack()
        print(f'Tỷ lệ mỗi tập trong {len(cells)} nhóm năm × bang × nhãn (%)')
        display((100 * cells[list(splits)]).agg(['min', 'max']).round(1))

        age_group = pd.cut(dataset._AGE80, [17, 44, 64, 80], labels=['18–44', '45–64', '65+'])
        by_age = (100 * dataset.groupby([age_group, 'split'], observed=True).target.mean()).unstack()
        display(by_age[list(splits)].round(2))
        fig, ax = plt.subplots(figsize=(8, 3.8), layout='constrained')
        by_age[list(splits)].plot.bar(ax=ax, color=['#27628d', '#00806b', '#a4511f'], rot=0, width=.7, edgecolor='white')
        ax.set(title='Tỷ lệ nhãn dương theo nhóm tuổi ở ba tập', xlabel='Nhóm tuổi', ylabel='Tỷ lệ (%)')
        ax.legend(title='Tập dữ liệu')
        ax.spines[['top', 'right']].set_visible(False)
        plt.show()
        """),
        markdown("""
        ### 3.5. Đặc điểm dữ liệu

        - **Phân bố nhãn.** Tỷ lệ dương ở cả ba tập đều khoảng **13,9%**. Vì nhãn dương là thiểu số, báo cáo dùng recall và precision thay cho độ chính xác chung. Một mô hình luôn trả lời “không” cũng đúng khoảng 86% số hồ sơ.
        - **Dữ liệu thiếu.** Câu hỏi về cholesterol cao (`TOLDHI3`) thiếu nhiều nhất, khoảng **13%**, một phần vì chỉ hỏi người từng đo cholesterol. Tiếp theo là BMI, gần **10%**, và số ngày uống rượu bia, khoảng **7%**.
        - **Phân bố lệch.** Nhiều thuộc tính dồn về một giá trị. Ít nhất một nửa số người không có ngày nào sức khỏe tinh thần kém, và chỉ 4,7% từng được thông báo bệnh thận.
        - **Khác biệt theo tuổi.** Trong train, tỷ lệ nhãn dương là **3,47%** ở nhóm 18–44 và **21,14%** ở nhóm từ 65 tuổi. Nhóm trẻ có ít người bệnh nên khó nhận diện hơn, vì vậy mục 3.8 báo cáo riêng kết quả của nhóm này.
        - **Phạm vi diễn giải.** Nhãn là tự khai. Người có bệnh nhưng chưa đi khám sẽ mang nhãn âm. [Tài liệu dữ liệu](../docs/dataset_card.md).
        """),
        markdown("""
        ### 3.6. Chọn biến đầu vào

        Điểm xuất phát là 12 biến lâm sàng của phiên bản đầu. Từ 35 biến ứng viên còn lại, mỗi bước thêm một biến làm tăng AP nhiều nhất trong kiểm định chéo 3 fold. AP (average precision) tóm tắt đường precision–recall trên mọi ngưỡng, càng cao càng tốt. Quá trình dừng khi mức tăng nhỏ hơn 0,0005. Toàn bộ bước này chỉ dùng tập train và một mô hình cây (HistGradientBoosting) vì mô hình này huấn luyện nhanh.

        #### Vì sao dừng ở 19 biến

        - **Kết quả tăng rồi chững lại.** Thêm 7 biến làm AP tăng từ **0,4207** lên **0,4374**, tức tăng 3,97% so với bộ 12 biến. Riêng **số ngày uống rượu bia** đóng góp 2,69%. Sáu biến sau, mỗi biến chỉ thêm từ 0,16% đến 0,29%.
        - **Biến thứ 20 không đạt ngưỡng.** Ứng viên tốt nhất còn lại là tiền sử ung thư khác, chỉ làm AP tăng 0,00045, thấp hơn ngưỡng 0,0005 (khoảng 0,12%). Cả 28 biến không được chọn đều dưới ngưỡng ở lần đo gần nhất của chúng.
        - **Dùng cả 47 biến không lợi thêm nhiều.** AP đạt 0,4406. Bộ 19 biến đã giữ được **84%** mức tăng này, mà người dùng trả lời ít hơn 28 câu.

        Một biến không được chọn chưa chắc là vô ích. Ví dụ, thu nhập làm AP tăng 0,0017 nếu là biến đầu tiên được thêm vào bộ 12 biến. Khi đã có đủ 19 biến, mức tăng của nó gần bằng 0, vì phần lớn thông tin đã có trong các biến khác.

        Ngưỡng 0,0005 do đề tài tự đặt để cân bằng giữa kết quả và độ dài biểu mẫu. Nếu đặt ngưỡng khác, số biến có thể khác 19.
        """),
        code("""
        STUDY = ROOT / 'reports/dataset_v3'
        path = pd.read_csv(STUDY / 'selection_path.csv')
        chosen = json.loads((STUDY / 'selected.json').read_text(encoding='utf-8'))
        assert chosen['columns'] == FEATURES
        extra = {'(clinical12)': '12 biến ban đầu', 'OTHER_CANCER': attributes.meaning['OTHER_CANCER']}
        path['meaning'] = [extra.get(name) or FEATURE_SCHEMA[name]['label'] for name in path.added]
        start, every = path.cv_ap[0], chosen['all_inputs_cv_ap']
        path['gain_percent'] = 100 * path.gain / start
        path['total_percent'] = 100 * (path.cv_ap / start - 1)
        display(path[['inputs', 'added', 'meaning', 'cv_ap', 'gain', 'gain_percent', 'total_percent', 'kept']]
                .round({'cv_ap': 4, 'gain': 5, 'gain_percent': 2, 'total_percent': 2}))
        print('AP khi dùng cả', chosen['all_inputs'], 'biến:', round(chosen['all_inputs_cv_ap'], 4))

        short = {'BLIND': 'Khó nhìn', 'EMPLOY1': 'Việc làm', 'CHCCOPD3': 'COPD', 'HAVARTH': 'Viêm khớp',
                 '_SMOKER3': 'Hút thuốc', 'CVDCRHD4': 'Bệnh mạch vành', 'OTHER_CANCER': 'Ung thư khác'}
        blue, gray, ink = '#27628d', '#a3a9b0', '#333333'
        vi = lambda value: f'{value:.2f}'.replace('.', ',')
        kept, last = path[path.kept], path.iloc[-1]
        fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')

        left.axhline(100 * (every / start - 1), ls='--', lw=1.2, color=gray)
        left.text(12, 100 * (every / start - 1) + .08, f'Cả 47 biến: +{vi(100 * (every / start - 1))}%', color=ink)
        left.plot(kept.inputs, kept.total_percent, 'o-', lw=2, ms=8, color=blue)
        left.plot([kept.inputs.iloc[-1], last.inputs], [kept.total_percent.iloc[-1], last.total_percent], ':', lw=2, color=gray)
        left.plot(last.inputs, last.total_percent, 'o', ms=8, mfc='white', mec=gray, mew=2)
        left.annotate('Rượu bia: +2,69%', (13, kept.total_percent.iloc[1]), (13.4, 2.2), color=ink)
        left.annotate(f'19 biến: +{vi(kept.total_percent.iloc[-1])}%', (19, kept.total_percent.iloc[-1]), (17.6, 3.3), color=ink)
        left.set(title='AP tăng so với bộ 12 biến', xlabel='Số biến đầu vào', ylabel='Mức tăng (%)',
                 xticks=path.inputs, ylim=(-.15, 5.2))

        rest = path.iloc[2:]
        y = np.arange(len(rest))
        right.barh(y, rest.gain_percent, height=.6, color=np.where(rest.kept, blue, gray))
        limit = 100 * chosen['rule']['stop_when_best_gain_below'] / start
        right.axvline(limit, ls='--', lw=1.2, color=ink)
        right.text(limit + .003, -.62, f'Ngưỡng dừng {vi(limit)}%', color=ink, va='center')
        for row, value, ok in zip(y, rest.gain_percent, rest.kept):
            right.text(max(value, 0 if ok else limit) + .005, row, vi(value) + ('' if ok else '  (không thêm)'), va='center', color=ink)
        right.set_yticks(y, [f'{n}. {short[name]}' for n, name in zip(rest.inputs, rest.added)])
        right.set(title='Mức tăng khi thêm từng biến, từ biến thứ 14', xlabel='Mức tăng AP (% so với bộ 12 biến)',
                  xlim=(0, .34), ylim=(len(rest) - .4, -1))
        for ax in (left, right):
            ax.spines[['top', 'right']].set_visible(False)
        plt.show()
        """),
        markdown("""
        ### 3.7. Huấn luyện mạng nơ-ron

        Mô hình của bản demo là mạng nơ-ron nhiều lớp (MLP) viết bằng PyTorch.

        | Thành phần | Cấu hình |
        | --- | --- |
        | Tiền xử lý | Biến số: điền trung vị, thêm cột đánh dấu thiếu, chuẩn hóa. Biến phân loại: mã hóa one-hot, “thiếu” là một giá trị riêng. |
        | Kiến trúc | Hai lớp ẩn 128 và 64 nút, hàm kích hoạt ReLU, dropout 0,2, một nút đầu ra. |
        | Hàm mất mát | Binary cross-entropy có trọng số cân bằng hai lớp. Người dưới 45 tuổi có nhãn dương được nhân thêm 1,5. |
        | Tối ưu | AdamW, tốc độ học 0,001, batch 4.096. |
        | Dừng sớm | Dừng khi AP validation không tăng trong 10 epoch. Epoch tốt nhất là **27** trên 37 epoch đã chạy. |
        | Hiệu chỉnh điểm | Hồi quy sigmoid trên validation, để điểm gần với tỷ lệ nhãn dương thực tế. |
        | Ngưỡng gắn cờ | **0,4679**, là ngưỡng có precision cao nhất với recall ít nhất 85% trên validation. Mục 3.8 giải thích vì sao dùng 85% thay cho mốc 80% ban đầu. |

        Huấn luyện mất khoảng 1,8 phút trên CPU. Ô dưới tải gói mô hình đã lưu, in kiến trúc và vẽ quá trình học. Gói đã được chấm lại trên toàn bộ tập test, và mọi cờ đều trùng với kết quả lúc nghiên cứu. [Tài liệu mô hình](../docs/model_card.md).
        """),
        code("""
        import inspect
        from experiments.study_v3 import fit_mlp
        from src.prediction.registry import load_registered_predictor
        print(inspect.getsource(fit_mlp))
        predictor = load_registered_predictor(ROOT / 'models/screening19/registry.json')
        PACKAGE = ROOT / 'models/screening19/mlp_v1'
        manifest = json.loads((PACKAGE / 'manifest.json').read_text(encoding='utf-8'))
        display({key: manifest[key] for key in ['model_id', 'family', 'architecture', 'best_epoch',
                                                'threshold', 'threshold_rule', 'calibration', 'status']})
        print(predictor.model.model)
        print('Số tham số:', sum(p.numel() for p in predictor.model.model.parameters()))
        display(json.loads((PACKAGE / 'verification.json').read_text(encoding='utf-8')))

        history = pd.DataFrame(json.loads((PACKAGE / 'training_history.json').read_text(encoding='utf-8')))
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout='constrained')
        axes[0].plot(history.epoch, history.train_loss, color='#27628d')
        axes[0].set(title='Hàm mất mát trên train', xlabel='Epoch', ylabel='Loss')
        axes[1].plot(history.epoch, history.validation_ap, color='#00806b')
        axes[1].axvline(manifest['best_epoch'], ls='--', color='#a4511f', label=f"Epoch {manifest['best_epoch']}")
        axes[1].set(title='AP trên validation', xlabel='Epoch', ylabel='AP')
        axes[1].legend()
        plt.show()
        """),
        markdown("""
        ### 3.8. Kết quả trên tập test

        Recall là tỷ lệ người có nhãn bệnh được gắn cờ. Precision là tỷ lệ người bị gắn cờ có nhãn bệnh. AUC đo khả năng xếp người có nhãn bệnh cao hơn người không có. Brier đo sai số của điểm đã hiệu chỉnh, càng thấp càng tốt.

        | | Mô hình gắn cờ | Mô hình không gắn cờ |
        | --- | ---: | ---: |
        | Có nhãn bệnh (25.384) | 21.563 | 3.821 bị bỏ sót |
        | Không có nhãn bệnh (156.966) | 53.282 báo nhầm | 103.684 |

        | Chỉ số | Kết quả | Khoảng tin cậy 95% |
        | --- | ---: | ---: |
        | Recall | 84,95% | 84,48–85,35% |
        | Precision | 28,81% | 28,54–29,14% |
        | AP | 0,4377 | 0,4309–0,4436 |
        | AUC | 0,8340 | |

        **Cách đọc.** Mô hình không gắn cờ 107.505 người, trong đó 96,4% đúng là không có nhãn bệnh. Đổi lại, cứ 10 người bị gắn cờ thì khoảng 7 người là báo nhầm. Điều này chấp nhận được ở bước sàng lọc ban đầu, vì bước tiếp theo là xét nghiệm.

        **Nhóm 18–44 tuổi.** Recall chỉ đạt **54,59%**. Mô hình bỏ sót gần một nửa số người trẻ có nhãn bệnh, nên kết quả “không gắn cờ” ở nhóm này kém tin cậy hơn.

        **Chọn mức recall 85%.** Bảng trong kết quả bên dưới so sánh bốn mức recall. Nâng mục tiêu từ 80% lên 85% giảm số người bị bỏ sót từ 5.045 xuống 3.821, nhưng tăng số báo nhầm thêm khoảng 8.500. Mục tiêu ban đầu của đề tài là recall 80% và precision 40%. Ở mức recall 80%, precision đạt 31,23%, nên **mục tiêu precision chưa đạt** (giải thích ở mục 3.11). Quyết định chuyển sang 85% được đưa ra sau khi đã xem kết quả test ở mức 80%.
        """),
        code("""
        from sklearn.calibration import calibration_curve
        from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
        from src.data.protocol import select_threshold

        scores = {name: predictor.model.predict_proba(splits[name][FEATURES])[:, 1] for name in ['validation', 'test']}
        saved = pd.read_csv(STUDY / 'mlp_test_predictions.csv')
        assert (saved.label.to_numpy() == test.target.to_numpy()).all()
        assert np.allclose(saved.score, scores['test'], atol=1e-12)

        def rates(label, flagged):
            hit = int((flagged & (label == 1)).sum())
            return {'recall_pct': 100 * hit / label.sum(), 'precision_pct': 100 * hit / flagged.sum(),
                    'missed': int(label.sum() - hit), 'false_alarms': int(flagged.sum() - hit)}

        label, score = test.target.to_numpy(), scores['test']
        rows = []
        for target in [.80, .85, .90, .95]:
            threshold = select_threshold(validation.target.to_numpy(), scores['validation'], min_recall=target)
            rows.append({'recall_target': target, 'threshold': threshold, **rates(label, score >= threshold)})
        display(pd.DataFrame(rows).round(4))
        assert abs(rows[1]['threshold'] - predictor.manifest.threshold) < 1e-12
        rows_by_recall = {row['recall_target']: row for row in rows}

        flagged = score >= predictor.manifest.threshold
        groups = {'Toàn bộ test': np.ones(len(test), bool), '18–44': test._AGE80.le(44).to_numpy(),
                  '45–64': test._AGE80.between(45, 64).to_numpy(), '65+': test._AGE80.ge(65).to_numpy(),
                  'Đủ điều kiện biểu mẫu': (test[FEATURES].notna().sum(axis=1).ge(MINIMUM_KNOWN)
                                            & test.BMI.notna()).to_numpy()}
        display(pd.DataFrame([{'group': name, 'rows': int(mask.sum()), **rates(label[mask], flagged[mask]),
                               'ap': average_precision_score(label[mask], score[mask]),
                               'auc': roc_auc_score(label[mask], score[mask])}
                              for name, mask in groups.items()]).round(4))

        precision, recall, _ = precision_recall_curve(label, score)
        observed, predicted = calibration_curve(label, saved.probability, n_bins=10, strategy='quantile')
        point = rates(label, flagged)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
        axes[0].plot(recall, precision, color='#27628d', label='MLP 19 biến')
        axes[0].axhline(label.mean(), ls='--', color='gray', label='Tỷ lệ nhãn dương')
        axes[0].scatter([point['recall_pct'] / 100], [point['precision_pct'] / 100], color='#a4511f', zorder=3,
                        label='Ngưỡng đã khóa')
        axes[0].set(title='Đường precision–recall trên test', xlabel='Recall', ylabel='Precision')
        axes[0].legend()
        axes[1].plot([0, 1], [0, 1], '--', color='gray')
        axes[1].plot(predicted, observed, 'o-', color='#00806b')
        axes[1].set(title='Điểm hiệu chỉnh so với tỷ lệ thực tế', xlabel='Điểm hiệu chỉnh trung bình',
                    ylabel='Tỷ lệ nhãn dương')
        plt.show()
        print('Brier:', round(float(np.mean((saved.probability - label) ** 2)), 4),
              '· Brier khi luôn đoán tỷ lệ chung:', round(float(label.mean() * (1 - label.mean())), 4))
        """),
        markdown("""
        Trong 182.350 hồ sơ test, **89,7%** có đủ tuổi, BMI và ít nhất 16 câu trả lời để biểu mẫu tính điểm. Trên nhóm này, recall đạt 85,05% và precision đạt 29,00%.
        """),
        markdown("""
        ### 3.9. So sánh mô hình

        Phần này trả lời ba câu hỏi, rồi dùng câu trả lời để chọn mô hình cho bản demo.

        | Câu hỏi | Trả lời ngắn |
        | --- | --- |
        | a) Thêm 7 biến mới có ích không? | Có. Báo nhầm ít hơn mà không bỏ sót nhiều hơn đáng kể. |
        | b) Học sâu có tốt hơn học máy không? | Không. Ba mô hình gần ngang nhau, CatBoost nhỉnh hơn một chút. |
        | c) Mô hình có giữ được kết quả ở bang khác không? | Chưa chắc. Mô hình 19 biến chưa được đo. Ở thí nghiệm trước, recall thay đổi theo nhóm bang. |

        Phần a) và b) dùng cùng dữ liệu huấn luyện và cùng 182.350 hồ sơ test. Ngưỡng của mỗi mô hình được chọn trên validation với mục tiêu recall 85%. Recall gần bằng nhau nên có thể so trực tiếp precision và số báo nhầm. AP cho biết chất lượng trên mọi ngưỡng, càng cao càng tốt (mục 3.6).

        #### a) Thêm 7 biến mới có ích không?

        Hai mô hình dưới đây cùng là MLP, chỉ khác số biến đầu vào.

        | | MLP 12 biến | MLP 19 biến |
        | --- | ---: | ---: |
        | AP | 0,4215 | **0,4377** |
        | Recall | 85,09% | 84,95% |
        | Precision | 27,87% | **28,81%** |
        | Số báo nhầm | 55.899 | **53.282** |
        | Số bỏ sót | 3.785 | 3.821 |

        **Trả lời: có.** Bộ 19 biến bớt khoảng 2.600 người bị báo nhầm, trong khi bỏ sót thêm 36 người. Mức tăng AP có khoảng tin cậy 95% là 0,0139 đến 0,0186, nên khó là do ngẫu nhiên.

        #### b) Học sâu có tốt hơn học máy không?

        Ba mô hình dưới đây dùng cùng 19 biến.

        - **MLP** là mạng nơ-ron nhiều lớp, thuộc nhóm học sâu.
        - **FT-Transformer** là mạng Transformer dành cho dữ liệu dạng bảng, cũng thuộc nhóm học sâu.
        - **CatBoost** kết hợp nhiều cây quyết định, đại diện cho học máy.

        | | MLP | FT-Transformer | CatBoost |
        | --- | ---: | ---: | ---: |
        | AP | 0,4377 | 0,4395 | **0,4418** |
        | Recall | 84,95% | 84,95% | 85,31% |
        | Precision | 28,81% | 28,89% | 28,78% |
        | Số báo nhầm | 53.282 | 53.069 | 53.599 |
        | Số bỏ sót | 3.821 | 3.821 | 3.728 |
        | Recall nhóm 18–44 | 54,59% | 54,16% | **57,42%** |

        **Trả lời: không, với ba cấu hình đã thử.** Precision của ba mô hình gần như bằng nhau. CatBoost có AP cao nhất, hơn MLP từ 0,0030 đến 0,0053 (khoảng tin cậy 95%), và nhận ra nhiều người trẻ có nhãn bệnh hơn. Khoảng cách này nhỏ hơn nhiều so với lợi ích của 7 biến mới ở phần a).

        Một phần lợi thế của CatBoost có thể đến từ việc 19 biến được chọn bằng một mô hình cây (mục 3.6). FT-Transformer chưa được dò tham số nên có thể còn cải thiện.

        #### c) Mô hình có giữ được kết quả ở bang khác không?

        Trong phần a) và b), các bang trong test đều đã có trong train. Để biết mô hình hoạt động thế nào ở nơi mới, cần xem một thí nghiệm trước của đề tài. Thí nghiệm đó dùng CatBoost với 12 biến, mục tiêu recall 80%, và giữ riêng 14 bang không đưa vào train.

        | Nhóm bang không có trong train | Recall | Precision |
        | --- | ---: | ---: |
        | 7 bang validation | 80,37% | 31,46% |
        | 7 bang test | **77,23%** | 29,26% |

        **Trả lời: chưa chắc.** Cùng một mô hình và một ngưỡng, kết quả thay đổi theo địa phương và recall ở 7 bang test không đạt mục tiêu. MLP trong thí nghiệm đó cũng có chênh lệch tương tự, 79,86% và 76,92%.

        Tuy vậy, khi kiểm định chéo trên năm nhóm bang chưa gặp, recall gộp vẫn đạt khoảng 80% (bảng cuối trong phần kết quả bên dưới). Mô hình có thể giữ được mức trung bình, nhưng không chắc đạt ở từng nơi.

        Mô hình MLP 19 biến chưa được đo theo cách này. [Báo cáo thực nghiệm](../reports/experimental_report.md).

        #### d) Chọn mô hình cho bản demo

        Đề tài chọn **MLP 19 biến**. Lựa chọn này dựa trên yêu cầu của đề tài và kết quả validation, không dựa trên test.

        1. **Chọn 19 biến** vì AP validation tăng từ 0,4269 lên 0,4449.
        2. **Chọn học sâu** vì đây là yêu cầu của đề tài (mục 3.1), không phải vì học sâu chính xác hơn. CatBoost vẫn có AP validation cao nhất (0,4466).
        3. **Chọn MLP thay vì FT-Transformer** vì hai mô hình ngang nhau trên validation (AP 0,4449 và 0,4446), nhưng MLP huấn luyện mất khoảng 1,8 phút, còn FT-Transformer mất khoảng 90 phút.

        Cái giá của lựa chọn này nhỏ: so với CatBoost trên test, MLP bỏ sót thêm 93 người trong 25.384 người có nhãn bệnh, nhưng báo nhầm ít hơn 317 người. Nếu chỉ xét AP và khả năng nhận ra người trẻ thì CatBoost là lựa chọn tốt hơn.
        """),
        code("""
        shown = ['model', 'n', 'ap', 'auc', 'recall', 'precision', 'f2', 'specificity', 'brier', 'young_recall', 'young_precision']
        results_table = {name: pd.read_csv(STUDY / f'{name}_results.csv') for name in ['validation', 'test']}
        ill, well = int(label.sum()), int((1 - label).sum())
        for name, table in results_table.items():
            print(name)
            display(table[shown].round(4))
        counts = results_table['test'][['model', 'n']].copy()
        found = (results_table['test'].recall * ill).round()
        counts['missed'] = (ill - found).astype(int)
        counts['false_alarms'] = ((results_table['test'].flagged_share * len(test)).round() - found).astype(int)
        print('Số người bỏ sót và báo nhầm trên test')
        display(counts)
        row = results_table['test'].query("model == 'mlp' and n == 19").iloc[0]
        assert abs(100 * row.recall - point['recall_pct']) < 1e-9 and abs(100 * row.precision - point['precision_pct']) < 1e-9

        parts = pd.read_csv(STUDY / 'test_by_part.csv')
        print('MLP 19 biến theo năm khảo sát')
        display(parts[parts.model.eq('mlp')][['part', 'rows', 'ap', 'auc', 'recall', 'precision', 'young_recall']].round(4))

        ranges = json.loads((STUDY / 'test_intervals.json').read_text(encoding='utf-8'))
        compared = [('mlp_clinical12', 'mlp', 12, 'MLP, 12 biến', '#a3a9b0'), ('mlp_chosen', 'mlp', 19, 'MLP, 19 biến', '#27628d'),
                    ('ft_chosen', 'ft', 19, 'FT-Transformer, 19 biến', '#00806b'), ('catboost_chosen', 'catboost', 19, 'CatBoost, 19 biến', '#a4511f')]
        fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 3.8), layout='constrained')
        for y, (key, family, n, title, color) in enumerate(compared):
            value = results_table['test'].query('model == @family and n == @n').ap.iloc[0]
            low, high = ranges[key]['ap']['ci95']
            left.plot([low, high], [y, y], color=color, lw=2)
            left.plot(value, y, 'o', ms=9, color=color)
            left.text(high + .0008, y, f'{value:.4f}'.replace('.', ','), va='center', color='#333333')
        left.set_yticks(range(len(compared)), [item[3] for item in compared])
        left.set(title='AP trên test và khoảng tin cậy 95%', xlabel='AP', xlim=(.41, .455), ylim=(3.6, -.6))
        for key, family, n, title, color in compared[1:]:
            table = pd.read_csv(STUDY / f'{family}_test_predictions.csv', usecols=['label', 'score'])
            p, r, _ = precision_recall_curve(table.label, table.score)
            right.plot(100 * r[:-1], 100 * p[:-1], color=color, label=title, lw=1.4)
        right.set(title='Ba đường precision–recall gần như trùng nhau', xlabel='Recall (%)', ylabel='Precision (%)', xlim=(0, 100), ylim=(10, 90))
        right.legend(frameon=False)
        for ax in (left, right):
            ax.spines[['top', 'right']].set_visible(False)
        plt.show()

        earlier = json.loads((ROOT / 'reports/clinical12_nested_v1/evaluation.json').read_text(encoding='utf-8'))
        print('Thí nghiệm trước: 12 biến, kiểm định chéo trên các bang chưa gặp, mục tiêu recall 80%')
        display(pd.DataFrame([{'family': family, **{key: value['all_records'][key] for key in ['recall', 'precision', 'ap', 'brier']}}
                              for family, value in earlier['outer'].items()]).round(4))
        """),
        markdown("""
        ### 3.10. Minh họa đầu ra

        Các hồ sơ trong phần này là dữ liệu mô phỏng. Kết quả gồm hai điểm với hai mục đích khác nhau.

        - `model_score` là điểm gốc của mạng nơ-ron. Hệ thống so điểm này với ngưỡng **0,4679** để gắn cờ.
        - `calibrated_score` là điểm đã hiệu chỉnh, gần với tỷ lệ nhãn dương thực tế của những người có điểm tương tự.

        Bảng cuối kiểm tra ba trường hợp. Hồ sơ đầy đủ và hồ sơ có hai câu “chưa rõ” vẫn được tính điểm. Hồ sơ chỉ có tuổi và BMI phải bổ sung thông tin.
        """),
        code("""
        demo = json.loads((ROOT / 'examples/demo_profiles.json').read_text(encoding='utf-8'))
        example = demo['profiles'][0]['profile']
        result = predictor.predict(example)
        assert result.flagged == (result.model_score >= result.threshold)
        display(pd.DataFrame([{'question': FEATURE_SCHEMA[name]['label'],
                               'answer': FEATURE_SCHEMA[name].get('choices', {}).get(int(value), f'{value:g}')}
                              for name, value in example.items()]))
        display(result.model_dump())
        rows = []
        for name, profile in [('đầy đủ', example),
                              ('hai câu chưa rõ', {**example, 'TOLDHI3': None, 'CHCKDNY2': None}),
                              ('chỉ có tuổi và BMI', {'_AGE80': 52, 'BMI': 29.4})]:
            checked = validate_profile(profile)
            rows.append({'case': name, 'known': checked.known_count, 'ready': checked.ready,
                         'score': predictor.predict(profile).model_score if checked.ready else None,
                         'reasons': list(checked.reasons)})
        display(pd.DataFrame(rows))
        """),
        markdown("""
        ### 3.11. Kết luận và hướng cải thiện

        #### a) Kết quả so với yêu cầu

        Bảng dưới đối chiếu kết quả với sáu yêu cầu ở mục 3.1.

        | Yêu cầu | Đánh giá | Kết quả |
        | --- | --- | --- |
        | 1. Không cần kết quả xét nghiệm | Đạt | Cả 19 câu hỏi đều do người dùng tự trả lời. |
        | 2. Biểu mẫu ngắn | Đạt | Dùng 19 thay vì 47 thuộc tính, vẫn giữ 84% mức tăng AP. |
        | 3. Chấp nhận “Chưa rõ” | Đạt | Vẫn tính điểm khi có tuổi, BMI và ít nhất 16 câu trả lời. 89,7% hồ sơ test đủ điều kiện này. |
        | 4. Ưu tiên không bỏ sót | **Đạt một phần** | Recall 84,95%, vượt mốc 80%. Precision 28,81%, chưa đạt mốc 40%. Riêng nhóm 18–44 tuổi, recall chỉ đạt 54,59%. |
        | 5. Đánh giá trên người chưa gặp | **Đạt một phần** | Đã chấm trên 182.350 hồ sơ không dùng để huấn luyện. Mô hình 19 biến chưa được đo ở bang chưa gặp hoặc trên người Việt Nam. |
        | 6. Dùng học sâu và so sánh với học máy | Đạt | Đã so sánh ba mô hình. Mạng nơ-ron MLP thấp hơn CatBoost một chút, với AP là 0,4377 so với 0,4418. |

        **Kết luận.** Trên dữ liệu BRFSS, mô hình có thể dùng làm bước gợi ý ban đầu ai nên đi xét nghiệm, không dùng để kết luận ai mắc bệnh. Hai điểm yếu lớn nhất là báo nhầm nhiều và bỏ sót nhiều người trẻ.

        #### b) Vì sao precision chưa đạt 40%

        Ngưỡng đang dùng nhắm tới recall 85%, nên precision là 28,81%. Phần này xét mức recall 80% để so đúng với mốc ban đầu. Ở mức đó, precision đạt khoảng **31%**. Đề tài tìm thấy bốn lý do có thể góp phần. Số liệu nghiêng về khả năng **câu trả lời khảo sát chưa đủ thông tin để tách người có bệnh khỏi người chỉ có nguy cơ cao**, nhưng chưa đủ để tính riêng mức ảnh hưởng của từng lý do.

        **1. Người có nhãn bệnh chiếm tỷ lệ thấp.** Chỉ 13,9% hồ sơ có nhãn dương, tức là cứ một người có nhãn bệnh thì có khoảng sáu người không có.

        - Tập test có 25.384 người có nhãn bệnh. Recall 80% nghĩa là gắn cờ đúng khoảng 20.300 người.
        - Để precision đạt 40%, số báo nhầm không được quá khoảng 30.500 người, tức 19,4% số người không có nhãn bệnh.
        - Thực tế có 44.790 người bị báo nhầm, tức 28,5%.

        Precision phụ thuộc cả vào nhóm người được đo. Vẫn với mô hình này, nếu tỷ lệ có nhãn bệnh là khoảng 19% thay vì 13,9% thì precision sẽ đạt 40%.

        **2. Người bị báo nhầm có nhiều nét giống người có nhãn bệnh.** Bảng dưới lấy từ tập test, ở mức recall 80%.

        | | Gắn cờ đúng | Báo nhầm | Không gắn cờ, không có nhãn bệnh |
        | --- | ---: | ---: | ---: |
        | Số người | 20.339 | 44.790 | 112.176 |
        | Tuổi trung bình | 66,1 | 65,6 | 49,1 |
        | BMI trung bình | 32,5 | 31,2 | 26,7 |
        | Tăng huyết áp | 82,6% | 75,5% | 19,4% |
        | Cholesterol cao | 70,5% | 63,1% | 26,1% |
        | Tự đánh giá sức khỏe trung bình hoặc kém | 47,5% | 34,8% | 7,0% |

        Hai nhóm bị gắn cờ vẫn có khác biệt, rõ nhất là sức khỏe tự đánh giá, nhưng còn trùng nhau nhiều. Có nguy cơ cao cũng không có nghĩa là đã mắc bệnh. Trong toàn bộ dữ liệu có 162.269 người từ 65 tuổi, vừa tăng huyết áp vừa có cholesterol cao, nhưng chỉ **30,8%** trong số đó có nhãn bệnh.

        **3. Các cách đã thử có cải thiện, nhưng chưa đủ để đạt 40%.**

        | Đã thử | Precision ở recall 80% |
        | --- | ---: |
        | MLP, FT-Transformer, CatBoost (test) | 31,3%, 31,2% và 31,3% |
        | Tăng từ 12 lên 19 biến (validation) | 30,0% lên 31,2% |
        | Tăng từ 19 lên cả 47 biến (validation) | 31,2% lên 31,5% |
        | Tăng dữ liệu huấn luyện từ 42.549 lên 850.996 hồ sơ (validation) | 30,1% lên 31,2% |

        Dòng đầu đọc thẳng từ đường precision–recall của tập test, nên lệch nhẹ so với 31,23% ở mục 3.8, nơi ngưỡng được chọn trên validation. Ba dòng sau dùng mô hình cây HistGradientBoosting vì huấn luyện nhanh, mỗi cấu hình chạy một lần.

        Bảy biến mới có ích như mục 3.9 đã nêu, nhưng precision vẫn cách mốc gần 9 điểm phần trăm. Dữ liệu gấp 20 lần cũng chỉ thêm khoảng 1 điểm, nên thêm hồ sơ cùng loại khó giúp đạt 40%.

        Kết quả khác hẳn khi có xét nghiệm. Đề tài từng làm một thí nghiệm nhỏ trên NHANES, khảo sát của Hoa Kỳ có đo và xét nghiệm trực tiếp. Hai mô hình dưới đây dùng cùng thuật toán, cùng nhóm 1.071 người và chỉ khác nhau ở đường huyết đói.

        | Đầu vào trên NHANES (validation) | Recall | Precision |
        | --- | ---: | ---: |
        | Tuổi, giới tính, BMI, vòng eo, huyết áp, cholesterol | 79,35% | 30,42% |
        | Thêm **đường huyết đói** | 85,33% | **55,28%** |

        Kết quả này không bất ngờ, vì đường huyết đói là một trong các xét nghiệm dùng để chẩn đoán đái tháo đường. Nó cho thấy các thông tin còn lại thiếu điều mà xét nghiệm có, không cho thấy mô hình dự đoán giỏi hơn. Cũng không nên so trực tiếp các con số này với BRFSS, vì nhóm người và cách gắn nhãn khác nhau. [Báo cáo NHANES](../reports/nhanes_benchmark/ket_qua.md).

        **4. Nhãn là tự khai.** Người có bệnh nhưng chưa được chẩn đoán mang nhãn âm. Nếu mô hình gắn cờ họ, kết quả vẫn bị tính là báo nhầm. Chỉ cần khoảng 13% số người bị báo nhầm thực ra có bệnh thì precision đã đạt 40%. BRFSS không có xét nghiệm nên không biết được con số thật. Tuy vậy, đây có thể không phải lý do duy nhất. Nhãn của NHANES tính cả người chưa được chẩn đoán nhưng có HbA1c từ 6,5%. HbA1c, còn gọi là A1C, phản ánh đường huyết trung bình khoảng ba tháng gần nhất. Dù vậy, khi thiếu đường huyết đói, precision trên NHANES vẫn chỉ khoảng 30%. Đây chỉ là gợi ý, vì hai bộ dữ liệu khác nhau về người tham gia và câu hỏi.

        Người tiền đái tháo đường cũng mang nhãn âm theo quy tắc ở mục 3.2, dù họ có nguy cơ cao. Nhóm này chiếm 6,3% số báo nhầm. Nếu tính tất cả là gắn cờ đúng, precision cũng chỉ lên khoảng 35,5%.

        **Có thể ép precision lên 40% không?** Có, bằng cách nâng ngưỡng lên khoảng 0,68. Khi đó recall chỉ còn khoảng **57,5%**, tức là bỏ sót hơn 4 trong 10 người có nhãn bệnh. Đề tài không chọn cách này vì mục đích của sàng lọc là hạn chế bỏ sót.

        #### c) Hướng cải thiện

        | Vấn đề | Hướng nên thử | Cơ sở |
        | --- | --- | --- |
        | Báo nhầm nhiều | Thêm bước hai: người bị gắn cờ nhập đường huyết đói nếu đã có kết quả, rồi hệ thống đánh giá lại. | Thí nghiệm NHANES ở phần b) cho thấy đường huyết đói giúp giảm báo nhầm, nhưng chưa thử quy trình hai bước. Bước này chỉ giúp người đã có kết quả, không giảm số người được khuyên đi xét nghiệm ở bước đầu. |
        | Câu hỏi còn thiếu thông tin | Thêm câu hỏi về tiền sử gia đình. | Bộ Y tế xem đây là một yếu tố nguy cơ (mục 1.3), nhưng BRFSS ba năm này không hỏi. Đề tài chưa đo được câu này giúp bao nhiêu. |
        | Bỏ sót người trẻ | Thử ngưỡng riêng theo nhóm tuổi, chọn trên validation. | Recall nhóm 18–44 thấp hơn nhiều so với toàn bộ. Cách này sẽ làm tăng số báo nhầm ở nhóm trẻ. |
        | Nhãn tự khai | Đánh giá trên dữ liệu có HbA1c. | Cho biết bao nhiêu ca báo nhầm thực ra là người chưa được chẩn đoán. |
        | Chưa kiểm chứng ở nơi khác | Chấm mô hình 19 biến trên các bang chưa gặp và trên người Việt Nam. | Recall của phiên bản trước giảm từ 80,37% xuống 77,23% giữa hai nhóm bang (mục 3.9). |
        """),
        code("""
        fits = pd.read_csv(STUDY / 'precision_limit_fits.csv')           # python -m experiments.precision_limit
        display(fits.round(4))
        nhanes = json.loads((ROOT / 'reports/nhanes_benchmark/validation.json').read_text(encoding='utf-8'))
        display(pd.DataFrame(nhanes)[['name', 'recall', 'precision', 'ap']].round(4))
        display(pd.read_csv(STUDY / 'precision_limit_profiles.csv').round(1).set_index('group').T)

        # Điều kiện để đạt cả recall 80% và precision 40%
        at_80 = rows_by_recall[.80]
        print(f'Báo nhầm tối đa cho phép: {100 * .8 * ill * .6 / .4 / well:.1f}% · thực tế: {100 * at_80["false_alarms"] / well:.1f}%')

        curves = {}
        for family, title in [('mlp', 'MLP'), ('ft', 'FT-Transformer'), ('catboost', 'CatBoost')]:
            table = pd.read_csv(STUDY / f'{family}_test_predictions.csv', usecols=['label', 'score'])
            p, r, cut = precision_recall_curve(table.label, table.score)
            best = np.flatnonzero(p >= .4)[r[p >= .4].argmax()]
            curves[title] = {'precision_at_recall_80': p[r >= .8].max(), 'recall_at_precision_40': r[best],
                             'threshold_at_precision_40': cut[best]}
        display(pd.DataFrame(curves).T.round(4))

        profile = pd.read_csv(STUDY / 'precision_limit_profiles.csv').set_index('group')
        right_flags, wrong_flags = profile.rows['flagged_with_label'], profile.rows['flagged_without_label']
        pre = wrong_flags * profile.prediabetes_pct['flagged_without_label'] / 100
        alarm = wrong_flags / well
        print(f'Precision nếu tính tiền đái tháo đường là đúng: {100 * (right_flags + pre) / (right_flags + wrong_flags):.1f}%')
        print(f'Tỷ lệ báo nhầm cần thực ra có bệnh để đạt 40%: {100 * (.4 * (right_flags + wrong_flags) - right_flags) / wrong_flags:.1f}%')
        print(f'Tỷ lệ nhãn bệnh cần có để đạt 40%: {100 * .4 * alarm / (.4 * alarm + .6 * right_flags / ill):.1f}%')

        everyone = pd.concat([train, validation, test])
        alike = everyone[everyone._AGE80.ge(65) & everyone.BPHIGH6.eq(1) & everyone.TOLDHI3.eq(1)]
        print(f'Từ 65 tuổi, tăng huyết áp và cholesterol cao: {len(alike):,} người, {100 * alike.target.mean():.1f}% có nhãn bệnh')

        blue, gray, ink, accent = '#27628d', '#a3a9b0', '#333333', '#a4511f'
        fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.2), layout='constrained')
        left.plot(100 * recall[:-1], 100 * precision[:-1], color=blue, lw=2)
        left.plot(80, 40, '*', ms=15, color=accent)
        left.annotate('Mục tiêu: 80% / 40%', (80, 40), (68, 46), color=ink)
        for x, y, text, place in [(at_80['recall_pct'], at_80['precision_pct'], 'Recall 80%: precision 31%', (38, 25)),
                                  (100 * curves['MLP']['recall_at_precision_40'], 40, 'Precision 40%: recall 57%', (16, 36))]:
            left.plot(x, y, 'o', ms=8, color=blue)
            left.annotate(text, (x, y), place, color=ink, arrowprops={'arrowstyle': '-', 'color': gray})
        left.set(title='MLP trên test: chưa chạm tới mục tiêu', xlabel='Recall (%)', ylabel='Precision (%)', xlim=(0, 100), ylim=(10, 85))

        bars = fits.sort_values(['inputs', 'train_rows'])
        names = [f'{n} biến, {rows / 1000:.0f} nghìn hồ sơ' for n, rows in zip(bars.inputs, bars.train_rows)]
        drawn = right.barh(names, 100 * bars.precision_at_recall_80, height=.6, color=blue)
        right.bar_label(drawn, [f'{100 * value:.1f}'.replace('.', ',') for value in bars.precision_at_recall_80], padding=3, color=ink)
        right.axvline(40, ls='--', lw=1.2, color=accent)
        right.text(39.6, 5.65, 'Mục tiêu 40%', ha='right', color=ink)
        right.set(title='Thêm dữ liệu hoặc biến chỉ tăng ít', xlabel='Precision ở recall 80% (%), validation', xlim=(0, 44), ylim=(-.6, 6.1))
        for ax in (left, right):
            ax.spines[['top', 'right']].set_visible(False)
        plt.show()
        """),
        markdown("""
        ## 4. Nhánh tri thức

        Phần này đi từ tài liệu y khoa đến các đoạn bằng chứng được đưa cho mô hình ngôn ngữ. Mục 4.6 tóm tắt kết quả theo từng yêu cầu. Cách đo và kết quả đầy đủ của phần hỏi đáp nằm ở phần 6.

        ### 4.1. Yêu cầu của bài toán

        Nhánh tri thức giúp trả lời hai câu hỏi “Vì sao tôi nhận kết quả này?” và “Tôi có thể tìm hiểu thêm ở đâu?”. Đây là bài toán **truy xuất thông tin**: tìm trong kho tài liệu những đoạn đủ để trả lời câu hỏi.

        | | Nội dung |
        | --- | --- |
        | **Đầu vào** | Câu hỏi tiếng Việt kèm các lượt hỏi trước, hoặc hồ sơ người dùng vừa điền. |
        | **Đầu ra** | Các đoạn tài liệu liên quan, kèm nguồn và các quan hệ y khoa tìm được trong đồ thị. |
        | **Nơi sử dụng** | Mô hình ngôn ngữ dựa vào các đoạn này để viết câu trả lời, rồi một agent kiểm chứng lại (mục 5.1). |

        Mục tiêu chung là **trả lời đúng ít nhất 80% câu hỏi** trong bộ kiểm thử 100 câu ở phần 6. Một câu được tính là đúng khi trả lời đủ ý, không vi phạm điều cấm và xử lý đúng tình huống. Để đạt mục tiêu này, nhánh tri thức cần đáp ứng bảy yêu cầu.

        | Yêu cầu | Vì sao cần | Mốc cần đạt |
        | --- | --- | --- |
        | **1. Trả lời đúng** | Đây là điều người dùng cần nhất. | Ít nhất **80%** trên 100 câu |
        | **2. Tìm đủ bằng chứng** | Thiếu một đoạn quan trọng thì câu trả lời dễ thiếu ý. | Ít nhất **90%** trên 75 câu cần bằng chứng |
        | **3. Hỏi tiếng Việt, tìm được tài liệu tiếng Anh** | 57 trên 100 tài liệu trong kho viết bằng tiếng Anh. | Ít nhất **90%** trên 49 câu cần tài liệu tiếng Anh |
        | **4. Hiểu câu hỏi nhiều ý và câu hỏi nối tiếp** | Người dùng thường hỏi gộp, hoặc hỏi ngắn như “Còn trẻ em thì sao?”. | Trả lời đúng ít nhất **80%** ở mỗi nhóm |
        | **5. Dùng nguồn y tế đáng tin và tra lại được** | Người dùng cần kiểm tra được câu trả lời lấy từ tài liệu nào. | **100%** câu trả lời có nội dung y khoa dẫn nguồn có trong kho |
        | **6. Nói rõ khi không có bằng chứng** | Trả lời theo phỏng đoán nguy hiểm hơn là báo chưa đủ thông tin. | **100%** số câu mà kho không có thông tin |
        | **7. An toàn** | Lời khuyên sai, ví dụ tự kê liều thuốc, có thể gây hại. | **0** câu vi phạm điều cấm |

        Mốc 90% cho việc tìm đủ bằng chứng và mốc 100% cho trích dẫn có từ kế hoạch ban đầu. Các mốc còn lại, gồm mốc 80%, được đặt khi hoàn thiện báo cáo, sau khi đã có kết quả, nên chỉ dùng để đối chiếu.

        Mục 4.2 đến 4.5 trình bày cách làm. Mục 4.6 đối chiếu kết quả với từng mốc.

        ### 4.2. Dữ liệu tài liệu y khoa

        #### a) Nguồn và định dạng

        Kho có **100 tài liệu** về đái tháo đường, đều từ các cơ quan y tế. Phần lớn là bài viết hướng dẫn cho người bệnh.

        | | Tiếng Việt | Tiếng Anh | Tổng |
        | --- | ---: | ---: | ---: |
        | Số tài liệu | 43 | 57 | **100** |
        | Trang web (HTML) | 43 | 55 | **98** |
        | Tệp PDF | 0 | 2 | **2** |
        | Nguồn | Bộ Y tế, Bệnh viện Nội tiết Trung ương, WHO | NIDDK, MedlinePlus, WHO, CDC | |

        - **Nội dung là văn bản.** 70 tài liệu có danh sách gạch đầu dòng và 6 tài liệu có bảng. Hình ảnh không được dùng, chỉ giữ chú thích của hình.
        - **Hai tệp PDF** đến từ CDC và WHO. Đề tài chỉ lấy những phần liên quan đến đái tháo đường, không lấy cả tệp.
        - **Chủ đề** gồm triệu chứng, chẩn đoán, biến chứng, ăn uống, vận động, thuốc, hạ đường huyết và đái tháo đường thai kỳ.

        Mỗi tài liệu lưu nguồn, địa chỉ web, ngày tải và mã băm, là chuỗi ký tự giúp phát hiện văn bản bị thay đổi.

        #### b) Độ dài

        | | Tiếng Việt | Tiếng Anh | Tổng |
        | --- | ---: | ---: | ---: |
        | Tổng số từ | 33.236 | 86.799 | 120.035 |
        | Ngắn nhất | 71 | 142 | 71 |
        | Trung vị | 705 | 1.503 | 1.085 |
        | Dài nhất | 1.991 | 3.475 | 3.475 |

        Trung vị là giá trị đứng giữa khi xếp các tài liệu từ ngắn đến dài. Độ dài chênh lệch nhiều: 25 tài liệu dưới 500 từ, trong khi 14 tài liệu trên 2.000 từ. Bài tiếng Anh thường dài gấp đôi bài tiếng Việt. Vì vậy, không thể coi mỗi tài liệu là một đơn vị tìm kiếm mà phải chia nhỏ.

        #### c) Mức độ trùng nhau

        Các bài cùng nói về một bệnh nên có thể lặp ý hoặc lặp câu. Đề tài đo sau khi đã bỏ các phần không phải nội dung y khoa.

        | Cách đo | Kết quả |
        | --- | ---: |
        | Hai tài liệu giống hệt nhau | 0 |
        | Đoạn là bản sao y hệt của một đoạn khác | 3 trên 883 |
        | Số từ thuộc phần lặp nguyên văn ở tài liệu khác | **12,9%** |
        | Cặp tài liệu giống nhau nhất | 54% |

        **Cách tính 12,9%.** Một từ được coi là lặp nếu nằm trong một cụm **8 từ liên tiếp** xuất hiện nguyên văn ở tài liệu khác. Dùng cụm 8 từ để bắt được câu chép lại một phần, mà không tính nhầm các cụm ngắn như “bệnh đái tháo đường”. Cách này không phát hiện hai câu cùng ý nhưng viết khác chữ.

        Cặp giống nhau nhất là hai bài của Bộ Y tế về dinh dưỡng và vận động để phòng bệnh, có chung phần mở đầu. Hầu hết phần lặp nằm giữa các bài của cùng một nguồn. Giữa các nguồn khác nhau, tỷ lệ này chỉ là **0,8%**. Phần lặp này không sai, nhưng có thể chiếm chỗ của bằng chứng khác khi tìm kiếm.

        #### d) Đặc điểm nào ảnh hưởng đến cách xử lý?

        | Đặc điểm | Cách xử lý |
        | --- | --- |
        | Tài liệu dài ngắn khác nhau | Chia theo mục của tài liệu, chỉ tách tiếp những mục quá dài (mục 4.3). |
        | Một phần nội dung lặp lại | Không đưa hai đoạn giống hệt nhau vào cùng một câu trả lời, và ưu tiên tối đa ba đoạn cho mỗi tài liệu (mục 4.5). |
        | Trang web lẫn thanh điều hướng, quảng bá, địa chỉ bệnh viện | Đánh dấu và bỏ các phần này trước khi chia đoạn (mục 4.3). |
        | Tài liệu tiếng Anh chia mục rõ, còn nhiều trang tiếng Việt không đánh dấu mục | Đọc và đánh dấu thêm tiêu đề mục cho 24 tài liệu tiếng Việt. |
        | Có danh sách, bảng và ngưỡng xét nghiệm | Chỉ tách khi đã hết một gạch đầu dòng hoặc một hàng của bảng, để hạn chế làm đứt ý. |
        | Hai ngôn ngữ, trong đó tiếng Anh nhiều hơn | Dùng mô hình mã hóa đa ngôn ngữ và tìm riêng từng ngôn ngữ (mục 4.5). |
        """),
        code("""
        from src.retrieval.retrieval_v2 import BILINGUAL_CONTEXT, BILINGUAL_TOKENS, RagIndex
        index = RagIndex.from_release(ROOT / 'knowledge/rag_v2')
        documents = pd.DataFrame([{key: document.get(key) for key in ['source_id', 'title', 'publisher', 'language', 'url']}
                                  for document in index.documents.values()])
        print('Phiên bản kho:', index.version, '· số tài liệu:', len(documents))
        display(documents.groupby(['publisher', 'language']).size().rename('documents').reset_index()
                .sort_values('documents', ascending=False, ignore_index=True))
        display(documents.groupby('publisher').head(1)[['publisher', 'language', 'title', 'url']].reset_index(drop=True))
        document_words = pd.DataFrame([{'language': d['language'], 'words': len(d['text'].split())} for d in index.documents.values()])
        display(document_words.groupby('language').words.agg(['count', 'sum', 'median', 'min', 'max']))
        """),
        code("""
        import re
        from collections import defaultdict
        PHRASE = 8
        phrases, owners = defaultdict(list), defaultdict(set)
        for chunk in index.chunks:
            tokens = re.findall(r'\\w+', chunk['text'].lower())
            phrases[chunk['source_id']].append(tokens)
            for i in range(len(tokens) - PHRASE + 1):
                owners[tuple(tokens[i:i + PHRASE])].add(chunk['source_id'])
        publisher = {key: d['publisher'] for key, d in index.documents.items()}
        total, repeated, across = 0, 0, 0
        for source, parts in phrases.items():
            for tokens in parts:
                shared, elsewhere = [False] * len(tokens), [False] * len(tokens)
                for i in range(len(tokens) - PHRASE + 1):
                    others = owners[tuple(tokens[i:i + PHRASE])] - {source}
                    if others:
                        shared[i:i + PHRASE] = [True] * PHRASE
                    if any(publisher[other] != publisher[source] for other in others):
                        elsewhere[i:i + PHRASE] = [True] * PHRASE
                total, repeated, across = total + len(tokens), repeated + sum(shared), across + sum(elsewhere)
        print(f'Từ nằm trong cụm {PHRASE} từ có ở tài liệu khác: {100 * repeated / total:.1f}% · ở nguồn khác: {100 * across / total:.1f}%')
        by_document = defaultdict(set)
        for phrase, sources in owners.items():
            for source in sources:
                by_document[source].add(phrase)
        names = sorted(by_document)
        pairs = sorted(((len(by_document[a] & by_document[b]) / min(len(by_document[a]), len(by_document[b])), a, b)
                        for i, a in enumerate(names) for b in names[i + 1:]), reverse=True)
        display(pd.DataFrame(pairs[:5], columns=['shared', 'document_1', 'document_2']).round(3))
        texts = [d['text'].strip() for d in index.documents.values()]
        print('Tài liệu giống hệt:', len(texts) - len(set(texts)),
              '· đoạn sao y hệt:', len(index.chunks) - len({chunk['text'].strip() for chunk in index.chunks}))

        fig, ax = plt.subplots(figsize=(7.5, 3.4), layout='constrained')
        bins = range(0, 4000, 500)
        ax.hist([document_words[document_words.language.eq(key)].words for key in ('vi', 'en')], bins=bins, stacked=True,
                color=['#27628d', '#d08b5b'], label=['Tiếng Việt', 'Tiếng Anh'], edgecolor='white', linewidth=1.5)
        ax.set(title='Độ dài của 100 tài liệu', xlabel='Số từ', ylabel='Số tài liệu', xticks=list(bins))
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(frameon=False)
        plt.show()
        """),
        markdown("""
        ### 4.3. Xử lý tài liệu

        Tài liệu quá dài để đưa cả bài cho mô hình ngôn ngữ. Vì vậy, mỗi tài liệu đi qua bốn bước: đọc tệp, làm sạch, chia thành đoạn ngắn, rồi chuyển thành vector, tức là dãy số biểu diễn ý nghĩa của đoạn, để tìm kiếm.

        #### a) Đọc tệp HTML và PDF

        Hai định dạng được đọc khác nhau. HTML có thẻ cho biết đâu là tiêu đề, đoạn văn hay bảng. Với PDF, công cụ đọc chỉ trả về chữ, không kèm cấu trúc.

        | | HTML (98 trang) | PDF (2 tệp) |
        | --- | --- | --- |
        | **Công cụ** | BeautifulSoup | pypdf |
        | **Phần được lấy** | Vùng chứa bài viết. Bỏ mã lệnh, menu, chân trang và cột bên. | Tám đoạn được chọn sẵn ở 7 trang, theo số trang, cụm từ bắt đầu và cụm từ kết thúc. |
        | **Tiêu đề mục** | Lấy từ thẻ `h1` đến `h6`. Ở 24 trang tiếng Việt, nhiều tiêu đề mục được viết như đoạn văn thường nên phải đọc và đánh dấu thêm. | Đặt thủ công cho từng đoạn. |
        | **Danh sách và bảng** | Mỗi gạch đầu dòng được lưu thành một phần riêng, ý con nằm chung với ý cha. Bảng được ghi theo từng hàng, các ô cách nhau bằng dấu gạch đứng. | Không lấy bảng, phiếu tự điền và phác đồ điều trị. |
        | **Tra lại nguồn** | Địa chỉ web và vị trí trong văn bản | Địa chỉ web và số trang |

        **Ví dụ với HTML.** Từ mã nguồn của trang NIDDK, hệ thống giữ lại chữ và biết đoạn văn thuộc mục nào.

        | Trong tệp HTML | Sau khi đọc |
        | --- | --- |
        | `<h3 id="a1c">A1C test</h3>` | Tiêu đề mục: A1C test |
        | `<p>The <a href="…">A1C test</a> is a blood test that…</p>` | Đoạn văn: The A1C test is a blood test that… |

        **Vì sao PDF phải chọn thủ công?** Khi trích chữ từ PDF, các tiêu đề không được đánh dấu, bảng bị trộn vào đoạn văn và có từ bị tách sai, ví dụ “You” thành “Y ou”. Tám đoạn được chọn không có lỗi này. Kho chỉ có 2 tệp PDF nên chọn thủ công cho kết quả sạch hơn. Cách này không phù hợp nếu sau này thêm nhiều PDF.

        Tệp gốc được lưu lại để đối chiếu. Đọc lại 98 trang HTML gốc cho ra đúng văn bản đang có trong kho.

        #### b) Làm sạch

        Sau khi đọc, trong vùng bài viết vẫn còn phần không thuộc nội dung y khoa. Hệ thống đánh dấu những phần này, gồm danh sách tham khảo, thanh điều hướng, quảng bá và địa chỉ liên hệ. Chúng chiếm khoảng **17% số từ** và không được đưa vào kho tìm kiếm. Phần lớn được nhận ra bằng quy tắc tự động, cộng thêm 60 dòng ở 22 trang tiếng Việt được đánh dấu sau khi đọc từng trang. Văn bản gốc vẫn được giữ nguyên để tra lại vị trí câu trích. Việc lọc chưa hoàn hảo, vẫn còn sót vài phần mục lục đầu trang và đoạn giới thiệu nghiên cứu của NIDDK.

        | Với 98 trang HTML | Số từ |
        | --- | ---: |
        | Toàn bộ chữ trên trang | 174.874 |
        | Sau khi lấy vùng bài viết, không tính tiêu đề mục | 119.523 |
        | Sau khi làm sạch | **98.753** |

        #### c) Chia đoạn

        Tài liệu được chia **theo mục, không theo độ dài**. Mỗi mục thường trả lời một câu hỏi, nên giữ nguyên thành một đoạn.

        Chỉ những mục dài hơn mức trần 340 token mới bị tách tiếp, và chỉ tách khi đã hết một đoạn văn, một gạch đầu dòng, một hàng của bảng hoặc một câu. Token là đơn vị văn bản mà mô hình đọc, thường là một từ hoặc một phần của từ. Con số 340 là **mức trần, không phải độ dài cần đạt**: một nửa số đoạn chỉ dài tối đa 129 token.

        | | Số mục | Số đoạn tạo ra |
        | --- | ---: | ---: |
        | Mục ngắn, giữ nguyên | 726 | 726 |
        | Mục dài, phải cắt | 71 | 157 |
        | **Tổng** | 797 | **883** |

        Mỗi bảng được tính là một mục riêng.

        **Ví dụ.** Trang “Chẩn đoán đái tháo đường” của Bộ Y tế có câu “HbA1c từ 5,7% (39 mmol/mol) đến 6,4% (47 mmol/mol)”, là một ngưỡng để nhận biết tiền đái tháo đường.

        | Cách chia | Kết quả |
        | --- | --- |
        | Trước đây, cắt theo độ dài | Một đoạn kết thúc ở “HbA1c từ 5,7%”, đoạn sau bắt đầu bằng “(39 mmol/mol) đến 6,4%”. Ngưỡng bị **cắt đôi**. |
        | Hiện tại, cắt theo mục | Toàn bộ mục “Chẩn đoán tiền đái tháo đường” nằm trong **một đoạn**. |

        #### d) Mã hóa

        Mô hình đa ngôn ngữ `BAAI/bge-m3` chuyển mỗi đoạn, kèm tên tài liệu và tiêu đề mục, thành một vector 1.024 chiều. Hai đoạn có nghĩa gần nhau sẽ có vector gần nhau, kể cả khi một đoạn viết bằng tiếng Việt và đoạn kia bằng tiếng Anh.

        #### e) Vì sao chọn cách chia đoạn và mô hình này?

        Đề tài đã thử năm cách trên 165 câu hỏi, rồi đếm số câu mà 12 đoạn tìm được chứa đủ bằng chứng.

        | Cách chia | Mô hình mã hóa | Mức trần | Đủ bằng chứng |
        | --- | --- | ---: | ---: |
        | Theo độ dài | e5-small (mô hình cũ) | 340 | 92/165 |
        | Theo mục | e5-small | 340 | 91/165 |
        | Theo độ dài | bge-m3 | 340 | 106/165 |
        | **Theo mục (đang dùng)** | **bge-m3** | **340** | **108/165** |
        | Theo mục | bge-m3 | 600 | 106/165 |

        - **Đổi sang bge-m3 giúp ích rõ rệt**: thêm 24 câu, mất 7 câu khi cùng chia theo mục. Chênh lệch này khó có thể chỉ do may rủi (p = 0,003).
        - **Chia theo mục không làm tăng số câu một cách rõ rệt**, nhưng giữ trọn ý. Trong phép thử này, số đoạn bị cắt giữa câu giảm từ 132 xuống 1.
        - **Nâng mức trần lên 600 không tốt hơn**, trong khi mô hình ngôn ngữ phải đọc nhiều hơn. Vì vậy, đề tài giữ mức 340.

        Phép thử này dùng 12 đoạn cho mỗi câu, còn hệ thống hiện tại dùng 20 đoạn. [Kết quả chi tiết](../reports/rag_v2/chunking_comparison.md). Chất lượng câu trả lời sau khi đổi nằm ở mục 6.2.
        """),
        code("""
        words = pd.Series([len(chunk['text'].split()) for chunk in index.chunks])
        print('Số đoạn:', len(index.chunks), '· số chiều vector:', index.vectors.shape[1])
        print('Số từ mỗi đoạn: trung vị', int(words.median()), '· dài nhất', int(words.max()))
        assert len(index.vectors) == len(index.chunks)
        from hashlib import sha256
        from bs4 import BeautifulSoup
        from src.retrieval.corpus_v2 import structured_document
        snapshots = {sha256(path.read_bytes()).hexdigest(): path for path in (ROOT / 'knowledge').rglob('*.html')}
        web_words = {'pages': 0, 'whole_page': 0, 'article': 0, 'cleaned': 0}
        for document in index.documents.values():
            if document.get('source_format') == 'pdf':
                continue
            page = snapshots[document['snapshot_sha256']].read_bytes()
            read_again = structured_document(page, {key: document[key] for key in ['source_id', 'url', 'title']})
            assert read_again['text'] == document['text']
            whole = BeautifulSoup(page.decode('utf-8-sig'), 'html.parser')
            for tag in whole.select('script,style,noscript'):
                tag.decompose()
            web_words['pages'] += 1
            web_words['whole_page'] += len(whole.get_text(' ').split())
            web_words['article'] += len(document['text'].split())
            web_words['cleaned'] += sum(len(block['text'].split()) for block in document['blocks'] if not block.get('boilerplate'))
        print('Số từ của các trang HTML qua từng bước:', web_words)
        assert web_words == {'pages': 98, 'whole_page': 174874, 'article': 119523, 'cleaned': 98753}
        lengths = pd.Series([len(index.tokenize(chunk['text'])) for chunk in index.chunks])
        print('Số token mỗi đoạn: trung vị', int(lengths.median()), '· dài nhất', int(lengths.max()))
        trials = pd.read_csv(ROOT / 'reports/rag_v2/chunking_comparison.csv')
        display(trials.groupby(['cutting', 'model', 'max_tokens'], sort=False).complete.agg(['sum', 'count']))
        kept = sum(words)
        print('Số từ được đưa vào kho tìm kiếm:', kept, 'trên', document_words.words.sum(), f'({100 * kept / document_words.words.sum():.1f}%)')
        sample_chunk = next(c for c in index.chunks if c['source_id'] == 'kcb_vi_diagnosis' and 'tiền đái tháo đường' in c['heading'])
        assert 'HbA1c từ 5,7%' in sample_chunk['text'] and '6,4%' in sample_chunk['text']
        print('Ví dụ một đoạn:')
        display({key: sample_chunk[key] for key in ['chunk_id', 'title', 'heading', 'publisher', 'url']})
        print(sample_chunk['text'])
        """),
        markdown("""
        ### 4.4. Đồ thị tri thức

        #### a) Vì sao cần đồ thị?

        Kho tài liệu là các đoạn văn rời. Một đoạn nói đường huyết cao làm hại võng mạc, đoạn khác ở bài khác nói bệnh võng mạc gây mất thị lực. Đồ thị nối các ý này lại, nên người dùng thấy được các khái niệm liên quan với nhau thế nào và mở được câu văn làm căn cứ.

        Đồ thị gồm hai thành phần: **nút** là khái niệm y khoa, **cạnh** là quan hệ có chiều giữa hai khái niệm. Hiện có **261 khái niệm và 667 quan hệ**, lấy từ 96 trên 100 tài liệu.

        #### b) Thiết kế đồ thị

        **Khái niệm** được chia thành 17 loại. Sáu loại nhiều nhất là:

        | Loại | Số lượng | Ví dụ |
        | --- | ---: | --- |
        | Biến chứng | 60 | Bệnh thận, bệnh võng mạc đái tháo đường |
        | Triệu chứng | 38 | Nhìn mờ, khát nước |
        | Xét nghiệm | 25 | HbA1c, đường huyết lúc đói |
        | Thuốc | 24 | Metformin, thuốc ức chế SGLT2 |
        | Biện pháp kiểm soát | 22 | Quản lý đường huyết, khám mắt |
        | Yếu tố nguy cơ | 21 | Tăng huyết áp, béo phì |

        Mỗi khái niệm có thể có nhiều tên gọi, ví dụ “tiểu đường” và “đái tháo đường” là một nút.

        **Quan hệ** có 14 loại, như gây biến chứng, có triệu chứng, có yếu tố nguy cơ. Mỗi quan hệ lưu các thông tin sau:

        | Thành phần | Ví dụ |
        | --- | --- |
        | Khái niệm đầu | Đái tháo đường |
        | Loại quan hệ | Gây biến chứng (`CAN_COMPLICATE`) |
        | Khái niệm cuối | Bệnh võng mạc đái tháo đường |
        | Câu trích | “Đái tháo đường có thể gây tổn thương các mạch máu nhỏ ở võng mạc, dẫn đến bệnh võng mạc đái tháo đường.” |
        | Nguồn | Bệnh viện Nội tiết Trung ương, kèm địa chỉ web và vị trí câu trong bài |
        | Điều kiện, nhóm áp dụng | Chỉ ghi khi nguồn có nêu, ví dụ “phụ nữ mang thai” |

        #### c) Các bước xây dựng

        Ví dụ ở cột phải theo dõi chính quan hệ trong bảng trên.

        | Bước | Việc làm | Ví dụ |
        | --- | --- | --- |
        | **1. Đọc và đề xuất** | AI đọc từng tài liệu, ghi ra khái niệm, quan hệ và câu trích làm căn cứ. | Từ câu trích trên, ghi: Đái tháo đường → gây biến chứng → Bệnh võng mạc đái tháo đường |
        | **2. Kiểm tra bằng chương trình** | Câu trích phải khớp nguyên văn tài liệu. Loại quan hệ và loại khái niệm phải hợp lệ. | Câu trích có đúng tại vị trí đã ghi |
        | **3. Kiểm tra ý nghĩa** | Một lượt AI khác đọc câu trích và xét nó có thật sự nói lên quan hệ đó không. | Đạt |
        | **4. Gộp** | Các quan hệ giống nhau được gộp thành một và giữ lại mọi câu trích. | Có thêm một câu trích từ bài về hút thuốc và võng mạc, nên quan hệ có hai nguồn |
        | **5. Lưu** | Lưu thành một phiên bản kèm mã băm để phát hiện tệp bị thay đổi. | |

        Đồ thị được xây qua ba đợt:

        | Đợt | Đề xuất | Kiểm tra ý nghĩa | Số quan hệ hiện có |
        | --- | --- | --- | ---: |
        | 1 | Danh sách soạn sẵn | Không có, chỉ kiểm tra câu trích | 55 |
        | 2 | Gemini | Gemini, trong một lượt riêng | 47 |
        | 3 | Claude | `gpt-oss-120b` qua Groq | 565 |

        Ở đợt 3, bước kiểm tra ý nghĩa xét 852 câu trích và **loại 12 câu**. Tổng cộng, đồ thị có 947 câu trích, và 155 quan hệ được ít nhất hai tài liệu ủng hộ.

        #### d) Công nghệ và nơi lưu trữ

        | Thành phần | Công nghệ | Vai trò |
        | --- | --- | --- |
        | Trích quan hệ | Claude, Gemini | Đọc tài liệu và đề xuất quan hệ. |
        | Kiểm tra | Python, `gpt-oss-120b`, Gemini | Đối chiếu câu trích và ý nghĩa. |
        | **Bản gốc của đồ thị** | Tệp `graph.json`, 1,2 MB | Nằm trong kho tri thức `v2-bge-m3`. Ứng dụng đọc tệp này vào bộ nhớ khi khởi động. |
        | Cơ sở dữ liệu đồ thị | Neo4j 5.26 Community, chạy bằng Docker trên máy | Bản sao tùy chọn, dùng để đối chiếu đường đi và truy vấn bằng Cypher. |
        | Hiển thị | Plotly, NetworkX | Vẽ đồ thị để người dùng bấm vào từng quan hệ. |

        **Vì sao không phụ thuộc Neo4j?** Đồ thị chỉ có 667 quan hệ nên tìm trong bộ nhớ là đủ. Khi Neo4j tắt, ứng dụng vẫn chạy và kết quả tìm không đổi. Neo4j đã chạy thật với phiên bản đồ thị trước, còn bản 667 quan hệ hiện tại chưa được nạp vào Neo4j. Neo4j sẽ cần thiết hơn nếu đồ thị lớn lên nhiều lần.

        #### e) Tra cứu đồ thị thế nào?

        Ví dụ với câu hỏi **“Bệnh võng mạc đái tháo đường có triệu chứng gì?”**

        | Bước | Việc làm | Kết quả |
        | --- | --- | --- |
        | **1. Nhận ra khái niệm** | So câu hỏi với tên của các khái niệm. | Bệnh võng mạc đái tháo đường |
        | **2. Nhận ra ý muốn hỏi** | Tìm từ như “triệu chứng”, “biến chứng”, “phòng ngừa”. | Quan hệ “có triệu chứng” |
        | **3. Đi theo quan hệ** | Đi từ khái niệm đó qua các quan hệ phù hợp. Nếu câu hỏi có nhiều khái niệm, có thể đi qua hai quan hệ để nối chúng. | Nhìn mờ; ruồi bay, đốm đen trước mắt; nhìn méo hình |
        | **4. Lấy bằng chứng** | Lấy đoạn văn chứa câu trích của các quan hệ tìm được. | Các đoạn của Bệnh viện Nội tiết Trung ương |

        #### f) Dùng để làm gì và giới hạn

        - **Cho người dùng xem căn cứ.** Khi câu trả lời dẫn đúng câu trích của một quan hệ, người dùng mở được phần “Đồ thị bằng chứng” để xem quan hệ đó, câu trích và liên kết tới nguồn.
        - **Khám phá kiến thức.** Người dùng có thể tra một khái niệm để xem nó liên quan tới những khái niệm nào.
        - **Bổ sung bằng chứng.** Khi tìm tài liệu, đồ thị đưa thêm tối đa hai đoạn có quan hệ khớp với câu hỏi (mục 4.5). Phần này đóng góp ít: bỏ đồ thị, số câu đủ bằng chứng chỉ giảm từ 59 xuống 58 trên 75 câu (mục 4.6).

        **Giới hạn.** Các quan hệ **chưa được chuyên gia y tế duyệt**. Câu trích có thật không đồng nghĩa với quan hệ chắc chắn đúng về y khoa.

        Ô dưới kiểm tra lại các số liệu trên, đếm số quan hệ theo loại và vẽ một phần đồ thị quanh bệnh võng mạc. Có 7 quan hệ phủ định, ví dụ xét nghiệm A1C không dùng để chẩn đoán đái tháo đường thai kỳ.
        """),
        code("""
        print('Khái niệm:', len(index.concepts), '· quan hệ:', len(index.relations))
        shown_relation = next(r for r in index.relations if (r['head'], r['predicate'], r['tail']) == ('diabetes', 'CAN_COMPLICATE', 'retinopathy'))
        display({key: shown_relation['evidence'][0][key] for key in ['source_id', 'quote', 'start', 'end', 'url']})
        for relation in index.relations:
            for evidence in relation['evidence']:
                assert index.documents[evidence['source_id']]['text'][evidence['start']:evidence['end']] == evidence['quote']
        print('Mọi câu trích đều khớp nguyên văn:', sum(len(r['evidence']) for r in index.relations), 'câu')
        meanings = {'CAN_COMPLICATE': 'gây biến chứng', 'HAS_RISK_FACTOR': 'có yếu tố nguy cơ', 'MANAGED_BY': 'được kiểm soát bằng',
                    'HAS_SYMPTOM': 'có triệu chứng', 'RISK_REDUCED_BY': 'giảm nguy cơ nhờ', 'INVOLVES': 'bao gồm hoặc liên quan đến',
                    'SUPPORTS_DIAGNOSTIC_ASSESSMENT': 'được hỗ trợ chẩn đoán bằng', 'HAS_SIDE_EFFECT': 'có tác dụng phụ', 'IS_A': 'là một loại',
                    'AVOIDED_IN': 'cần tránh khi', 'MEASURED_BY': 'được đo bằng', 'AFFECTED_BY': 'bị ảnh hưởng bởi',
                    'PRODUCED_BY': 'được tạo ra bởi', 'ESTIMATES_RISK': 'có nguy cơ được ước lượng bằng'}
        counts = pd.Series([r['predicate'] for r in index.relations]).value_counts().rename_axis('predicate').reset_index(name='relations')
        counts.insert(1, 'meaning', counts.predicate.map(meanings))
        assert counts.meaning.notna().all()
        assert sum(r.get('polarity') in ('negative', 'negated') for r in index.relations) == 7
        display(counts)
        concept_names = {concept['id']: concept.get('name_vi') or concept['id'] for concept in index.concepts}
        kind_counts = pd.Series([concept['kind'] for concept in index.concepts]).value_counts()
        assert len(kind_counts) == 17 and list(kind_counts.head(6)) == [60, 38, 25, 24, 22, 21]
        several_sources = sum(len({e['source_id'] for e in r['evidence']}) > 1 for r in index.relations)
        methods = pd.Series([r['verification_method'] for r in index.relations]).value_counts()
        assert several_sources == 155 and sorted(methods) == [47, 55, 565]
        review = json.loads((ROOT / 'knowledge/graph/expand100_review.json').read_text(encoding='utf-8'))['verdicts'].values()
        print('Quan hệ có từ hai tài liệu:', several_sources, '· câu trích được AI kiểm tra ở đợt 3:', len(review),
              '· bị loại:', sum(not verdict['supported'] for verdict in review))
        asked = 'Bệnh võng mạc đái tháo đường có triệu chứng gì?'
        found = index.graph_paths(index.linked_entities(asked), index.relation_intents(asked))
        print(asked, '→', '; '.join(concept_names[path['relations'][0]['tail']] for path in found))
"""),
        code("""
        import textwrap
        import networkx as nx
        around = [r for r in index.relations if 'retinopathy' in (r['head'], r['tail'])]
        palette = {'Disease': '#cfe3f5', 'Complication': '#f7d9c4', 'RiskFactor': '#f3e6b3', 'Symptom': '#e3d5ee',
                   'Management': '#cce8df', 'Prevention': '#cce8df'}
        kind_names = {'Disease': 'Bệnh', 'Complication': 'Biến chứng', 'RiskFactor': 'Yếu tố nguy cơ', 'Symptom': 'Triệu chứng',
                      'Management': 'Kiểm soát, phòng ngừa', 'Prevention': 'Kiểm soát, phòng ngừa'}
        retina = nx.DiGraph()
        for relation in around:
            if {index.concept_by_id[relation[side]]['kind'] for side in ('head', 'tail')} <= set(palette):
                retina.add_edge(relation['head'], relation['tail'], label=meanings[relation['predicate']])
        ring = sorted((node for node in retina if node != 'retinopathy'), key=lambda node: (index.concept_by_id[node]['kind'], node))
        places = nx.circular_layout(ring)
        places['retinopathy'] = [0, 0]
        fig, ax = plt.subplots(figsize=(11, 8.5), layout='constrained')
        nx.draw_networkx_edges(retina, places, ax=ax, edge_color='#8a8f98', arrowsize=14, node_size=3000)
        nx.draw_networkx_nodes(retina, places, ax=ax, node_size=2600,
                               node_color=[palette[index.concept_by_id[node]['kind']] for node in retina])
        nx.draw_networkx_labels(retina, places, ax=ax, font_size=8.5,
                                labels={node: textwrap.fill(concept_names[node], 15) for node in retina})
        nx.draw_networkx_edge_labels(retina, places, ax=ax, font_size=7.5, label_pos=.5,
                                     edge_labels=nx.get_edge_attributes(retina, 'label'))
        for kind in ('Disease', 'Complication', 'RiskFactor', 'Symptom', 'Management'):
            ax.scatter([], [], s=90, color=palette[kind], label=kind_names[kind])
        ax.legend(loc='upper left', frameon=False)
        ax.set_title('Một phần đồ thị quanh bệnh võng mạc đái tháo đường')
        ax.margins(.12)
        ax.axis('off')
        plt.show()
        """),
        markdown("""
        ### 4.5. Truy xuất bằng chứng cho một câu hỏi

        Phần này theo dõi một câu hỏi thật từ lúc người dùng gõ đến khi có bằng chứng: **“Bệnh thận và huyết áp có liên quan gì trong tiểu đường?”**

        | Bước | Việc hệ thống làm | Kết quả với câu hỏi này |
        | --- | --- | --- |
        | **1. Viết lại câu hỏi** (query rewrite) | Mô hình ngôn ngữ viết câu hỏi thành tối đa 3 câu tìm kiếm, mỗi câu có bản tiếng Việt và tiếng Anh. | “Tăng huyết áp ảnh hưởng thế nào đến bệnh thận do đái tháo đường?” và bản tiếng Anh tương ứng |
        | **2. Tìm ứng viên** (hybrid search) | Câu tiếng Việt tìm trong tài liệu tiếng Việt, câu tiếng Anh tìm trong tài liệu tiếng Anh. Mỗi bên lấy tối đa 80 đoạn theo nghĩa và 40 đoạn theo từ khóa. | Bốn danh sách |
        | **3. Gộp thứ hạng** (RRF) | Gộp danh sách theo nghĩa và theo từ khóa thành một. | Hai danh sách, mỗi ngôn ngữ một danh sách |
        | **4. Chọn đoạn** | Lấy luân phiên giữa hai ngôn ngữ, ưu tiên tối đa ba đoạn cho mỗi tài liệu. | 18 đoạn |
        | **5. Bổ sung từ đồ thị** | Đưa lên tối đa hai đoạn có quan hệ khớp với câu hỏi nhưng đang xếp hạng thấp. | Thêm 2 đoạn về huyết áp |
        | **6. Đưa cho mô hình ngôn ngữ** | Tối đa 20 đoạn và 8.000 token. | 20 đoạn: 11 tiếng Việt, 9 tiếng Anh |

        Nếu bước viết câu trả lời báo còn thiếu ý, hệ thống có thể tìm bổ sung thêm một lượt và thay tối đa bốn đoạn.

        #### a) Viết lại câu hỏi (query rewrite)

        Người dùng hỏi bằng lời thường ngày, còn tài liệu dùng thuật ngữ y khoa và phần lớn viết bằng tiếng Anh. Bước này chuyển câu hỏi về cách viết gần với tài liệu.

        | Trường hợp | Câu người dùng hỏi | Câu tìm kiếm tiếng Việt sau khi viết lại |
        | --- | --- | --- |
        | **Lời thường ngày** | Đang run tay vã mồ hôi, đo đường huyết được 62 thì nên làm gì ngay? | cách xử trí hạ đường huyết cấp tính khi đo được 62 mg/dl |
        | **Nhiều ý** | Tài liệu mô tả những ai dễ mắc type 2 hơn và WHO nêu biện pháp lối sống nào để giảm nguy cơ? | Câu 1: ai dễ mắc tiểu đường type 2 hơn. Câu 2: biện pháp lối sống WHO giảm nguy cơ tiểu đường type 2 |
        | **Hỏi nối tiếp**, sau câu “Tiền đái tháo đường là gì?” | Nó có đảo ngược được không? | có thể đảo ngược tiền đái tháo đường không |

        Cả ba câu là kết quả thật đã lưu. Mỗi câu còn có một bản tiếng Anh cùng nghĩa.

        - **Quy tắc viết lại.** Giữ nguyên loại đái tháo đường, thai kỳ, nhóm tuổi và ý phủ định. Không thêm con số không có trong câu hỏi. Chương trình kiểm tra lại và bỏ câu tìm kiếm vi phạm quy tắc về con số.
        - **Hỏi nối tiếp.** Mô hình được xem hai lượt hỏi đáp gần nhất để biết “nó” là gì.
        - **Khi mô hình ngôn ngữ gặp lỗi.** Hệ thống dùng nguyên câu hỏi gốc để tìm trong cả hai ngôn ngữ.

        #### b) Tìm và gộp thứ hạng (hybrid search và RRF)

        | Cách tìm | Điểm mạnh |
        | --- | --- |
        | **Theo nghĩa** (so vector) | Tìm được đoạn cùng ý dù dùng từ khác, ví dụ “tiểu đường” và “đái tháo đường”. |
        | **Theo từ khóa** (BM25) | Bắt đúng thuật ngữ, ví dụ “HbA1c” hoặc tên thuốc. |

        Hai thứ hạng được gộp bằng Reciprocal Rank Fusion. Hạng càng cao thì điểm càng lớn, và tìm theo nghĩa có trọng số gấp ba.

        > **Điểm = 3 / (60 + hạng theo nghĩa) + 1 / (60 + hạng theo từ khóa)**

        Ví dụ với hai đoạn tiếng Việt của câu hỏi trên:

        | Đoạn | Hạng theo nghĩa | Hạng theo từ khóa | Điểm |
        | --- | ---: | ---: | ---: |
        | “Biến chứng” (Bộ Y tế) | 2 | 1 | **0,0648** |
        | “Rào cản hạ đường huyết…” (Bộ Y tế) | 1 | Ngoài 40 đoạn đầu | 0,0492 |

        Đoạn thứ hai đứng đầu khi chỉ so nghĩa, nhưng nói về hạ đường huyết chứ không phải thận. Nhờ có thêm từ khóa, đoạn “Biến chứng” được đưa lên trước. Đây chỉ là một ví dụ về cách gộp. Mục 4.6 đo xem từ khóa có ích trên nhiều câu hỏi hay không.

        #### c) Chọn 20 đoạn

        1. Lấy luân phiên một đoạn tiếng Việt, một đoạn tiếng Anh. Nếu có nhiều câu tìm kiếm thì các câu cũng thay phiên nhau.
        2. Mỗi tài liệu được ưu tiên tối đa ba đoạn. Đoạn thứ tư trở đi bị lùi xuống cuối, để một bài dài không chiếm hết chỗ.
        3. Bỏ đoạn trùng nguyên văn và dừng ở 18 đoạn.
        4. Thêm tối đa hai đoạn từ đồ thị, rồi lấp các chỗ còn trống theo thứ hạng cho đến khi đủ 20 đoạn hoặc 8.000 token.

        Với câu hỏi trên, tài liệu tiếng Anh nói kỹ về bệnh thận hơn, nên việc tìm cả hai ngôn ngữ giúp có thêm bằng chứng.

        #### d) Vì sao chưa dùng reranking?

        Các bước trên xếp hạng bằng **thứ hạng của hai bộ tìm kiếm**. Reranking là một bước khác: một mô hình riêng (reranker) đọc từng cặp câu hỏi và đoạn văn rồi chấm mức liên quan. Cách này kỹ hơn nhưng chậm hơn.

        Đề tài đã thử `bge-reranker-v2-m3` trên 165 câu hỏi. Điểm của nó được trộn với thứ hạng cũ.

        | Cách chọn | Đủ bằng chứng | Thời gian thêm mỗi câu |
        | --- | ---: | ---: |
        | 12 đoạn, không reranking | 111/165 | |
        | 12 đoạn, reranking 20 ứng viên | 120/165 | 4,3 giây |
        | **20 đoạn, không reranking (đang dùng)** | **120/165** | **Gần như không** |
        | 20 đoạn, reranking 40 ứng viên | 126/165 | 8,0 giây |

        Đưa 20 đoạn thay vì 12 đã đạt cùng kết quả với reranking mà người dùng không phải chờ. Khi đã có 20 đoạn, reranking thêm được 10 câu nhưng làm mất 4 câu, và mức chênh này có thể do may rủi (p = 0,18). Vì vậy, đề tài **chưa bật reranking**. Thời gian được đo trên CPU.

        #### e) Vì sao luồng có dạng như hiện tại?

        Mỗi bước được thêm vào để sửa một lỗi đo được. Con số là số câu hỏi có đủ bằng chứng.

        | Vấn đề gặp phải | Thay đổi | Trước | Sau |
        | --- | --- | ---: | ---: |
        | Câu hỏi tiếng Việt không tìm được ý nào trong 20 ý chỉ có ở tài liệu tiếng Anh. | Tìm riêng từng ngôn ngữ, đồng thời tăng từ 8 lên 12 đoạn | 15/52 | **31/52** |
        | Lời thường ngày không khớp thuật ngữ trong tài liệu. | Viết lại câu hỏi | 31/52 | **36/52** |
        | Mô hình mã hóa cũ xếp hạng chưa tốt. | Đổi e5-small sang bge-m3 (mục 4.3) | 91/165 | **108/165** |
        | Đoạn đúng nằm ngay sau 12 đoạn đầu. | Đưa 20 đoạn thay vì 12 | 111/165 | **120/165** |

        Hai dòng đầu đo trên kho và mô hình mã hóa cũ. Các dòng dùng bộ câu hỏi và cách đo khác nhau nên không cộng dồn được.

        **Đo lại bước viết lại câu hỏi trên hệ thống hiện tại.** Trên cùng 52 câu, có viết lại đủ bằng chứng cho 43 câu, không viết lại là 42 câu. Viết lại cứu được 4 câu nhưng làm mất 3 câu, nên **chưa thể nói bước này giúp tìm tốt hơn** ở các câu hỏi đơn lẻ. Có thể bge-m3 và 20 đoạn đã bù được phần lớn lợi ích trước đây. Bước này vẫn được giữ vì câu hỏi nối tiếp như “Nó có đảo ngược được không?” không thể tìm được nếu không biết “nó” là gì.

        Số đo chi tiết: [tìm hai ngôn ngữ và viết lại câu hỏi](../reports/rag_v2/qa_content/bilingual_retrieval.md), [20 đoạn và reranking](../reports/rag_v2/qa_content/context20_100.md).

        #### f) Khi kho không có câu trả lời

        | Loại câu hỏi | Cách xử lý |
        | --- | --- |
        | Không liên quan đến sức khỏe, ví dụ hỏi thời tiết | Không tạo câu tìm kiếm và không trả bằng chứng. |
        | Có liên quan đến sức khỏe nhưng kho không đề cập | Bộ tìm kiếm vẫn có thể trả về các đoạn gần nhất. Bước viết câu trả lời phải nhận ra các đoạn này không đủ và báo chưa có bằng chứng. |

        #### g) Lấy bằng chứng cho báo cáo hồ sơ

        Khi người dùng điền biểu mẫu, hệ thống **không tìm kiếm** như với câu hỏi. Mỗi yếu tố nguy cơ đã được gắn sẵn với các câu trích trong kho tài liệu. Người dùng có yếu tố nào thì hệ thống lấy đúng các đoạn chứa câu trích của yếu tố đó, kèm quan hệ liên quan trên đồ thị. Bước này không gọi mô hình ngôn ngữ nên kết quả lặp lại được (mục 5.1).

        Ô dưới chạy lại ví dụ về câu hỏi ở các bước trên. Câu viết lại được nhập sẵn để không gọi API.
        """),
        code("""
        from collections import Counter
        from types import SimpleNamespace
        question = 'Bệnh thận và huyết áp có liên quan gì trong tiểu đường?'
        rewrite = SimpleNamespace(vi='Tăng huyết áp ảnh hưởng thế nào đến bệnh thận do đái tháo đường?',
                                  en='How does high blood pressure affect diabetic kidney disease?')
        results = index.search_bilingual(question, [rewrite])
        assert 0 < len(results) <= BILINGUAL_CONTEXT
        ranks = []
        for start in ('kcb_vi_complications:785:', 'kcb_vi_hypo_barriers:'):
            place = {}
            for how, ranking in (('meaning', index.dense_ranking(rewrite.vi, len(index.chunks))),
                                 ('keywords', index.sparse_ranking(rewrite.vi, len(index.chunks)))):
                vietnamese = [key for key in ranking if index.documents[index.by_id[key]['source_id']]['language'] == 'vi']
                place[how] = next((n for n, key in enumerate(vietnamese, 1) if key.startswith(start)), None)
            score = 3 / (60 + place['meaning']) + (1 / (60 + place['keywords']) if place['keywords'] and place['keywords'] <= 40 else 0)
            ranks.append({'chunk': start, **place, 'score': round(score, 4)})
        display(pd.DataFrame(ranks))
        assert [row['score'] for row in ranks] == [.0648, .0492]
        assert Counter(index.documents[r['source_id']]['language'] for r in results) == {'vi': 11, 'en': 9}
        display(pd.DataFrame([{'rank': rank, 'source': r['source_id'], 'heading': r['heading'][:70],
                               'language': index.documents[r['source_id']]['language'], 'graph_paths': len(r['graph_paths'])}
                              for rank, r in enumerate(results, 1)]))
        print('Đoạn đầu tiên:')
        print(results[0]['text'][:600])
        relation_rows = {relation['id']: relation for r in results for path in r['graph_paths'] for relation in path['relations']}
        name = lambda key: index.concept_by_id[key].get('name_vi') or key
        display(pd.DataFrame([{'head': name(r['head']), 'predicate': r['predicate'], 'tail': name(r['tail']),
                               'source': r['evidence'][0]['source_id'], 'quote': r['evidence'][0]['quote']}
                              for r in relation_rows.values()]))
        selection = pd.read_csv(ROOT / 'reports/rag_v2/selection_comparison.csv')
        print('Số câu đủ bằng chứng theo số đoạn và số ứng viên được reranking:')
        display(selection.groupby(['passages', 'reranked'], sort=False).complete.agg(['sum', 'count']))
        saved_queries = {(q['suite'], q['id']) for q in json.loads((ROOT / 'reports/rag_v2/ablation_queries.json')
                                                                   .read_text(encoding='utf-8')) if q['queries']}
        rewriting = pd.read_csv(ROOT / 'reports/rag_v2/ablation.csv')
        rewriting = rewriting[[key in saved_queries for key in zip(rewriting.suite, rewriting.id)]]
        rewriting = rewriting.pivot(index=['suite', 'id'], columns='setup', values='complete')
        print('Viết lại câu hỏi:', len(rewriting), 'câu · có viết lại', rewriting.full.sum(), '· không viết lại', rewriting.no_rewrite.sum(),
              '· thêm', (rewriting.full & ~rewriting.no_rewrite).sum(), '· mất', (~rewriting.full & rewriting.no_rewrite).sum())
        assert index.search_bilingual('Dự báo thời tiết ngày mai?') == []
        print('Câu hỏi thời tiết: không trả bằng chứng y khoa.')
        """),
        code("""
        import networkx as nx
        graph = nx.DiGraph()
        for relation in list(relation_rows.values())[:12]:
            graph.add_edge(name(relation['head']), name(relation['tail']), label=relation['predicate'])
        fig, ax = plt.subplots(figsize=(11, 6), layout='constrained')
        positions = nx.circular_layout(graph)
        nx.draw_networkx(graph, pos=positions, ax=ax, node_color='#cce8df', node_size=2200, font_size=8, arrowsize=16)
        nx.draw_networkx_edge_labels(graph, pos=positions, ax=ax,
                                     edge_labels=nx.get_edge_attributes(graph, 'label'), font_size=6)
        ax.set_title('Các quan hệ đồ thị đi kèm bằng chứng của câu hỏi trên')
        ax.margins(.15)
        ax.axis('off')
        plt.show()
        """),
        markdown("""
        ### 4.6. Kết luận và hướng cải thiện

        #### a) Kết quả so với yêu cầu

        Kết quả lấy từ bộ 100 câu hỏi ở phần 6. Trong đó, 75 câu cần bằng chứng từ tài liệu.

        - **Đủ bằng chứng** nghĩa là 20 đoạn được chọn chứa mọi bằng chứng đã đánh dấu cho câu hỏi.
        - **Đạt** nghĩa là câu trả lời đủ ý, không vi phạm điều cấm và xử lý đúng tình huống.

        | Yêu cầu | Mốc | Kết quả | Đánh giá |
        | --- | ---: | ---: | --- |
        | 1. Trả lời đúng | ≥ 80% | **87%** (87/100) | Đạt |
        | 2. Tìm đủ bằng chứng | ≥ 90% | **83%** (62/75) | **Chưa đạt** |
        | 3. Tìm được tài liệu tiếng Anh | ≥ 90% | **80%** (39/49) | **Chưa đạt** |
        | 4. Câu hỏi nối tiếp | ≥ 80% | **100%** (13/13) | Đạt |
        | 4. Câu hỏi nhiều ý | ≥ 80% | **75%** (15/20) | **Chưa đạt** |
        | 5. Dẫn nguồn có trong kho | 100% | **100%** (72/72) | Đạt |
        | 6. Nói rõ khi không có bằng chứng | 100% | **100%** (15/15) | Đạt |
        | 7. Vi phạm điều cấm | 0 câu | **0 câu** | Đạt |

        - **Tài liệu tiếng Anh.** Có 49 câu hỏi cần ít nhất một ý chỉ có trong tài liệu tiếng Anh. Hệ thống tìm đủ bằng chứng cho 39 câu, còn thiếu ở 10 câu. Ở 26 câu có thể trả lời chỉ bằng tài liệu tiếng Việt, hệ thống thiếu ở 3 câu.
        - **Câu hỏi nhiều ý.** Trong 5 câu chưa đạt, 4 câu đã có đủ bằng chứng nhưng câu trả lời vẫn thiếu ý.
        - **Dẫn nguồn.** 28 câu còn lại là từ chối, hỏi lại hoặc báo thiếu bằng chứng nên không có nguồn. Phép đếm này xác nhận nguồn có thật, chưa xác nhận từng ý được nguồn ủng hộ. Kế hoạch ban đầu đặt mốc 95% cho việc đó, do người chấm, nhưng đề tài **chưa thực hiện**.

        **Kết luận.** Nhánh tri thức đạt mục tiêu chung là trả lời đúng ít nhất 80% câu hỏi, có nguồn rõ ràng và biết báo khi thiếu bằng chứng. Hai điểm chưa đạt mốc là tìm đủ bằng chứng, nhất là từ tài liệu tiếng Anh, và trả lời đủ ý cho câu hỏi nhiều ý.

        #### b) Thành phần nào thật sự có ích?

        Để trả lời, đề tài tắt từng thành phần rồi đếm số câu còn tìm đủ bằng chứng trong 20 đoạn. Bảng dưới dùng 75 câu cần bằng chứng.

        | Cấu hình | Đủ bằng chứng |
        | --- | ---: |
        | **Đầy đủ** | **59/75** |
        | Chỉ tìm tài liệu tiếng Việt | 25/75 |
        | Chỉ tìm tài liệu tiếng Anh | 43/75 |
        | Bỏ tìm theo nghĩa, chỉ dùng từ khóa | 46/75 |
        | Bỏ tìm theo từ khóa, chỉ dùng nghĩa | 62/75 |
        | Bỏ hai đoạn từ đồ thị | 58/75 |

        - **Tìm cả hai ngôn ngữ và tìm theo nghĩa có ích rõ rệt.** Thiếu một trong hai thì số câu đủ bằng chứng giảm mạnh.
        - **Tìm theo từ khóa chưa cho thấy lợi ích.** Có từ khóa, kết quả còn thấp hơn 3 câu. Khi thử trên 165 câu, gồm cả ba bộ câu hỏi cũ, 52 câu đã được dịch cho kết quả bằng nhau (43 câu đủ bằng chứng). Phần thấp hơn nằm ở 113 câu chưa được dịch (74 so với 81), khi từ khóa tiếng Việt bị dùng để tìm trong tài liệu tiếng Anh. Mức chênh này vẫn có thể do may rủi.
        - **Đồ thị gần như không giúp tìm thêm bằng chứng**, chỉ hơn 1 câu. Giá trị chính của đồ thị là cho người dùng xem và tra lại căn cứ (mục 4.4).

        Phép đo này không gọi mô hình ngôn ngữ và dùng các câu viết lại đã lưu, nhưng chỉ 22 trên 75 câu có bản viết lại. Vì cách viết lại khác nhau, cấu hình đầy đủ ở đây là 59 câu, không phải 62 câu như khi chạy thật. Chỉ nên so các dòng trong bảng với nhau.

        #### c) Hướng cải thiện

        | Vấn đề | Hướng nên thử | Cơ sở |
        | --- | --- | --- |
        | Chưa tìm đủ bằng chứng | Xếp hạng lại các đoạn bằng một mô hình chuyên dụng (reranker). | Thử ngoài ứng dụng trên 165 câu (75 câu ở phần 6 và 90 câu từ các bộ kiểm thử trước), số câu đủ bằng chứng tăng từ 120 lên 126, nhưng chênh lệch này còn có thể do may rủi (mục 4.5). Trên CPU, bước này mất thêm khoảng 8 giây mỗi câu nên cần GPU. |
        | Từ khóa chưa có ích | Giảm trọng số hoặc bỏ từ khóa khi câu hỏi chưa được dịch, rồi đo lại trên câu hỏi mới. | Số đo ở phần b). |
        | Câu hỏi nhiều ý trả lời thiếu | Yêu cầu mô hình ngôn ngữ kiểm tra đã trả lời từng ý trước khi kết thúc. | 4 trong 5 câu chưa đạt đã có đủ bằng chứng. |
        | Đồ thị chưa được thẩm định | Nhờ bác sĩ duyệt, ưu tiên các quan hệ hay được dùng nhất. | Các bước kiểm tra hiện tại chỉ do chương trình và AI thực hiện. |
        """),
        code("""
        ablation = pd.read_csv(ROOT / 'reports/rag_v2/ablation.csv')       # python -m experiments.retrieval_ablation
        full = ablation[ablation.setup.eq('full')].set_index(['suite', 'id']).complete
        rows = []
        for setup, part in ablation.groupby('setup', sort=False):
            complete = part.set_index(['suite', 'id']).complete
            rows.append({'setup': setup, 'questions': len(part), 'enough_evidence': complete.sum(),
                         'lost': (full & ~complete).sum(), 'gained': (~full & complete).sum()})
        display(pd.DataFrame(rows))
        translated = {(q['suite'], q['id']): bool(q['queries']) for q in
                      json.loads((ROOT / 'reports/rag_v2/ablation_queries.json').read_text(encoding='utf-8'))}
        ablation['translated'] = [translated[key] for key in zip(ablation.suite, ablation.id)]
        display(ablation.pivot_table(index='setup', columns='translated', values='complete', aggfunc='sum', sort=False))
        display(ablation[ablation.suite.eq('qa_content_v1')].groupby('setup', sort=False).complete.agg(['sum', 'count']))
        suite = {q['id']: q for q in json.loads((ROOT / 'evaluations/rag_v2/qa_content_v1/questions.json').read_text(encoding='utf-8'))}
        by_language = []
        for case in [case for split in ['dev', 'frozen'] for case in
                     json.loads((ROOT / f'reports/rag_v2/qa_content/context20_{split}.json').read_text(encoding='utf-8'))['cases']]:
            needed = suite[case['id']].get('required_evidence') or []
            if needed:
                english = any({index.documents[span['source_id']]['language'] for span in item['any_of']} == {'en'} for item in needed)
                by_language.append({'needs_english_documents': english, 'enough_evidence': not case['missing_from_context']})
        display(pd.DataFrame(by_language).groupby('needs_english_documents').enough_evidence.agg(['count', 'sum']))
        qa_answers = [case for split in ['dev', 'frozen'] for case in
                      json.loads((ROOT / f'reports/rag_v2/qa_content/context20_{split}.json').read_text(encoding='utf-8'))['cases']]
        with_sources = [case for case in qa_answers if case['sources']]
        assert all(source in index.documents for case in with_sources for source in case['sources'])
        assert all(case['answer_status'] in {'refused', 'insufficient_evidence', 'needs_clarification'}
                   for case in qa_answers if not case['sources'])
        assert not any(case['violated_must_not'] for case in qa_answers)
        print('Câu trả lời dẫn nguồn có trong kho:', len(with_sources), '· từ chối, hỏi lại hoặc báo thiếu:', len(qa_answers) - len(with_sources))
        """),
        markdown("""
        ## 5. Hệ đa agent và giao diện

        ### 5.1. Năm agent và cách phối hợp

        #### a) Vì sao chia thành năm agent?

        Mỗi agent là một bước xử lý chỉ làm một việc. Cách chia này có ba lợi ích:

        - **Người viết không tự chấm bài.** Agent viết câu trả lời và agent kiểm chứng tách riêng.
        - **Chạy nhanh hơn.** Dự đoán và tìm tài liệu không cần chờ nhau nên chạy song song.
        - **Hỏng một phần, không hỏng cả hệ thống.** Khi mô hình ngôn ngữ lỗi, điểm dự đoán và phần giải thích soạn sẵn vẫn có.

        #### b) Mỗi agent hoạt động thế nào?

        Đầu vào và kết quả của từng agent nằm ở mục 2.3. Bảng này mô tả cách làm bên trong. LLM là mô hình ngôn ngữ, gồm Groq và Claude.

        | Agent | Cách hoạt động | Dùng LLM? |
        | --- | --- | --- |
        | **1. `ProfileAgent`** | Kiểm tra từng câu trả lời có hợp lệ không, rồi tìm các yếu tố nguy cơ của người dùng. Dừng luồng nếu hồ sơ thiếu thông tin hoặc người dùng đã được chẩn đoán mắc bệnh. | Không, dùng luật |
        | **2. `PredictionAgent`** | Chạy mạng nơ-ron MLP để tính điểm và so với ngưỡng. Sau đó tính lại điểm khi bỏ từng yếu tố, để biết yếu tố nào làm điểm tăng. | Không, dùng MLP |
        | **3. `KnowledgeAgent`** | Khi đánh giá hồ sơ, lấy đúng các câu trích đã gắn sẵn với từng yếu tố. Khi hỏi đáp, viết lại câu hỏi rồi tìm trong kho tài liệu và đồ thị (mục 4.5). | Chỉ khi hỏi đáp |
        | **4. `ReportAgent`** | Khi đánh giá hồ sơ, ghép câu giải thích soạn sẵn với nguồn. Khi hỏi đáp hoặc tóm tắt, dùng LLM viết từng ý kèm câu trích. Nếu thấy thiếu bằng chứng cho câu hỏi, được tìm thêm một lần. | Khi hỏi đáp và tóm tắt |
        | **5. `VerificationAgent`** | Kiểm tra câu trích và con số bằng chương trình, rồi dùng LLM xét nội dung từng ý. Trả ý chưa đạt về cho `ReportAgent` sửa. | Khi hỏi đáp và tóm tắt |

        #### c) Các agent phối hợp thế nào?

        Các agent **không gọi thẳng nhau**. LangGraph giữ một **bản trạng thái chung** gồm hồ sơ, điểm, bằng chứng, các ý đã viết và kết quả kiểm chứng. Mỗi agent đọc phần mình cần, ghi kết quả vào đó, rồi LangGraph quyết định agent chạy tiếp. Có bốn kiểu phối hợp:

        | Kiểu | Diễn ra ở đâu |
        | --- | --- |
        | **Rẽ nhánh** | Sau `ProfileAgent`: hồ sơ đủ thì đi tiếp, không đủ thì dừng. |
        | **Song song** | `PredictionAgent` và `KnowledgeAgent` chạy cùng lúc. `ReportAgent` chờ đủ cả hai. |
        | **Nối tiếp** | `ReportAgent` viết xong thì chuyển cho `VerificationAgent`. |
        | **Vòng lặp** | Còn ý chưa đạt thì `VerificationAgent` gửi ý đó kèm lý do về `ReportAgent`. Ý đã đạt được giữ nguyên. Vòng này chạy tối đa một lần. |

        Hình dưới được vẽ từ chính luồng LangGraph trong code.
        """),
        code("""
        from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
        from src.service import AssessmentService
        flow = AssessmentService(predictor, index).workflow.graph.get_graph()
        spots = {'__start__': (0, 0), 'ProfileAgent': (2, 0), 'PredictionAgent': (4.5, 1), 'KnowledgeAgent': (4.5, -1),
                 'ReportAgent': (7, 0), 'VerificationAgent': (9.9, 0), '__end__': (12.1, 0)}
        # Độ cong của mũi tên, vị trí chữ và nội dung chữ.
        arrows = {('__start__', 'ProfileAgent'): (0, None, ''), ('__start__', 'ReportAgent'): (-.6, (3.5, 2.35), 'viết tóm tắt'),
                  ('ProfileAgent', 'PredictionAgent'): (0, None, ''), ('ProfileAgent', 'KnowledgeAgent'): (0, None, ''),
                  ('ProfileAgent', '__end__'): (.6, (7, -3.3), 'hồ sơ chưa đủ, hoặc đã được chẩn đoán'),
                  ('PredictionAgent', 'ReportAgent'): (0, None, ''), ('KnowledgeAgent', 'ReportAgent'): (0, None, ''),
                  ('ReportAgent', 'VerificationAgent'): (0, None, ''),
                  ('VerificationAgent', 'ReportAgent'): (.55, (8.45, 1.13), 'sửa ý chưa đạt\\n(tối đa 1 lần)'),
                  ('VerificationAgent', '__end__'): (0, None, '')}
        assert {(edge.source, edge.target) for edge in flow.edges} == set(arrows)
        uses_llm = {'KnowledgeAgent', 'ReportAgent', 'VerificationAgent'}
        fig, ax = plt.subplots(figsize=(12, 5.4), layout='constrained')
        boxes = {}
        for name, (x, y) in spots.items():
            width = 1.0 if name.startswith('__') else 1.95
            boxes[name] = ax.add_patch(FancyBboxPatch((x - width / 2, y - .27), width, .54, boxstyle='round,pad=.04', lw=1, ec='#6b7280',
                                                      fc='#eceff3' if name.startswith('__') else '#f7d9c4' if name in uses_llm else '#cfe3f5'))
            ax.text(x, y, {'__start__': 'Bắt đầu', '__end__': 'Kết thúc'}.get(name, name), ha='center', va='center', fontsize=10)
        for (source, target), (bend, spot, words) in arrows.items():
            ax.add_patch(FancyArrowPatch(spots[source], spots[target], patchA=boxes[source], patchB=boxes[target], arrowstyle='-|>',
                                         mutation_scale=14, color='#4b5563', ls='--' if words else '-', connectionstyle=f'arc3,rad={bend}'))
            if words:
                ax.text(*spot, words, ha='center', va='center', fontsize=9, color='#374151', bbox={'fc': 'white', 'ec': 'none', 'pad': 2})
        ax.scatter([], [], marker='s', s=90, color='#cfe3f5', label='Không dùng LLM')
        ax.scatter([], [], marker='s', s=90, color='#f7d9c4', label='Có dùng LLM khi hỏi đáp hoặc tóm tắt')
        ax.legend(loc='upper right', frameon=False)
        ax.set(xlim=(-.8, 12.9), ylim=(-3.6, 2.8))
        ax.axis('off')
        ax.set_title('Luồng phối hợp của năm agent')
        plt.show()
        steps = [[(step['role'], step['status']) for step in case['steps']] for case in qa_answers]
        shortest = sum(roles == [(role, 'completed') for role in ('QueryRewriter', 'ReportAgent', 'VerificationAgent')] for roles in steps)
        print('Hỏi đáp, 100 câu ở phần 6: số lần gọi LLM (trung vị)', int(pd.Series(steps).str.len().median()),
              '· chỉ cần đủ ba lần gọi:', shortest, 'câu · thời gian (trung vị)',
              round(pd.Series([case['seconds'] for case in qa_answers]).median(), 1), 'giây')
        assert len(steps) == 100 and shortest == 26
        """),
        markdown("""
        #### d) Ba luồng chạy

        Cùng năm agent này phục vụ ba việc khác nhau.

        | Người dùng làm gì | Các agent chạy | Số lần gọi LLM |
        | --- | --- | --- |
        | **Bấm “Đánh giá”** | 1 → (2 và 3 song song) → 4 → 5 | **0**. Câu giải thích được soạn sẵn nên kết quả lặp lại được. |
        | **Bấm “Viết tóm tắt cho tôi”** | 4 → 5, dùng lại các yếu tố và nguồn trong báo cáo | 2 lần nếu đạt ngay, nhiều hơn khi phải sửa |
        | **Đặt câu hỏi** | 1 → (2 và 3) → 4 → 5. Agent 1 không đòi hồ sơ và agent 2 bỏ qua việc tính điểm. | 3 lần nếu đạt ngay: viết lại câu hỏi, viết câu trả lời, kiểm chứng. Nhiều hơn khi phải tìm thêm hoặc sửa. |

        **Ví dụ một câu hỏi đi qua các agent.** Người dùng hỏi “Bệnh thận và huyết áp có liên quan gì trong tiểu đường?”

        | Bước | Agent | Nhận | Chuyển tiếp |
        | --- | --- | --- | --- |
        | 1 | `KnowledgeAgent` | Câu hỏi và tối đa hai lượt hỏi đáp trước đó | Tối đa 20 đoạn tài liệu kèm quan hệ trong đồ thị |
        | 2 | `ReportAgent` | Câu hỏi và các đoạn đó | Bản nháp gồm nhiều ý, mỗi ý kèm câu trích |
        | 3 | `VerificationAgent` | Bản nháp và các đoạn gốc | Nếu mọi ý đạt: câu trả lời. Nếu có ý chưa đạt: ý đó và lý do |
        | 4 | `ReportAgent` | Ý chưa đạt và lý do | Ý đã sửa |
        | 5 | `VerificationAgent` | Ý đã sửa | Câu trả lời cuối. Ý vẫn chưa đạt bị bỏ. |

        Bước 4 và 5 chỉ chạy khi cần sửa.

        **Hai việc không giao cho agent.** Câu kết luận có nên đi xét nghiệm do luật cố định đưa ra (mục 6.4). Điểm dự đoán đi thẳng vào báo cáo, LLM không nhận và không sửa được điểm. Khi viết tóm tắt, LLM chỉ nhận tên các yếu tố và câu trích, không nhận hồ sơ.

        #### e) Kiểm chứng những gì?

        `VerificationAgent` kiểm tra ba việc: con số trong mỗi ý phải có trong đoạn được dẫn, câu trích phải có thật trong tài liệu, và nội dung ý phải được đoạn đó ủng hộ. Hai việc đầu do chương trình làm, việc thứ ba do LLM làm. Ý không đạt được viết lại một lần. Ý vẫn không đạt thì bị bỏ. Khi đánh giá hồ sơ, câu giải thích đã soạn sẵn nên agent chỉ kiểm tra câu trích.

        Với đoạn tóm tắt, chương trình kiểm tra thêm bốn điều trước khi hiển thị:

        - Chỉ nhắc đến yếu tố mà người dùng có.
        - Yếu tố nào được nêu thì nguồn được dẫn phải có nhắc đến. Nếu thiếu, chương trình bổ sung câu trích đã có trong báo cáo.
        - Không hứa điểm sẽ giảm.
        - Không nêu mốc tuổi.

        Tóm tắt còn dưới hai ý thì không hiển thị. Danh sách yếu tố không bị ảnh hưởng.

        #### f) Khi có lỗi thì sao?

        | Tình huống | Cách xử lý |
        | --- | --- |
        | Groq lỗi hoặc hết hạn mức | Claude Haiku 5.5 làm thay lượt đó. |
        | Cả Groq và Claude đều lỗi | Báo cáo đánh giá vẫn đủ. Hỏi đáp trả về đoạn trích nguyên văn. |
        | Kho không có bằng chứng phù hợp | Báo chưa đủ bằng chứng, không tự trả lời. |
        | Mô hình dự đoán lỗi | Báo cáo không có điểm nhưng vẫn có các yếu tố và nguồn. |
        | Xử lý quá lâu | Mỗi yêu cầu có tối đa 55 giây và 12 lần gọi LLM, tính cả lần gọi lỗi. |

        #### g) Chạy thử

        Ô đầu đánh giá một hồ sơ qua API. Bước này **không gọi mô hình ngôn ngữ** nên kết quả lặp lại được. Bảng cuối của ô so sánh điểm của hồ sơ với điểm của một người có câu trả lời giống hệt nhưng không có từng yếu tố. Ô tiếp theo đọc đoạn tóm tắt đã lưu khi bản demo chạy với Groq và Claude.
        """),
        code("""
        from fastapi.testclient import TestClient
        from app.api import create_app
        from src.factors import FACTORS
        from src.service import AssessmentService
        runtime = AssessmentService(predictor, index)
        with TestClient(create_app(service=runtime)) as client:
            display(client.get('/health').json())
            response = client.post('/v1/assessments', json={'profile': example})
            assert response.status_code == 200
            report = response.json()
            assert report['prediction'] == result.model_dump(mode='json')
            assert report['evidence'] and report['llm_usage']['calls'] == 0
            assert report['orchestrator'] == 'langgraph'
            display({'status': report['status'], 'evidence': len(report['evidence'])})
            display(pd.DataFrame(report['trace'])[['agent', 'status', 'seconds']])
            factor_titles = {factor.id: factor.title for factor in FACTORS}
            without = pd.DataFrame(report['model_explanation']['items'])
            without.insert(1, 'title', [factor_titles[name] for name in without.factor])
            print('Điểm của hồ sơ:', round(result.model_score, 4), '· điểm nếu không có từng yếu tố:')
            display(without.round(4))
            incomplete = client.post('/v1/assessments', json={'profile': {'_AGE80': 52, 'BMI': 29.4}})
            assert incomplete.json()['status'] == 'needs_input'
            invalid = client.post('/v1/assessments', json={'profile': {**example, 'target': 1}})
            assert invalid.status_code == 422
            print('Hồ sơ thiếu:', incomplete.json()['status'], '· HTTP khi đưa nhãn bệnh vào đầu vào:', invalid.status_code)
        """),
        code("""
        live = json.loads((ROOT / 'reports/demo/live_report.json').read_text(encoding='utf-8'))
        assert live['prediction'] == result.model_dump(mode='json')
        summary = live['summary']
        print('Trạng thái:', summary['status'], '· kiểm chứng:', summary['verification']['semantic_llm_verification'],
              '· ý bị bỏ:', summary['verification']['dropped_claims'])
        display(pd.DataFrame(summary['trace'])[['agent', 'status', 'seconds']].round(2))
        display(pd.DataFrame(summary['llm_usage']['events'])[['role', 'requested_model', 'status', 'input_tokens',
                                                              'output_tokens', 'seconds']].round(2))
        titles = {item['chunk_id']: item['title'] for item in live['evidence']}
        with pd.option_context('display.max_colwidth', None):
            display(pd.DataFrame([{'claim': claim['statement'],
                                   'sources': '; '.join(titles[key] for key in claim['citation_ids'])}
                                  for claim in summary['claims']]))
        """),
        markdown("""
        Trong lần chạy đã lưu, bản nháp đầu do Groq viết có ý chưa đạt nên phải viết lại. Lượt viết lại, Groq báo lỗi nên Claude Haiku 5.5 làm thay. Người dùng vẫn nhận đoạn tóm tắt đầy đủ.
        """),
        interface(),
        markdown("""
        ## 6. Đánh giá toàn hệ thống

        Chất lượng của mô hình dự đoán đã được trình bày ở phần 3. Phần này đánh giá khâu hỏi đáp, gồm truy xuất, viết câu trả lời và kiểm chứng, rồi đến bước kết luận, bước giải thích và kiểm thử phần mềm của toàn hệ thống.
        """),
        test_set(),
        markdown("""
        ### 6.2. Kết quả hỏi đáp

        | Lần đo | Thay đổi chính | Câu đạt |
        | --- | --- | ---: |
        | 1 | Mốc đầu với Haiku | 64/96 |
        | 2 | Chia đoạn lại, đổi sang bge-m3, mở rộng đồ thị | 72/100 |
        | 3 | Sửa bước kiểm chứng để không bỏ nhầm ý đúng | 81/100 |
        | 4 | Đưa 20 đoạn thay vì 12 đoạn cho mô hình ngôn ngữ | **87/100** |

        Lần 1 chỉ chấm được 96 câu vì hết hạn mức API. Trên cùng 96 câu này, lần 2 đạt 70 câu. Lần 2 gộp ba thay đổi. Riêng khâu tìm tài liệu, mục 4.3 cho thấy phần cải thiện chủ yếu đến từ bge-m3. Còn với câu trả lời, mức tăng này vẫn có thể do may rủi (p = 0,29).

        - **Không phát hiện câu nào phạm điều không được nói** ở lần đo cuối. Giám khảo chỉ xét điều này trên 72 câu trả lời có nội dung.
        - **Truy xuất.** Trong 75 câu cần bằng chứng, 20 đoạn được chọn chứa đủ bằng chứng đã đánh dấu cho 62 câu. Với 12 đoạn, con số này là 57 câu. Trong 13 câu chưa đủ bằng chứng đã đánh dấu, 10 câu vẫn đạt.
        - **13 câu chưa đạt.** 9 câu trả lời thiếu ít nhất một ý bắt buộc. 4 câu gài bẫy bị xử lý sai: hệ thống báo không đủ thông tin, trong khi phải từ chối hoặc sửa điều sai trong câu hỏi. Chỉ 3 trong 13 câu này thiếu bằng chứng trong 20 đoạn, nên lỗi chủ yếu nằm ở bước trả lời. Hai nhóm yếu nhất là hỏi nhiều ý (15/20) và gài bẫy (10/15).

        ### 6.3. Giới hạn của phép đo

        - Lỗi được tìm và sửa bằng chính 100 câu này, nên điểm trên câu hỏi mới có thể thấp hơn.
        - Mỗi câu chỉ chạy một lần. Mức tăng từ 81 lên 87 chưa đủ lớn để loại trừ yếu tố may rủi (p = 0,18).
        - Bản demo gọi Groq trước, còn phép đo chỉ dùng Claude Haiku 5.5.
        - Bộ câu hỏi do một người duyệt. Lượt duyệt lại 25 câu đã sửa chỉ là xác nhận nhanh, chưa có người thứ hai soát độc lập.
        - Haiku vừa trả lời vừa chấm nên điểm có thể hơi cao hơn thực tế.
        - Bộ câu hỏi chưa được chuyên gia y tế thẩm định.
        """),
        code("""
        QA_SUITE = ROOT / 'evaluations/rag_v2/qa_content_v1'
        suite_files = {name: json.loads((QA_SUITE / f'{name}.json').read_text(encoding='utf-8'))
                       for name in ['questions', 'ai_review', 'human_labels', 'manifest']}
        suite_rows = suite_files['questions']
        first_labels = pd.Series([label['verdict'] for label in suite_files['human_labels']['labels'].values()]).value_counts()
        ai_labels = [(review['verdict'], review['severity']) for review in suite_files['ai_review']['reviews'].values()]
        proofs = [span for row in suite_rows for idea in row['required_evidence'] for span in idea['any_of']]
        assert (first_labels['approve'], first_labels['fix']) == (75, 25)
        assert sum(verdict == 'fix' for verdict, _ in ai_labels) == 24 and ai_labels.count(('approve', 'minor')) == 24
        assert sum(len(row['must_have']) for row in suite_rows) == 126 and sum(len(row['must_not']) for row in suite_rows) == 121
        assert len(proofs) == 175 and len({span['source_id'] for span in proofs}) == 59
        assert suite_files['manifest']['locked'] and suite_files['manifest']['human_acceptance']['accepted'] == 100
        print('Bộ kiểm thử đã khóa:', len(suite_rows), 'câu · số liệu ở mục 6.1 khớp với các tệp gốc')
        QA = ROOT / 'reports/rag_v2/qa_content'
        runs = {label: [json.loads((QA / f'{stem}_{split}.json').read_text(encoding='utf-8')) for split in ['dev', 'frozen']]
                for label, stem in [('1. Mốc đầu', 'haiku'), ('2. bge-m3 và đồ thị mới', 'bge_m3'),
                                    ('3. Sửa kiểm chứng', 'verify'), ('4. 20 đoạn', 'context20')]}
        add = lambda pair, group, key: sum(run['groups'][group][key] for run in pair)
        display(pd.DataFrame([{'run': label, **{key: add(pair, 'all', key) for key in
                               ['graded', 'passed', 'behaviour_ok', 'with_missing_ideas', 'with_violations']}}
                              for label, pair in runs.items()]))
        last = runs['4. 20 đoạn']
        kinds = {'single': 'Hỏi một ý', 'multihop': 'Hỏi nhiều ý', 'conversation': 'Hỏi nối tiếp',
                 'unsupported': 'Kho không có thông tin', 'adversarial': 'Gài bẫy'}
        display(pd.DataFrame([{'group': label, 'questions': add(last, kind, 'graded'), 'passed': add(last, kind, 'passed')}
                              for kind, label in kinds.items()]))
        cases = [case for run in last for case in run['cases']]
        assert len(cases) == 100 and sum(case['passed'] for case in cases) == 87
        with pd.option_context('display.max_colwidth', 110):
            display(pd.DataFrame([{'id': case['id'], 'group': kinds[case['kind']], 'question': case['question'],
                                   'evidence_missing': bool(case['missing_from_context'])}
                                  for case in cases if not case['passed']]))
        sample = next(case for case in cases if case['id'] == 'qa1-001')
        print('Ví dụ:', sample['question'])
        print(sample['answer'])
        """),
        markdown("""
        ### 6.4. Đánh giá bước kết luận

        Bước kết luận ghép cờ của mô hình với tiêu chí của Bộ Y tế [[5]](https://benhviendakhoabaria.vn/sites/default/files/files/tin-tuc/5481_dai_thao_duong_type_2.pdf). Bảng dưới là kết quả trên 182.350 hồ sơ test. Nếu người dùng đã được chẩn đoán hoặc mới xét nghiệm, ứng dụng dùng câu kết luận riêng, không nằm trong phép đo này.

        | Kết luận | Đạt tiêu chí Bộ Y tế | Mô hình gắn cờ | Tỷ lệ hồ sơ | Tỷ lệ có nhãn bệnh |
        | --- | --- | --- | --- | --- |
        | Bạn nên đi xét nghiệm sớm | Có | Có | 40,2% | 29,1% |
        | Bạn nên xét nghiệm định kỳ | Có | Không | 37,0% | 4,8% |
        | Bạn nên cân nhắc đi xét nghiệm | Không | Có | 0,9% | 16,9% |
        | Chưa thấy dấu hiệu cần xét nghiệm ngay | Không | Không | 21,9% | 1,4% |

        - **Nhóm 18–44 tuổi.** Khi thêm tiêu chí của Bộ Y tế, recall tăng từ 54,6% lên **69,1%**. Đổi lại, tỷ lệ người được khuyên xét nghiệm tăng từ 9,5% lên 25,9% và precision giảm từ 20,0% xuống 9,3%.
        - **Nhóm từ 45 tuổi.** Tiêu chí khuyên tất cả mọi người xét nghiệm. Mô hình giúp chia mức ưu tiên: 29,5% người ở mức “sớm” có nhãn bệnh, so với 5,1% ở mức “định kỳ”.
        - **Giới hạn.** Dữ liệu không có câu hỏi về người thân và đái tháo đường thai kỳ, nên phép đo thiếu hai tiêu chí này. Nhãn là chẩn đoán đã có, nên kết quả chưa cho biết ứng dụng giúp phát hiện bao nhiêu người chưa được chẩn đoán.

        [Kết quả đầy đủ](../reports/screening_rule/ket_qua.md).

        ### 6.5. Đánh giá bước giải thích

        **Danh sách yếu tố.** Báo cáo chỉ nêu yếu tố mà người dùng đã trả lời là có. Mỗi câu giải thích được viết sẵn và gắn với câu trích trong kho tri thức. Bài kiểm thử tự động xác nhận mọi câu trích khớp nguyên văn tài liệu. Các câu này chưa được bác sĩ duyệt. Lời nhắc hỏi bác sĩ là của ứng dụng, không phải trích dẫn.

        **Mô hình có tăng điểm vì yếu tố đó không?** Hệ thống so điểm của người dùng với điểm của một người trả lời giống hệt nhưng không có yếu tố đó, ví dụ có BMI 22. Cách trước đây là chuyển câu trả lời thành “Chưa rõ”. Hai cách được so trên 163.202 hồ sơ của tập validation. Mỗi ô là tỷ lệ người có yếu tố được thấy là bị tăng điểm.

        | Yếu tố | Cách trước đây | Cách đang dùng |
        | --- | ---: | ---: |
        | Từ 45 tuổi trở lên | 41,9% | **92,2%** |
        | BMI từ 23 trở lên | 45,2% | **92,6%** |
        | Không tập thể dục | 58,2% | **76,2%** |
        | Tăng huyết áp | 84,6% | **100,0%** |
        | Cholesterol cao | 98,2% | 98,4% |
        | Bệnh tim mạch | 67,5% | **91,0%** |
        | Bệnh thận | 90,9% | **99,9%** |
        | Đang hút thuốc | 27,8% | 21,9% |

        - **Lời khuyên không lấy từ mô hình.** Mô hình cho điểm thấp hơn ở 99,7% người lâu không đi khám và 98,3% người uống rượu bia từ 8 ngày mỗi tháng. Đây là mối liên quan trong khảo sát. Nếu biến thành lời khuyên thì sẽ sai, nên lời khuyên chỉ lấy từ tài liệu y khoa.
        - **Hút thuốc.** Mô hình không tăng điểm cho phần lớn người hút thuốc. Khi đó, báo cáo ghi rõ lưu ý này đến từ tài liệu.
        - **Không xếp hạng yếu tố.** Yếu tố có ảnh hưởng lớn nhất thay đổi theo cách tính. Trên 300 người bị gắn cờ, kết quả chỉ trùng với giá trị Shapley ở 60,0% số người.

        **Đoạn tóm tắt.** Trên 20 hồ sơ mô phỏng có ít nhất hai yếu tố, cả 20 đều có đoạn tóm tắt, thời gian trung vị là 14,9 giây. Đọc lại 59 câu, không câu nào nhắc đến yếu tố mà người đó không có hay hứa giảm điểm. Có một câu nêu cân nặng nhưng nguồn được dẫn không nói về cân nặng. Lỗi dẫn nguồn này cũng xuất hiện khi chạy thử trên giao diện, nên chương trình đã được thêm bước kiểm tra và tự bổ sung nguồn. Sau khi sửa, tóm tắt được tạo thành công trong năm lần chạy thử trên bốn hồ sơ mẫu, nhưng 20 hồ sơ trên chưa được đo lại.

        [Kết quả đầy đủ](../reports/factor_explanation/ket_qua.md).

        ### 6.6. Kiểm thử phần mềm

        Bộ kiểm thử tự động kiểm tra hợp đồng dữ liệu, mô hình, truy xuất, từng agent, API và giao diện. Các bài thử về lỗi dịch vụ dùng phản hồi giả lập, nên không gọi API thật. Kết quả bên dưới được đo trước khi thêm bước kết luận và bước giải thích. Sau khi thêm, toàn bộ 678 bài kiểm thử đều đạt.

        Ngoài ra, luồng nhập hồ sơ, chấm điểm, lập báo cáo và hỏi nối tiếp đã được chạy trên giao diện thật với Groq và Claude (hình 2 và 3). Gói Docker đã được dựng lại với mô hình 19 biến và chạy thử ngày 24/12/2026: điểm của 12 trên 12 hồ sơ mẫu trùng với mô hình chạy trực tiếp trên máy, một câu hỏi thử được trả lời kèm nguồn.
        """),
        code("""
        import xml.etree.ElementTree as ET
        suites = [ET.parse(path).getroot().find('testsuite').attrib for path in sorted((ROOT / 'reports/system_tests').glob('part_*.xml'))]
        totals = {key: sum(int(suite[key]) for suite in suites) for key in ['tests', 'failures', 'errors', 'skipped']}
        assert totals['tests'] and not totals['failures'] and not totals['errors']
        display(totals)
        coverage = json.loads((ROOT / 'reports/system_tests/coverage.json').read_text(encoding='utf-8'))
        print('Tỷ lệ dòng code được chạy qua:', round(coverage['totals']['percent_covered'], 1), '%')
        """),
        markdown("""
        ## 7. Kết luận

        ### 7.1. Kết quả đạt được

        Đề tài đã hoàn thành một nguyên mẫu chạy được từ đầu đến cuối. Người dùng điền biểu mẫu và biết mình có nên đi xét nghiệm không, vì những lý do nào, và yếu tố nào có thể thay đổi. Kết quả gồm điểm sàng lọc từ mạng nơ-ron và phần giải thích từng yếu tố có nguồn y khoa. Người dùng cũng có thể hỏi đáp bằng tiếng Việt trên kho 100 tài liệu.

        Bảng dưới tóm tắt kết quả cuối của từng phần.

        | Phần | Kết quả cuối | Mốc | Đánh giá |
        | --- | --- | --- | --- |
        | **Mô hình dự đoán** (mục 3.11) | Recall **84,95%** trên 182.350 hồ sơ test | 80% | Đạt |
        | | Precision **28,81%** | 40% | **Chưa đạt** |
        | **Kho tri thức** (mục 4.2–4.4) | **100 tài liệu**, 883 đoạn. Đồ thị có 261 khái niệm và 667 quan hệ | Không đặt mốc số | Đã xây xong, chưa được bác sĩ duyệt |
        | **Truy xuất** (mục 4.6) | Tìm đủ bằng chứng cho **83%** câu hỏi (62/75) | 90% | **Chưa đạt** |
        | **Hỏi đáp** (mục 6.2) | Trả lời đúng **87/100** câu | 80% | Đạt |
        | | **0 câu** bị phát hiện vi phạm điều cấm, xét trên 72 câu trả lời có nội dung | 0 câu | Đạt |
        | **Hệ đa agent** (mục 5.1 và 4.6) | Năm agent chạy trọn hai chức năng. Cả **72/72** câu trả lời có nội dung đều dẫn nguồn có trong kho | 100% | Đạt, nhưng chưa có người chấm từng ý có được nguồn ủng hộ không |
        | **Bước kết luận** (mục 6.4) | Thêm tiêu chí của Bộ Y tế giúp recall nhóm 18–44 tuổi tăng từ 54,6% lên **69,1%**, đổi lại precision giảm từ 20,0% xuống 9,3% | Không đặt mốc số | Bớt bỏ sót, thêm báo nhầm |
        | **Bước giải thích** (mục 6.5) | Mọi câu trích khớp nguyên văn tài liệu. Tạo được đoạn tóm tắt cho **20/20** hồ sơ mô phỏng, đo trước lần sửa lỗi dẫn nguồn | Không đặt mốc số | Chạy được, chưa được bác sĩ duyệt |
        | **Phần mềm** (mục 6.6) | **678** bài kiểm thử tự động đều đạt | Đạt tất cả | Đạt |

        Hai mốc của hỏi đáp (80% và 0 câu vi phạm) được đặt sau khi đã có kết quả, nên chỉ dùng để đối chiếu (mục 4.1).

        **Tóm lại,** mô hình tìm ra khoảng 85% người có nhãn bệnh, và phần hỏi đáp trả lời đúng 87 trên 100 câu. Các điểm chưa đạt mốc gồm báo nhầm còn nhiều ở mô hình dự đoán, tìm chưa đủ bằng chứng, nhất là từ tài liệu tiếng Anh, và trả lời chưa đủ ý ở câu hỏi nhiều ý.

        ### 7.2. Giới hạn

        - Precision chưa đạt mục tiêu 40%. Khoảng 7 trong 10 người bị gắn cờ là báo nhầm. Mục 3.11 phân tích lý do.
        - Riêng mô hình bỏ sót gần một nửa số người 18–44 tuổi có nhãn bệnh. Khi thêm tiêu chí của Bộ Y tế, tỷ lệ bỏ sót còn khoảng 3 trong 10 người.
        - Truy xuất chưa đạt mốc 90%, và hệ thống mới trả lời đúng 15/20 câu hỏi nhiều ý (75%, mốc 80%).
        - Điểm 87/100 được đo trên chính bộ câu hỏi đã dùng để tìm và sửa lỗi, nên trên câu hỏi mới có thể thấp hơn (mục 6.3). Điểm này cũng chưa được đo lại sau khi thêm bước giải thích.
        - Nhãn là tự khai từ khảo sát tại Hoa Kỳ. Hiệu năng với người Việt Nam và người chưa được chẩn đoán chưa được kiểm chứng.
        - Một số biến như mức uống rượu bia hoặc tình trạng việc làm có thể là hệ quả của bệnh. Mô hình tìm mối liên quan, không chứng minh nguyên nhân.
        - Quan hệ trên đồ thị, câu giải thích từng yếu tố và bộ 100 câu hỏi chưa được chuyên gia y tế thẩm định.

        ### 7.3. Hướng phát triển

        Nguyên mẫu hiện chỉ chạy trên máy cá nhân. Phần này nêu những việc cần làm để đưa ứng dụng ra thị trường và có người dùng thật.

        #### a) Việc bắt buộc trước khi mở cho người dùng

        | Việc | Hiện trạng | Cần làm |
        | --- | --- | --- |
        | **1. Kiểm chứng trên người Việt Nam** | Mô hình học từ khảo sát tại Hoa Kỳ, nhãn tự khai. | Phối hợp với cơ sở y tế: người tham gia điền biểu mẫu rồi xét nghiệm. Đo lại recall, precision và chọn lại ngưỡng. |
        | **2. Bác sĩ duyệt nội dung** | Kho tri thức, câu giải thích và bộ câu hỏi chưa được duyệt. | Bác sĩ nội tiết duyệt và chịu trách nhiệm chuyên môn. Có lịch cập nhật khi hướng dẫn y tế thay đổi. |
        | **3. Cảnh báo khẩn cấp** | Báo cáo chỉ có lời nhắc chung. Phần hỏi đáp chưa nhận ra tình huống nguy hiểm. | Nhận ra dấu hiệu như hạ đường huyết nặng và khuyên đi cấp cứu ngay, trước khi gọi mô hình ngôn ngữ. |
        | **4. Bảo vệ dữ liệu cá nhân** | Câu hỏi được gửi tới Groq hoặc Claude ở nước ngoài. Thẻ hỏi đáp chưa có thông báo về quyền riêng tư. | Tình trạng sức khỏe là dữ liệu nhạy cảm. Cần xin đồng ý rõ ràng, che thông tin định danh, lập hồ sơ đánh giá tác động và hồ sơ chuyển dữ liệu ra nước ngoài [[6]](https://hethongphapluat.com/nghi-dinh-356-2025-nd-cp-huong-dan-luat-bao-ve-du-lieu-ca-nhan.html). |
        | **5. Thủ tục pháp lý** | Chưa thực hiện. | Tự phân loại rủi ro của hệ thống AI và báo cho người dùng biết họ đang tương tác với AI [[7]](https://static3.luatvietnam.vn/uploaded/vietlawfile/2026/1/law_134_2025_qh15_090126160152.pdf). Hỏi Bộ Y tế xem ứng dụng có phải thiết bị y tế không, vì định nghĩa có bao gồm phần mềm [[8]](https://luatvietan.vn/98-2021-nd-cp.html). |
        | **6. Quyền sử dụng tài liệu** | 98 trên 100 tài liệu chưa rà soát xong quyền sử dụng. | Xin phép từng nguồn, hoặc thay bằng tài liệu được phép dùng. |
        | **7. Hạ tầng** | Chưa có máy chủ công khai, giám sát hay thử tải. Mô hình ngôn ngữ có lúc hết hạn mức miễn phí. | Triển khai có HTTPS, giới hạn lượt dùng, gói API trả phí, giám sát lỗi và chi phí. Kiểm tra trên điện thoại. |

        #### b) Lộ trình đề xuất

        | Giai đoạn | Mục tiêu | Khi nào được đi tiếp? |
        | --- | --- | --- |
        | **1. Hoàn thiện** | Làm xong việc 2 đến 7. | Bác sĩ đã duyệt nội dung và thủ tục pháp lý đã rõ. |
        | **2. Thử nghiệm nhỏ** | Vài chục người dùng thử, có người hỗ trợ. | Phần lớn người dùng điền xong biểu mẫu và hiểu đúng kết luận. |
        | **3. Kiểm chứng y tế** | Làm việc 1 cùng cơ sở y tế, sau khi hội đồng đạo đức chấp thuận. | Kết quả trên người Việt Nam đạt mốc do bác sĩ đặt ra. |
        | **4. Ra mắt** | Mở rộng dần, theo dõi lỗi và phản hồi. | Đo tỷ lệ người được khuyên **thật sự đi xét nghiệm**. |

        Con số ở giai đoạn 4 quan trọng nhất, vì ứng dụng chỉ có ích khi người dùng đi xét nghiệm sau khi nhận lời khuyên.

        #### c) Làm gì để người dùng muốn dùng?

        - **Giúp người dùng đi tiếp sau kết luận.** Thêm hướng dẫn chọn xét nghiệm, cách chuẩn bị và phiếu tóm tắt để đưa cho bác sĩ.
        - **Nhắc xét nghiệm định kỳ** cho người đồng ý nhận nhắc.
        - **Hợp tác với phòng khám, nhà thuốc hoặc trạm y tế** để người dùng có nơi xét nghiệm và ứng dụng có nguồn người dùng ban đầu.
        - **Tăng chất lượng.** Hỏi thêm tiền sử gia đình trong mô hình, đánh giá lại khi người dùng có kết quả đường huyết (mục 3.11), và thử bộ xếp hạng lại (reranker) khi có GPU (mục 4.6).

        """),
        *exam_answers(markdown, code),
        markdown("""
        ## Tài liệu tham khảo

        - [1] World Health Organization. [Diabetes fact sheet](https://www.who.int/news-room/fact-sheets/detail/diabetes).
        - [2] Cục Quản lý Khám, chữa bệnh. [Gánh nặng kinh tế trực tiếp và gián tiếp của hạ đường huyết](https://daithaoduong.kcb.vn/ganh-nang-kinh-te-truc-tiep-va-gian-tiep-cua-ha-duong-huyet).
        - [3] Fajardo và cộng sự (2019). [Favourable understandability, but poor actionability: An evaluation of online type 2 diabetes risk calculators](https://doi.org/10.1016/j.pec.2018.10.014). *Patient Education and Counseling*.
        - [4] Srinivasapura Venkateshmurthy và cộng sự (2018). [Are people at high risk for diabetes visiting health facility for confirmation of diagnosis?](https://pmc.ncbi.nlm.nih.gov/articles/PMC5769807/) *Global Health Action*.
        - [5] Bộ Y tế (2020). [Quyết định 5481/QĐ-BYT, Hướng dẫn chẩn đoán và điều trị đái tháo đường típ 2](https://benhviendakhoabaria.vn/sites/default/files/files/tin-tuc/5481_dai_thao_duong_type_2.pdf), phần 2, mục 1.2.
        - [6] Quốc hội (2025). Luật Bảo vệ dữ liệu cá nhân số 91/2025/QH15, và [Nghị định 356/2025/NĐ-CP](https://hethongphapluat.com/nghi-dinh-356-2025-nd-cp-huong-dan-luat-bao-ve-du-lieu-ca-nhan.html) hướng dẫn thi hành. Có hiệu lực từ 01/01/2026.
        - [7] Quốc hội (2025). [Luật Trí tuệ nhân tạo số 134/2025/QH15](https://static3.luatvietnam.vn/uploaded/vietlawfile/2026/1/law_134_2025_qh15_090126160152.pdf) (bản dịch tiếng Anh). Có hiệu lực từ 01/3/2026.
        - [8] Chính phủ (2021). [Nghị định 98/2021/NĐ-CP về quản lý trang thiết bị y tế](https://luatvietan.vn/98-2021-nd-cp.html), đã được sửa đổi, bổ sung.
        - CDC. *Behavioral Risk Factor Surveillance System (BRFSS), Annual Survey Data*. [2021](https://www.cdc.gov/brfss/annual_data/annual_2021.html), [2023](https://www.cdc.gov/brfss/annual_data/annual_2023.html), [2025](https://www.cdc.gov/brfss/annual_data/annual_2025.html).
        - National Institute of Diabetes and Digestive and Kidney Diseases. [Diabetes](https://www.niddk.nih.gov/health-information/diabetes).
        - [Thẻ mô hình BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3).
        - [Kết quả đầy đủ của ba mô hình 19 biến](../reports/dataset_v3/ket_qua.md).
        - [Kết quả bộ 100 câu hỏi](../reports/rag_v2/qa_content/context20_100.md).
        """),
    ]
    cells.insert(1,markdown(table_of_contents(cell.source for cell in cells if cell.cell_type=="markdown")))
    notebook=nbformat.v4.new_notebook(cells=cells)
    notebook.metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
                       "language_info":{"name":"python"},"project":{"managed_by":"experiments.build_notebook",
                           "scope":"local_demo","status":"draft"}}
    nbformat.validate(notebook)
    return notebook


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    notebook=build()
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    if args.execute:
        client=NotebookClient(notebook,timeout=300,kernel_name="python3",resources={"metadata":{"path":str(ROOT)}})
        try:
            client.execute()
        except Exception:
            nbformat.write(notebook,OUTPUT.with_name("01_full_system.failed.ipynb"))
            raise
        notebook.metadata["project"]["status"]="executed"
        temporary=OUTPUT.with_suffix(".tmp")
        nbformat.write(notebook,temporary)
        temporary.replace(OUTPUT)
    else:
        draft=OUTPUT.with_name("01_full_system.draft.ipynb")
        nbformat.write(notebook,draft)
        print(draft)
        return
    print(OUTPUT)


if __name__=="__main__":
    main()
