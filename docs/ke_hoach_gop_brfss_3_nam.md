# Gộp BRFSS 2021, 2023 và 2025 để kiểm tra lợi ích của dữ liệu lịch sử

**Quyết định chia tập.** Tạo phiên bản train nhiều năm. Cố định thành viên validation và test theo cách chia BRFSS 2025 đang có trong `reports/brfss_2025_binary.json`. Chỉ xuất lại các tập 2025 nếu cần căn chỉnh danh sách cột. Các số lượng dưới đây là số hồ sơ sau lọc nhãn, trước thử nghiệm nhiều năm.

| Tập 2025 hiện tại | Số hồ sơ | Sử dụng |
|---|---:|---|
| Train | 252.368 | Đối chứng một năm và thành phần 2025 trong train ba năm |
| Validation | 49.950 | So sánh các phương án theo cùng tiêu chí |
| Test | 50.387 | Chấm phương án đã chốt, ghi rõ đây là mốc đối chiếu đã xem kết quả |

## Chuẩn hóa trước khi nối dòng

1. Lấy tệp khảo sát cá nhân cùng codebook của từng năm. Ghi phiên bản, URL, mã băm, số dòng đọc được. Đối chiếu tên biến, nội dung câu hỏi, nhóm được hỏi, mã trả lời, đơn vị và cách tính. Một số câu hỏi luân phiên giữa các năm và các bang có thể chọn module riêng. [Bảng hỏi CDC](https://www.cdc.gov/brfss/questionnaires/), [dữ liệu 2021](https://www.cdc.gov/brfss/annual_data/annual_2021.html), [dữ liệu 2023](https://www.cdc.gov/brfss/annual_data/annual_2023.html).
2. Giữ nhãn chẩn đoán tự khai của BRFSS. Ánh xạ theo ý nghĩa câu trả lời từng năm về quy tắc 2025: `1` là khai được chẩn đoán đái tháo đường; `0` là trả lời không hoặc khai tiền đái tháo đường. Loại chỉ mắc khi mang thai, không rõ, từ chối và thiếu nhãn. Các trường tạo nhãn và các câu chỉ hỏi người đã được chẩn đoán phải nằm ngoài X.
3. Khởi đầu từ 11 đặc trưng của mô hình cũ, chỉ giữ các biến tương đương qua ba codebook. Nếu một biến thiếu cả năm hoặc khác định nghĩa, chọn tập cột chung và áp dụng cho tất cả các lượt, kể cả đối chứng 2025. Nếu cần so sánh 27 biến, làm thí nghiệm thứ hai sau khi kiểm tra độ phủ. Giữ riêng trường hợp bỏ qua theo nhánh câu hỏi khi có ý nghĩa; xử lý các mã không biết/từ chối theo từng biến. Mọi phép học trung vị, mã hóa, chuẩn hóa lấy từ train của lượt tương ứng.
4. Lưu `survey_year`, `_STATE`, số thứ tự bản ghi trong tệp nguồn và trọng số khảo sát làm metadata. Kiểm tra khóa nguồn theo năm, các bản ghi nhập lặp, phân bố nhãn, độ thiếu theo năm/bang, số ca dương tính 18–44. Các dòng có cùng câu trả lời vẫn có thể thuộc người khác nhau. Chỉ số chính tính trên hồ sơ như các vòng trước. Phân tích suy rộng dân số phải dùng thiết kế khảo sát và trọng số phù hợp cho dữ liệu gộp. [Hướng dẫn CDC](https://www.cdc.gov/brfss/annual_data/2023/pdf/Complex-Sampling-Weights-and-Preparing-Module-Data-for-Analysis-2023-508.pdf).

## Phân bổ địa bàn qua mọi năm

Dùng danh sách bang train, validation và test đã lưu trong báo cáo 2025. Chỉ đưa bản ghi 2021/2023 thuộc **danh sách bang train** vào tập huấn luyện. Các bang validation/test năm 2025 không được góp hồ sơ train từ năm cũ. Phần 2025 giữ đúng thành viên của từng tập. Kiểm tra giao các tập bang bằng rỗng, số dòng theo năm, tính duy nhất khóa nguồn và nhãn, thứ tự, số dòng của hai tập đánh giá. Diện bao phủ bang khác nhau giữa các năm cần được ghi trong báo cáo.

## Thí nghiệm dùng chung validation và test 2025

| Lượt | Phiên bản train | Câu hỏi |
|---|---|---|
| A | 2025 | Tái lập mốc hiện tại trên tập cột chung |
| B | 2023 | Đối chứng dùng dữ liệu quá khứ |
| C | 2021 + 2023 | Thêm 2021 có tốt hơn B khi dự đoán một năm sau giai đoạn train? |
| D | 2021 + 2023 + phần train 2025 | D có tốt hơn A khi bổ sung hai năm lịch sử vào mô hình đang dùng? |

Cả bốn lượt dùng HGB cùng cấu hình, hệ số 1,5 cho ca dương tính trẻ. Học bộ hiệu chỉnh và chọn ngưỡng từ dự đoán ngoài mẫu trong train, giữ các hồ sơ cùng bang trong cùng fold qua mọi năm. Dùng cùng quy tắc chọn precision cao nhất với recall ngoài mẫu ≥80%. Trên validation, báo đồng thời precision và recall tại ngưỡng đã khóa, AP, recall và precision 18–44, Brier so với điểm hằng lấy từ train. So sánh D–A và C–B trên cùng người đánh giá, báo khoảng bootstrap ghép cặp theo bang. Nếu D tăng precision nhưng recall xuống dưới 80%, ghi rõ đánh đổi. Nếu muốn tách tác dụng của số dòng với tác dụng của việc trộn thời kỳ, thêm đối chứng lấy mẫu từ D bằng số dòng của A.

Chỉ công bố đạt 80%/40% khi cùng một mô hình, một ngưỡng và một tập đạt cả hai chỉ số. Tập 2025 đã được xem trong các vòng trước. Để xác nhận độc lập cho mô hình cuối, cần một đợt khảo sát hoặc nhóm đánh giá chưa tham gia phát triển.

**Đầu ra dự kiến** nằm ở `data/processed/brfss_multiyear/`, gồm train theo năm với schema chung, bảng phân bổ nguồn, danh sách cột và hai tập đánh giá 2025. Tệp nguồn và các CSV hiện tại là mốc để tái lập. Bước kế tiếp là lập bảng đối chiếu biến và đếm hồ sơ hợp lệ trước lần fit đầu tiên.

## Kết quả kiểm tra schema

Đã đọc XPT của ba năm và codebook, xác nhận cả 11 biến gốc dùng chung được. Bộ 27 biến có 22 biến trùng tên với câu hỏi tương đương. SLEPTIM1 thiếu ở 2021/2023, hai tổng rau/quả thiếu ở 2023. Các biến uống nhiều rượu và thuốc huyết áp cần ánh xạ có giải thích về thay đổi công thức/câu hỏi. [Báo cáo đầy đủ](../reports/brfss_feature_audit/ket_qua_doi_chieu.md) và [schema 11/22 biến](../reports/brfss_feature_audit/common_schema.json) là đầu vào cho bước gộp. Tổng số hồ sơ đủ điều kiện nhãn ba năm là 1.215.691 trước giới hạn địa bàn train.
