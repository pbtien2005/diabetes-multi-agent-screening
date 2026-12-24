# Kế hoạch bước 3: Giải thích theo từng yếu tố của người dùng

Trạng thái: **đã làm xong theo phương án C** ngày 24/12/2026. Phần dưới là kế hoạch ban đầu, giữ lại để tham khảo.

Khác với kế hoạch:

- Chọn phương án C thay vì A: danh sách yếu tố dùng câu soạn sẵn, thêm nút **Viết tóm tắt cho tôi** do mô hình ngôn ngữ viết và được kiểm chứng.
- Số liệu ở mục 2 và 3 là đo thử trên mẫu nhỏ. Số liệu chính thức trên 163.202 hồ sơ nằm ở [kết quả đo](../reports/factor_explanation/ket_qua.md).
- `ProfileAgent` tìm các yếu tố của người dùng, nên cũng có việc mới.
- Yếu tố cholesterol cao không dùng nguồn `mlp_a1c_test`, vì đoạn đó chỉ nói về người dưới 45 tuổi. Nguồn thay thế là `mlp_cholesterol` và `who_hearts_d_pdf`.
- Có thêm yếu tố "lần xét nghiệm trước cao hơn bình thường", tổng cộng 11 yếu tố.

## 1. Mục tiêu

Báo cáo (mục 1.3) hứa bước 3 trả lời ba câu:

1. Yếu tố nào của tôi đáng lưu ý?
2. Tài liệu y khoa nói gì về yếu tố đó?
3. Yếu tố nào tôi có thể thay đổi?

Không làm trong bước này: gợi ý xét nghiệm cụ thể và phiếu cho bác sĩ (bước 4, sau đó đã bỏ khỏi phạm vi), huấn luyện lại mô hình.

## 2. Vì sao phần hiện tại chưa đạt

Đo trên 4.000 hồ sơ đủ thông tin, lấy ngẫu nhiên từ tập validation. Không dùng tập test.

**Phần tài liệu nói chung chung.** Hệ thống gửi cùng một câu hỏi cho mọi người. Hồ sơ mẫu 35 tuổi, BMI 34,2 nhận câu đầu tiên là "nên xét nghiệm cho người trên 45 tuổi" và không có câu nào nói về BMI của họ. Mỗi lần mất 11–14 giây và 3 lượt gọi mô hình ngôn ngữ.

**Phần điểm dễ gây hiểu sai.** Cách hiện tại xem điểm đổi ra sao khi một câu thành "Chưa rõ".

| Yếu tố bất lợi | Cách hiện tại: tỷ lệ hồ sơ cho thấy yếu tố làm tăng điểm | Cách mới: so với câu trả lời không có yếu tố |
| --- | --- | --- |
| Từ 45 tuổi | 55,6% | 93,8% |
| BMI từ 23 | 52,5% | 96,3% |
| Tăng huyết áp | 90,9% | 100% |
| Cholesterol cao | 99,6% | 99,6% |
| Không tập thể dục | 74,2% | 90,0% |

Với tuổi và BMI, cách hiện tại gần như tung đồng xu. Trong 400 hồ sơ bị gắn cờ, 56% có dòng đứng đầu không phải là một yếu tố bất lợi có trong tài liệu.

## 3. Ba điều phải tránh

**Không biến mối liên quan thành lời khuyên.** Mô hình cho điểm thấp hơn khi người dùng uống rượu nhiều ngày hơn (99,7% hồ sơ) hoặc lâu không đi khám (100% hồ sơ). Với hút thuốc, chỉ 30,8% hồ sơ có điểm tăng. Nếu hiển thị thẳng, người dùng có thể hiểu là nên uống rượu và bỏ khám.

**Không nói "yếu tố quan trọng nhất".** Yếu tố đứng đầu chỉ trùng với giá trị Shapley ở 59% hồ sơ, và đổi ở 30% hồ sơ khi chọn mốc so sánh khác. Hướng tăng hay giảm thì ổn định hơn, trùng 91%. Vì vậy chỉ nói yếu tố có làm tăng điểm hay không.

**Không hứa "sửa yếu tố này thì điểm giảm".** Mô hình học từ khảo sát một thời điểm, không chứng minh nguyên nhân. Lời khuyên thay đổi chỉ lấy từ tài liệu y khoa.

## 4. Người dùng sẽ thấy gì

Ví dụ với hồ sơ 35 tuổi, BMI 34,2, không tập thể dục, cholesterol cao, đang hút thuốc:

> **Yếu tố đáng lưu ý của bạn**
>
> **Bạn có thể thay đổi**
> - **BMI từ 23 trở lên.** Thừa cân là yếu tố nguy cơ của đái tháo đường típ 2. Giảm 5–7% cân nặng có thể giúp phòng hoặc làm chậm bệnh. *Mô hình: làm tăng điểm.* [Nguồn] [Hỏi thêm]
> - **Không tập thể dục trong 30 ngày qua.** Ít vận động là yếu tố nguy cơ. Mục tiêu là ít nhất 30 phút mỗi ngày, 5 ngày mỗi tuần, tăng dần từ từ. *Mô hình: làm tăng điểm.* [Nguồn] [Hỏi thêm]
> - **Đang hút thuốc.** Tránh thuốc lá giúp phòng hoặc làm chậm bệnh. *Lưu ý này đến từ tài liệu.* [Nguồn] [Hỏi thêm]
>
> **Bạn có thể kiểm soát cùng bác sĩ**
> - **Cholesterol cao.** …
>
> **Không thay đổi được nhưng cần biết**
> - (tuổi, người thân mắc bệnh, từng bị đái tháo đường thai kỳ, nếu có)

Phần "Chi tiết điểm của mô hình" có thêm:
- Bảng so sánh, ví dụ "Người có câu trả lời giống bạn nhưng không có cholesterol cao có điểm X". Ghi rõ đây là so sánh trong mô hình, không phải dự báo cho người dùng.
- Danh sách câu trả lời mô hình có dùng nhưng tài liệu không coi là yếu tố nguy cơ: rượu bia, lần khám gần nhất, việc làm và các câu tương tự. Kèm câu "Đừng thay đổi thói quen dựa trên các mục này".

Dùng lời văn, không dùng biểu đồ. Nghiên cứu của Rago và cộng sự với 94 người dùng phổ thông cho thấy bản lời văn dạng so sánh được đánh giá dễ hiểu hơn biểu đồ SHAP. Mức hiểu đo khách quan thì không khác nhau. (https://arxiv.org/abs/2408.17401)

## 5. Ba phương án viết phần giải thích

| | A. Câu soạn sẵn, lấy nguồn từ đồ thị tri thức | B. Mô hình ngôn ngữ viết mỗi lần | C. Kết hợp: câu soạn sẵn, thêm đoạn tổng hợp do mô hình ngôn ngữ viết |
| --- | --- | --- | --- |
| Đúng nguồn | Duyệt trước từng câu | Phải kiểm chứng mỗi lần, có lúc hỏng | Phần chính đã duyệt, đoạn tổng hợp phải kiểm chứng |
| Tốc độ | Không chờ mô hình ngôn ngữ | 11–14 giây | Phần chính nhanh, đoạn tổng hợp chậm |
| Khi mất dịch vụ | Vẫn đủ | Chỉ còn đoạn trích | Mất đoạn tổng hợp |
| Riêng tư | Không gửi gì ra ngoài | Phải gửi danh sách yếu tố | Phải gửi danh sách yếu tố |

**Đề xuất ban đầu là A, sau đó đã chọn C.** Chỉ có khoảng 12 yếu tố, nên soạn và duyệt trước từng câu là khả thi và chắc chắn hơn. Mô hình ngôn ngữ vẫn dùng ở chức năng 2: nút "Hỏi thêm" điền sẵn câu hỏi về yếu tố đó để người dùng gửi.

Năm agent vẫn giữ nguyên thứ tự, chỉ đổi việc khi đánh giá hồ sơ:

| Agent | Việc mới |
| --- | --- |
| ProfileAgent | Không đổi |
| PredictionAgent | Tính điểm và so sánh từng yếu tố với mốc không có yếu tố |
| KnowledgeAgent | Tra đồ thị theo yếu tố của người dùng, lấy cạnh và đoạn nguồn |
| ReportAgent | Ghép yếu tố, câu đã duyệt, nguồn và nhóm thay đổi được |
| VerificationAgent | Kiểm tra đoạn trích còn đúng trong kho và mỗi câu đều có nguồn |

Luồng hỏi đáp không đổi.

## 6. Bảng yếu tố

| Yếu tố | Khi nào hiện | Nhóm | Nguồn trong kho |
| --- | --- | --- | --- |
| BMI | từ 23 | Thay đổi được | `kcb_vi_risk`, `niddk_prevention` |
| Không tập thể dục | trả lời Không | Thay đổi được | `kcb_vi_risk`, `niddk_prevention` |
| Hút thuốc | đang hút | Thay đổi được | `who_diabetes`, `mlp_genetics_type2` |
| Tăng huyết áp | trả lời Có | Kiểm soát cùng bác sĩ | `kcb_vi_risk` |
| Cholesterol cao | trả lời Có | Kiểm soát cùng bác sĩ | `mlp_a1c_test` |
| Nhồi máu cơ tim, bệnh mạch vành | trả lời Có, gộp làm một | Kiểm soát cùng bác sĩ | `who_hearts_d_pdf` |
| Tuổi | từ 45 | Không thay đổi được | Quyết định 5481, `kcb_vi_risk` |
| Người thân mắc bệnh | trả lời Có | Không thay đổi được | `kcb_vi_risk`, `kcb_vi_faq` |
| Đái tháo đường thai kỳ | nữ, trả lời Có | Không thay đổi được | `kcb_vi_risk`, `kcb_vi_gestational` |
| Bệnh thận | trả lời Có | Bệnh liên quan | Kho ghi là biến chứng, không phải yếu tố nguy cơ, nên câu chữ phải nói đúng như vậy |

Quy tắc:
- "Chưa rõ" không bao giờ hiện thành yếu tố.
- Người thân và thai kỳ không có trong mô hình, nên ghi "mô hình không dùng câu này".
- Tài liệu có yếu tố nhưng mô hình không tăng điểm thì vẫn hiện và ghi rõ là đến từ tài liệu.
- Không khuyên giảm cân khi BMI dưới 23.
- Người có bệnh tim hoặc khó đi lại: nhắc hỏi bác sĩ trước khi tăng vận động.
- NIDDK dùng mốc 35 tuổi, Bộ Y tế dùng 45. Ứng dụng theo Bộ Y tế.
- Không có yếu tố nào: nói rõ "chưa thấy yếu tố đáng lưu ý trong các câu đã trả lời" và điều này không loại trừ bệnh.
- Cholesterol cao chưa có cạnh "yếu tố nguy cơ" trong đồ thị, nhưng đoạn văn của MedlinePlus dẫn CDC có nêu. Yếu tố này trích thẳng đoạn văn, không sửa kho tri thức đã khóa phiên bản.
- Kết luận ở bước 2 không thay đổi.

## 7. Các việc cần làm

1. **Bảng yếu tố và luật** (`src/factors.py`, mới): điều kiện, nhóm, câu soạn sẵn, mã cạnh đồ thị hoặc mã đoạn văn, mốc so sánh. Viết test trước.
2. **So sánh trong mô hình** (`src/prediction/registry.py`): thay cách "Chưa rõ" bằng cách so với mốc. Chỉ trả hướng và điểm so sánh.
3. **Nối agent và API** (`knowledge_agent.py`, `report_agent.py`, `verification_agent.py`, `workflow.py`, `service.py`): thêm khóa `factors` trong báo cáo.
4. **Giao diện và bản tải về** (`app/ui.py`, `src/ui/export.py`): ba nhóm yếu tố, nút nguồn, nút "Hỏi thêm", phần chi tiết.
5. **Đo và duyệt** (`experiments/measure_factor_explanation.py`, `reports/factor_explanation/`).
6. **Báo cáo và tài liệu**: mục 1.3, 2.1, 2.2, 2.3, 5, 6, 7 và ảnh giao diện, ở cả ba tệp. Hai script `build_notebook.py` và `e2e_demo.py` đang đọc cách giải thích cũ nên phải sửa theo.

Việc 1 làm trước để chốt cấu trúc chung. Việc 2, 3, 4 làm song song vì khác tệp. Việc 5 và 6 làm sau.

## 8. Thế nào là đạt

- Mỗi yếu tố bất lợi trong bảng đều hiện với người có yếu tố đó, và không hiện với người không có hoặc chọn "Chưa rõ".
- 100% câu có nguồn, và đoạn trích khớp nguyên văn với kho.
- Không câu nào khuyên uống rượu, bỏ khám, hoặc hứa điểm sẽ giảm.
- Hướng ảnh hưởng được đo lại trên toàn tập validation theo từng nhóm tuổi.
- Khi mất Neo4j hoặc mô hình ngôn ngữ, phần giải thích vẫn đủ.
- Hồ sơ 35 tuổi hiện đúng BMI, vận động, cholesterol và hút thuốc.
- Điểm 0,7237 và 0,3155 cùng câu kết luận bước 2 không đổi. Toàn bộ test đạt.

## 9. Rủi ro còn lại

- Câu soạn sẵn do nhóm đề tài đối chiếu với nguồn, chưa có bác sĩ duyệt. Báo cáo phải ghi rõ.
- Nguồn về cholesterol, bệnh tim và hút thuốc là tiếng Anh, nên câu tiếng Việt là bản diễn đạt lại.
- Số đo ở mục 2 và 3 lấy từ mẫu thử nhanh gồm hồ sơ đủ thông tin. Việc 5 sẽ đo lại đầy đủ.
