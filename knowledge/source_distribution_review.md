# Rà soát nguồn khi đóng gói kho tri thức

Phạm vi rà soát là đúng 20 bản HTML trong chỉ mục đã khóa. SHA-256 của HTML và văn bản trích được đối chiếu với danh mục nguồn. Kết quả xác định cách xử lý khi đóng gói, tách khỏi kho đầy đủ dùng để chạy demo cục bộ.

| Nhóm nguồn | Kết quả kiểm tra | Cách xử lý khi chia sẻ |
| --- | --- | --- |
| 19 trang thông tin sức khỏe NIDDK | Chính sách của NIDDK cho phép dùng lại phần lớn nội dung kèm ghi nguồn, với ngoại lệ cho nội dung bên thứ ba và logo. Văn bản đã trích từ 19 trang không có dấu hiệu ghi quyền theo mẫu đã kiểm tra. HTML đầy đủ có thể chứa hình, thành phần giao diện và nội dung nhúng. | Có thể xem xét bản chỉ gồm văn bản NIDDK có ghi nguồn sau khi kiểm tra riêng các thành phần trích lại. Gói mặc định chỉ mang metadata. |
| Trang WHO *Diabetes* | Không thấy giấy phép Creative Commons ghi trên trang. Điều khoản website cho phép sử dụng trích đoạn theo phạm vi nêu trong chính sách và yêu cầu dẫn WHO cùng URL. | Gói mặc định mang URL, thời điểm và mã băm. Giữ bản HTML và bản trích đầy đủ trong kho cục bộ. |
| 12 URL CDC chưa lập chỉ mục | Không có bản chụp nằm trong chỉ mục đã khóa. | Giữ URL trong danh mục. |

Nguồn chính sách và trang đã đối chiếu. [NIDDK Copyright](https://www.niddk.nih.gov/copyright), [WHO Terms of Use](https://www.who.int/about/policies/terms-of-use), [WHO Copyright, Licensing and Permissions](https://www.who.int/about/policies/publishing/copyright), [WHO Diabetes](https://www.who.int/news-room/fact-sheets/detail/diabetes).

Khi đóng gói theo phạm vi metadata, có thể đưa danh mục URL và SHA-256, schema, mã tải nguồn và mã dựng chỉ mục. Cần rà soát riêng HTML gốc, văn bản đã trích, đoạn đã lập chỉ mục, quan hệ đồ thị có câu trích và output chứa văn bản nguồn. Kho và kết quả thực nghiệm cục bộ vẫn dùng phiên bản gốc đã khóa. Nếu tải lại gặp tài liệu đã thay đổi, ghi nhận phiên bản chỉ mục mới và chạy lại đánh giá tương ứng.

[Kết quả đối chiếu theo từng trang](source_distribution_review.json) · [Hướng dẫn tái tạo](PROVENANCE.md)

