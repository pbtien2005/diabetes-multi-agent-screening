# Nguồn, phiên bản và sử dụng lại

Manifest nguồn và bản trích theo từng tài liệu lưu URL, nhà xuất bản, thời điểm lấy, ngày xuất bản nếu trang cung cấp, SHA-256 của HTML và văn bản. Manifest chỉ mục lưu phiên bản embedding, chiều vector, độ dài đoạn và SHA-256 của từng tệp. Quan hệ trong KG lưu câu nguồn, đoạn, loại quan hệ và thực thể. Trạng thái `source_match_verified` chỉ xác nhận đối chiếu văn bản với snapshot. Bước duyệt nội dung bởi người có chuyên môn còn mở.

Corpus gốc `v2-initial` gồm 19 tài liệu NIDDK và 1 trang WHO. Danh mục có 12 URL bài viết CDC chưa vào chỉ mục do HTTP 403 khi tải. NIDDK cho phép sử dụng lại phần lớn nội dung của họ, với ngoại lệ cho nội dung bên thứ ba và quy tắc về logo. Chính sách WHO phân biệt tài liệu có giấy phép CC BY-NC-SA 3.0 IGO và tài liệu cần xin phép. Chưa xác nhận giấy phép cho trang WHO trong corpus gốc. [Chính sách NIDDK](https://www.niddk.nih.gov/copyright), [Chính sách WHO](https://www.who.int/about/policies/publishing/copyright).

Bản RAG `v2-pdf` bổ sung hai PDF. Metadata trong bản dựng ghi URL, mã SHA-256 của PDF gốc và văn bản trích, ngày tải và trang PDF của từng đoạn. WHO HEARTS-D công bố giấy phép CC BY-NC-SA 3.0 IGO trên trang 4 của tệp. CDC công bố điều khoản sử dụng tài liệu và các ngoại lệ đối với nội dung của bên thứ ba. Tệp gốc và đoạn trích được lưu local. [Giấy phép WHO HEARTS-D](https://creativecommons.org/licenses/by-nc-sa/3.0/igo/), [Điều khoản CDC](https://www.cdc.gov/other/agencymaterials.html), [Phạm vi trích PDF](../docs/rag_v2.md#nguồn-pdf).

Bản chạy Docker hiện giữ corpus trên máy phục vụ demo. Khi chia sẻ lại, dùng manifest nguồn, mã nhập liệu, schema, cấu hình embedding và hướng dẫn tái tạo. Xác minh điều kiện theo từng trang trước khi đóng gói HTML, văn bản trích, vector hoặc notebook có trích dẫn dài. Các URL nguồn và mã băm giúp đối chiếu phiên bản khi tái tạo.

[Rà soát đóng gói theo từng nguồn](source_distribution_review.md).

```powershell
python -m experiments.fetch_knowledge
python -m experiments.prepare_embedding
python -m experiments.build_knowledge_index
python -m experiments.import_neo4j
```

Để tái tạo cùng phiên bản, dùng snapshot và embedding có mã băm khớp manifest. Nếu nguồn thay đổi, giữ phiên bản chỉ mục cũ và ghi phiên bản mới để phép đo frozen vẫn truy vết được.

Chạy `python -m experiments.build_knowledge_index --verify-rebuild` để tạo chỉ mục trong thư mục tạm và mã hóa lại từ văn bản đã chụp. Lượt kiểm chứng đã tái tạo đúng SHA-256 của các đoạn, đồ thị và toàn bộ ma trận 344 × 384. Manifest đang dùng được giữ nguyên. [Kết quả dựng lại](../reports/knowledge_ingestion/rebuild_verification.json).

`python -m experiments.audit_knowledge_sources` đối chiếu SHA-256 của HTML và tài liệu với chỉ mục. Lệnh tạo danh mục metadata gồm URL, ngày hiển thị trên trang, mã băm và chính sách sử dụng lại của nhà xuất bản. Các ngày chưa tìm thấy và giấy phép cấp trang chưa xác nhận được để trống. [Danh mục nguồn](sources/inventory.json).

Lệnh dựng chỉ mục mặc định kiểm tra bản đã có khi manifest tồn tại và giữ nguyên phiên bản đó. Bản tải embedding mới dùng revision đã chốt từ cache của lượt xây đầu. [Checkpoint multilingual E5](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3).

## Mở rộng corpus lên 100 tài liệu (release `v2-expand100`)

- Danh mục nguồn khai báo tại `knowledge/source_registry.json`: 74 URL. Mỗi mục mở allowlist cho **đúng một URL**, không mở theo tiền tố. URL có query hoặc fragment bị từ chối.
- Nhà xuất bản:
  - NIDDK: 19 trang.
  - MedlinePlus (NLM): 12 trang xét nghiệm và di truyền.
  - WHO: 4 fact sheet (béo phì, chế độ ăn, vận động, tăng huyết áp).
  - Bộ Y tế, cổng daithaoduong.kcb.vn: 25 trang.
  - Bệnh viện Nội tiết Trung ương: 14 bài.
  - Cộng thêm 3 trang KCB đã duyệt trước đó trong `kcb-vi-sources/`.
- Quyền sử dụng của mọi nguồn mới là `metadata_only_pending_page_review`: chưa rà soát quyền phân phối lại từng trang.
- Tải nguồn: `python experiments/expand_corpus.py fetch`. Snapshot bất biến nằm trong `knowledge/rag_v2/expansion-sources/`.
- Dựng release: `python experiments/expand_corpus.py append v2-clean2 v2-expand100`.
- Cổng chất lượng khi dựng:
  - ít nhất 300 ký tự nội dung sau khi bỏ phần khung trang;
  - loại trùng văn bản;
  - kiểm tra hash snapshot.
- Các trang KCB chỉ có ảnh infographic bị loại vì không có chữ.
- Đồ thị tri thức chưa được trích xuất cho các nguồn mới: 110 quan hệ cũ được giữ nguyên.
- Kích hoạt bằng `python -m experiments.rag_v2 activate v2-expand100` (đã kích hoạt ngày 2026-12-12). Quay lại bằng `python -m experiments.rag_v2 rollback`.

## Mở rộng đồ thị tri thức (release `v2-expand100-kg2`, 22/12/2026)

- Tài liệu, đoạn và vector giữ nguyên như `v2-expand100`; chỉ thay `graph.json`.
- 110 → 667 quan hệ, 73 → 261 khái niệm, 19 → 96/100 tài liệu, 47 → 333/851 đoạn có quan hệ.
- Quan hệ mới do Claude đọc tài liệu và ghi tay: `knowledge/graph/expand100_curation.json`. Mỗi quan hệ trỏ tới câu trích nguyên văn.
- `openai/gpt-oss-120b` (Groq) kiểm tra từng câu trích: 840/852 đạt, 12 bị loại. Kết quả: `knowledge/graph/expand100_review.json`.
- Loại quan hệ mới: `HAS_SIDE_EFFECT`, `AVOIDED_IN`, `AFFECTED_BY`. Chưa có chuyên gia y tế duyệt.
- Không có quan hệ: `kcb_vi_hypo_why`, `kcb_vi_clinical_pathway`, `kcb_vi_guideline`, `kcb_vi_cost_study`.
- Dựng lại: `python -m experiments.expand_graph verify`, rồi `python -m experiments.expand_graph build <tên release>`.
- Quay lại bản cũ: `python -m experiments.rag_v2 rollback`. Nếu dùng Neo4j: `python -m experiments.rag_v2 publish-neo4j`.

## Cắt đoạn theo mục và chuyển sang `bge-m3` (release `v2-bge-m3`, 23/12/2026)

- Văn bản tài liệu và 667 quan hệ giữ nguyên như `v2-expand100-kg2`; cắt lại đoạn (851 → 883) và tạo lại toàn bộ vector.
- Mỗi mục là một đoạn, tối đa 340 token; mục dài hơn được cắt giữa các đoạn văn, ý liệt kê, dòng bảng hoặc câu. Tiêu đề và phần thừa của 31 bài Việt được đọc và ghi tay trong `knowledge/rag_v2/outlines.json`.
- Embedding: `BAAI/bge-m3`, revision `5617a9f61b028005a4858fdac845db406aefb181`, 1.024 chiều. Chuẩn bị trên máy mới (khoảng 2,2 GB): `python -m experiments.prepare_embedding --model BAAI/bge-m3`.
- Số câu tìm đủ mọi ý: dev 38 → 41/52, frozen 54 → 67/113. Câu trả lời cuối: xem `reports/rag_v2/qa_content/bge_m3_100.md`.
- Dựng lại: `python -m experiments.rag_v2 rechunk v2-expand100-kg2 <tên release> --embedding BAAI/bge-m3`.
- Đã kích hoạt ngày 23/12/2026. Quay lại bản cũ: `python -m experiments.rag_v2 rollback`.
