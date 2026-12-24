"""Author a locked two-evidence suite without consulting KG paths."""

from collections import Counter
from pathlib import Path

from experiments.rag_v2 import ROOT
from src.retrieval.corpus_v2 import digest, read_json, write_json


# Each question composes two legacy document anchors, selected by topic rather
# than graph adjacency or a retrieval result. The anchors still need clinical review.
FAMILIES = {
    "xet_nghiem": [
        (28, 49, "Khi đối chiếu HbA1c với FPG, hãy giải thích mỗi xét nghiệm phản ánh đường huyết trong khoảng thời gian nào."),
        (49, 51, "Một người đọc về xét nghiệm đường huyết gặp hai chữ viết tắt FPG và OGTT. Hai xét nghiệm đo hoặc phát hiện điều gì?"),
        (50, 51, "Nếu tài liệu nhắc HbA1c và OGTT, hãy nêu mục đích của từng xét nghiệm và cách tài liệu mô tả việc chuẩn bị."),
        (28, 56, "Tài liệu nói xét nghiệm máu giúp xác định đái tháo đường type 2. Trong các xét nghiệm đó, chỉ số HbA1c thể hiện điều gì?"),
        (49, 56, "Hãy liên hệ vai trò của xét nghiệm máu trong xác định đái tháo đường type 2 với cách FPG đo đường huyết."),
    ],
    "nguy_co": [
        (36, 40, "Tiền đái tháo đường nằm ở đâu so với mức đường huyết bình thường và đái tháo đường type 2, và tài liệu nêu cách nào để giảm nguy cơ tiến triển?"),
        (35, 42, "Đái tháo đường thai kỳ xảy ra khi nào và tài liệu phòng ngừa nói gì về nguy cơ type 2 sau thai kỳ?"),
        (37, 38, "Kháng insulin có nghĩa gì và triệu chứng có giúp nhận biết rõ tình trạng này hay không?"),
        (44, 45, "Khi trao đổi về nguy cơ type 2, chỉ số BMI và vòng eo cung cấp hai thông tin khác nhau như thế nào?"),
        (43, 59, "Tài liệu mô tả những ai dễ mắc type 2 hơn và WHO nêu biện pháp lối sống nào để giảm nguy cơ?"),
    ],
    "than": [
        (4, 26, "Giải thích bệnh thận đái tháo đường là gì rồi cho biết vì sao cần kiểm tra thay vì chờ có triệu chứng."),
        (25, 26, "Đường huyết cao làm hại thận theo cơ chế nào, và xét nghiệm đóng vai trò gì khi tổn thương chưa có dấu hiệu rõ?"),
        (4, 27, "Bệnh thận do đái tháo đường còn được gọi là gì và vì sao kiểm soát huyết áp có liên quan đến việc bảo vệ thận?"),
        (25, 27, "Hai yếu tố đường huyết cao và huyết áp cao tác động thế nào đến thận theo các đoạn nguồn?"),
        (19, 25, "So sánh mạch máu ở tim và thận có thể bị ảnh hưởng thế nào bởi đường huyết cao."),
    ],
    "mat": [
        (5, 14, "Đái tháo đường có thể ảnh hưởng đến thị lực ra sao, và những tổn thương đầu tiên có luôn làm người bệnh nhận ra không?"),
        (13, 15, "Võng mạc có chức năng gì và tài liệu nêu các chỉ số nào cần theo dõi để bảo vệ mắt?"),
        (14, 15, "Nếu tổn thương mắt do đái tháo đường chưa làm thay đổi thị lực, tài liệu nêu điều gì về việc kiểm soát nguy cơ?"),
        (5, 13, "Từ vai trò của võng mạc, hãy giải thích vì sao biến chứng mắt do đái tháo đường có thể ảnh hưởng đáng kể đến thị lực."),
        (5, 15, "Nêu hậu quả có thể xảy ra ở mắt và các biện pháp quản lý nguy cơ tương ứng được tài liệu đề cập."),
    ],
    "than_kinh": [
        (31, 16, "Giải thích bệnh thần kinh do đái tháo đường rồi nối với thay đổi cảm giác có thể xuất hiện ở bàn chân."),
        (32, 17, "Tổn thương thần kinh ngoại biên thường ở đâu và vì sao người bệnh vẫn cần quan sát chân dù không thấy đau?"),
        (32, 33, "Phân biệt thần kinh ngoại biên với thần kinh tự chủ theo vị trí hoặc chức năng bị ảnh hưởng."),
        (16, 18, "Vì sao mất cảm giác ở bàn chân khiến khuyến cáo mang giày và tất trong tài liệu trở nên có ý nghĩa?"),
        (17, 18, "Nếu không cảm thấy đau ở bàn chân, hai việc quan sát chân và mang giày tất được mô tả ra sao?"),
    ],
    "insulin_va_theo_doi": [
        (47, 52, "Nối cơ chế tự miễn trong type 1 với việc cơ thể tạo ít hoặc không tạo insulin."),
        (47, 53, "Điều gì xảy ra với tế bào tụy trong type 1 và xét nghiệm tự kháng thể giúp làm rõ kiểu bệnh ra sao?"),
        (48, 55, "Tài liệu mô tả vai trò của insulin trong type 2 thế nào, xét cả lượng tạo ra và khả năng cơ thể đáp ứng?"),
        (2, 30, "So sánh thông tin theo thời gian của CGM với mục đích kiểm tra đường huyết tại nhà được nêu trong hướng dẫn quản lý."),
        (24, 23, "Nếu đọc cảnh báo hạ đường huyết khi dùng thuốc, hãy nối nguyên nhân liên quan thuốc với kiểu xuất hiện của triệu chứng."),
    ],
}
DEV_FAMILIES = {"xet_nghiem", "nguy_co"}


def main():
    previous = ROOT / "evaluations/rag_v2/v1"
    lock = read_json(previous / "manifest.json")
    questions = previous / "questions.json"
    if digest(questions.read_bytes()) != lock["questions_sha256"]:
        raise ValueError("source benchmark hash mismatch")
    by_id = {row["id"]: row for row in read_json(questions)}
    cases = []
    for family, specs in FAMILIES.items():
        for left, right, question in specs:
            requirements = []
            for number in (left, right):
                row = by_id[f"r2-{number:03d}"]
                if row["annotation_origin"] != "legacy_reference_projected_to_v2":
                    raise ValueError("independent questions must use document-derived anchors")
                requirements.extend(row["required_evidence"])
            if len(requirements) != 2 or requirements[0]["any_of"] == requirements[1]["any_of"]:
                raise ValueError("independent question needs two distinct anchors")
            cases.append({
                "id": f"ind-{len(cases) + 1:03d}", "kind": "multihop", "question": question,
                "family": family, "split": "dev" if family in DEV_FAMILIES else "frozen",
                "required_evidence": requirements, "annotation_origin": "authored_composition_of_document_anchors",
                "expected_action": "grounded_answer", "turns": [], "resolved_question": None,
            })
    directory = Path(ROOT / "evaluations/rag_v2/independent_v1")
    directory.mkdir(exist_ok=False)
    write_json(directory / "questions.json", cases)
    write_json(directory / "manifest.json", {
        "corpus_version": lock["corpus_version"], "corpus_hashes": lock["corpus_hashes"],
        "annotation_status": "authored_question_pairs_pending_clinical_review",
        "source_questions_sha256": lock["questions_sha256"],
        "counts": dict(Counter(row["kind"] for row in cases)),
        "splits": dict(Counter(row["split"] for row in cases)),
        "questions_sha256": digest((directory / "questions.json").read_bytes()),
    })
    print("Locked", len(cases), "new two-evidence questions", flush=True)


if __name__ == "__main__":
    main()
