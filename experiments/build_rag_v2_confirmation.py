"""Lock independently authored questions against explicit document spans."""

import re
from collections import Counter

from experiments.rag_v2 import ROOT, V2
from src.retrieval.corpus_v2 import digest, release_path, verify_release, write_json


BASE_RELEASE = "v2-vi-reviewed2"
DEV_FAMILIES = {"diabetes_types", "healthy_living"}
# A reference is (source, block start, number of opening sentences or None for the whole block).
# Alternatives in each group cover the same required fact. No KG paths or retrieval output are inputs.
FACTS = {
    "gestational_timing": ("Thời điểm khởi phát là khi mang thai", [("niddk_overview", 1845, 1), ("niddk_prevention", 3525, 1)]),
    "gestational_later_risk": ("Nguy cơ type 2 về sau tăng sau đái tháo đường thai kỳ", [("niddk_overview", 1845, 3), ("niddk_prevention", 3525, 3)]),
    "type2_blood_test": ("Xét nghiệm máu được dùng để xác định type 2", [("niddk_type2", 2579, 1)]),
    "type1_immune": ("Hệ miễn dịch phá hủy tế bào tạo insulin", [("niddk_type1", 962, 3)]),
    "type1_insulin": ("Cơ thể tạo ít hoặc không tạo insulin trong type 1", [("niddk_type1", 566, 1)]),
    "carbohydrates": ("Cơ thể chuyển carbohydrate thành glucose", [("niddk_diet_activity", 2699, 1)]),
    "plate": ("Phương pháp đĩa giúp kiểm soát khẩu phần không cần đo đếm", [("niddk_diet_activity", 4701, 1)]),
    "plate_vegetables": ("Rau không chứa nhiều tinh bột chiếm nửa đĩa", [("niddk_diet_activity", 4923, 1)]),
    "activity_safety": ("Hoạt động có thể làm giảm đường huyết và cần theo dõi", [("niddk_diet_activity", 9424, 2)]),
    "exercise_hypo": ("Tăng mức hoạt động có thể hạ đường huyết sau vận động", [("niddk_hypoglycemia", 4745, 2)]),
    "heart_glucose": ("Đường huyết cao làm tổn thương mạch và thần kinh kiểm soát tim", [("niddk_heart", 1031, 1)]),
    "heart_smoking": ("Hút thuốc và đái tháo đường đều làm hẹp mạch máu", [("niddk_heart", 1762, 2), ("niddk_heart", 6574, 1), ("niddk_diet_activity", 13080, 1)]),
    "heart_pressure": ("Huyết áp cao khiến tim bơm máu vất vả hơn", [("niddk_heart", 2078, 1), ("niddk_heart", 5771, 2)]),
    "heart_ldl": ("LDL có thể tích tụ, làm tắc mạch và tăng nguy cơ tim", [("niddk_heart", 2542, 2)]),
    "heart_abc": ("ABC gồm đường huyết, huyết áp và cholesterol", [("niddk_heart", 5014, 1)]),
    "foot_nerves": ("Tổn thương thần kinh có thể làm mất cảm giác ở bàn chân", [("niddk_foot", 639, 1)]),
    "foot_flow": ("Giảm tưới máu làm vết thương hoặc nhiễm trùng khó lành", [("niddk_foot", 971, 2)]),
    "foot_checks": ("Kiểm tra chân hằng ngày giúp phát hiện vấn đề sớm", [("niddk_foot", 2253, 2)]),
    "foot_inspect_shoes": ("Kiểm tra vật lạ bên trong giày trước khi mang", [("niddk_foot", 5611, 1)]),
    "dental_saliva": ("Nước bọt giúp rửa vụn thức ăn và bảo vệ răng", [("niddk_dental", 1062, 2)]),
    "dental_reduced_saliva": ("Ít nước bọt có thể tăng nguy cơ sâu răng và bệnh nướu", [("niddk_dental", 1387, 2)]),
    "dental_gingivitis": ("Viêm nướu là giai đoạn đầu của bệnh nướu", [("niddk_dental", 2610, 1)]),
    "dental_progression": ("Viêm nướu chưa điều trị có thể tiến triển thành viêm nha chu", [("niddk_dental", 2910, 1)]),
    "dental_surgery": ("Đường huyết cao làm tăng nguy cơ nhiễm trùng và chậm lành sau phẫu thuật miệng", [("niddk_dental", 4971, 1)]),
    "cgm_frequency": ("CGM ước tính và ghi đường huyết định kỳ qua thời gian", [("niddk_cgm", 1255, 1), ("niddk_cgm", 637, 1)]),
    "cgm_alert": ("Một số ứng dụng CGM có cảnh báo đường huyết thấp hoặc cao", [("niddk_cgm", 4043, None)]),
    "cgm_finger_check": ("Có thể cần đối chiếu máy đo chích đầu ngón tay nếu nghi độ chính xác", [("niddk_cgm", 5319, 2)]),
    "hypo_awareness": ("Hạ đường huyết có thể không có dấu hiệu báo sớm", [("niddk_hypoglycemia", 3545, None), ("niddk_type1", 3967, 2)]),
    "hypo_recheck": ("Tài liệu mô tả kiểm tra lại sau 15 phút", [("niddk_hypoglycemia", 7560, 1)]),
}

QUESTIONS = {
    "diabetes_types": [
        ("Người đọc muốn phân biệt thời điểm khởi phát đái tháo đường thai kỳ với nguy cơ mắc type 2 sau khi sinh. Tài liệu nói gì về hai thời điểm?", "gestational_timing", "gestational_later_risk"),
        ("Trong type 1, thay đổi ở hệ miễn dịch giải thích thế nào cho việc cơ thể thiếu insulin?", "type1_immune", "type1_insulin"),
        ("Cơ thể còn tạo insulin trong đái tháo đường type 1 không?", "type1_insulin"),
        ("Nguồn NIDDK nói bác sĩ dựa vào loại xét nghiệm nào để xác định đái tháo đường type 2?", "type2_blood_test"),
    ],
    "healthy_living": [
        ("Vì sao ăn carbohydrate ảnh hưởng đến glucose, và phương pháp đĩa giúp kiểm soát phần ăn theo cách nào?", "carbohydrates", "plate"),
        ("Vì sao việc tăng mức vận động có thể khiến cần kiểm tra đường huyết cả quanh buổi tập?", "exercise_hypo", "activity_safety"),
        ("Nếu dùng phương pháp đĩa theo NIDDK, phần dành cho rau không giàu tinh bột chiếm bao nhiêu?", "plate_vegetables"),
        ("Theo NIDDK cơ thể chuyển carbohydrate trong thực phẩm thành chất gì?", "carbohydrates"),
    ],
    "heart": [
        ("Giải thích mạch máu liên quan thế nào đến tổn thương tim do đường huyết cao và vì sao hút thuốc có thể làm nguy cơ nặng thêm.", "heart_glucose", "heart_smoking"),
        ("Vì sao huyết áp cao và LDL cao có thể làm tăng nguy cơ tim qua hai cơ chế khác nhau?", "heart_pressure", "heart_ldl"),
        ("Trong tài liệu về tim mạch và đái tháo đường, nhóm chỉ số ABC gồm những gì?", "heart_abc"),
        ("LDL tích tụ trong mạch có thể ảnh hưởng ra sao đến nguy cơ bệnh tim?", "heart_ldl"),
    ],
    "foot": [
        ("Một vết thương bàn chân ở người đái tháo đường có thể khó phát hiện và khó lành vì hai cơ chế nào?", "foot_nerves", "foot_flow"),
        ("Liên hệ việc mất cảm giác bàn chân với lý do NIDDK nhắc xem bên trong giày trước khi mang.", "foot_nerves", "foot_inspect_shoes"),
        ("Kiểm tra bàn chân mỗi ngày nhằm phát hiện điều gì trước khi vấn đề nặng hơn?", "foot_checks"),
        ("Tưới máu kém ở bàn chân ảnh hưởng thế nào đến việc lành vết thương?", "foot_flow"),
    ],
    "dental": [
        ("Tài liệu nói nước bọt bảo vệ răng thế nào, và vì sao ít nước bọt có thể làm răng nướu dễ gặp vấn đề?", "dental_saliva", "dental_reduced_saliva"),
        ("Tài liệu mô tả viêm nướu là giai đoạn nào, rồi có thể tiến triển thành gì nếu chưa điều trị?", "dental_gingivitis", "dental_progression"),
        ("Đường huyết cao có thể ảnh hưởng thế nào đến hồi phục sau phẫu thuật miệng?", "dental_surgery"),
        ("Tình trạng giảm nước bọt có liên quan đến nguy cơ vấn đề răng nướu nào?", "dental_reduced_saliva"),
    ],
    "glucose_monitoring": [
        ("Nối việc CGM ghi đường huyết theo thời gian với vai trò của cảnh báo đường huyết quá thấp hoặc quá cao.", "cgm_frequency", "cgm_alert"),
        ("Khi một người khó tự nhận ra đường huyết đang hạ, cảnh báo của CGM cung cấp tín hiệu gì?", "hypo_awareness", "cgm_alert"),
        ("Khi nghi số đo CGM thiếu chính xác, tài liệu nêu có thể đối chiếu bằng cách nào?", "cgm_finger_check"),
        ("Trong hướng dẫn NIDDK xử trí đường huyết thấp, sau bao lâu thì nguồn nói kiểm tra lại đường huyết?", "hypo_recheck"),
    ],
}


def source_span(documents, reference):
    source, start, count = reference
    document = documents[source]
    block, = (block for block in document["blocks"] if block["start"] == start)
    if count is None:
        end = block["end"]
    else:
        stops = list(re.finditer(r"[.!?](?=\s|$)", block["text"]))
        end = start + stops[count - 1].end()
    return {"source_id": source, "start": start, "end": end, "source_text_sha256": document["text_sha256"]}


def build_suite(name, prefix, base_release, questions_by_family, facts_by_id, dev_families, *, distinct_passages=False):
    manifest, documents, chunks, _, _ = verify_release(release_path(V2, base_release), base_release)
    by_source = {row["source_id"]: row for row in documents}
    cases = []
    for family, questions in questions_by_family.items():
        for question, *facts in questions:
            requirements = [{"idea": facts_by_id[key][0], "any_of": [source_span(by_source, ref) for ref in facts_by_id[key][1]]}
                            for key in facts]
            cases.append({"id": f"{prefix}-{len(cases) + 1:03}", "family": family, "question": question,
                          "kind": "multihop" if len(facts) > 1 else "single",
                          "split": "dev" if family in dev_families else "frozen", "required_evidence": requirements,
                          "annotation_origin": "authored_from_document_spans", "expected_action": "grounded_answer",
                          "turns": [], "resolved_question": None})
    if distinct_passages:
        from experiments.evaluate_rag_v2 import satisfies

        for case in cases:
            if case["kind"] == "multihop" and any(satisfies(case["required_evidence"], [chunk], by_source)
                                                 for chunk in chunks):
                raise ValueError(f"{case['id']} is answerable from one passage")
    directory = ROOT / "evaluations/rag_v2" / name
    directory.mkdir(exist_ok=False)
    questions_path = directory / "questions.json"
    write_json(questions_path, cases)
    write_json(directory / "manifest.json", {
        "corpus_version": base_release, "corpus_hashes": manifest["hashes"],
        "annotation_status": "document_anchored_pending_clinical_review",
        "counts": dict(Counter(row["kind"] for row in cases)), "splits": dict(Counter(row["split"] for row in cases)),
        "multihop_requires_distinct_passages": distinct_passages,
        "split_rule": "fixed topic families without overlap", "questions_sha256": digest(questions_path.read_bytes()),
    })
    print("Locked", len(cases), "document-anchored confirmation cases")


def main():
    build_suite("confirmation_v1", "conf", BASE_RELEASE, QUESTIONS, FACTS, DEV_FAMILIES)


if __name__ == "__main__":
    main()
