"""Fixed rules that turn the model flag and the Ministry of Health criteria into advice.

Decision 5481/QĐ-BYT (2020), part 2, section 1.2 names who should be tested. No language
model takes part here, and the extra answers never reach the prediction model.
"""
from typing import Literal, Mapping

from pydantic import BaseModel, ConfigDict, StrictBool


MOH_SOURCE = {
    "title": "Quyết định 5481/QĐ-BYT, phần 2, mục 1.2",
    "url": "https://benhviendakhoabaria.vn/sites/default/files/files/tin-tuc/5481_dai_thao_duong_type_2.pdf",
}
Level = Literal["already_diagnosed", "follow_up_result", "recently_tested", "test_soon", "test_routine",
                "consider_testing", "no_immediate_need", "insufficient_information"]
HEADLINES = {
    "already_diagnosed": "Công cụ này không dành cho người đã được chẩn đoán đái tháo đường",
    "follow_up_result": "Bạn nên đi khám để theo dõi kết quả xét nghiệm trước đó",
    "recently_tested": "Bạn chưa cần xét nghiệm lại ngay",
    "test_soon": "Bạn nên đi xét nghiệm sớm",
    "test_routine": "Bạn nên xét nghiệm định kỳ",
    "consider_testing": "Bạn nên cân nhắc đi xét nghiệm",
    "no_immediate_need": "Chưa thấy dấu hiệu cần xét nghiệm ngay",
    "insufficient_information": "Chưa đủ thông tin để kết luận",
}
NOT_A_DIAGNOSIS = "Đây là gợi ý, không phải chẩn đoán. Chẩn đoán cần xét nghiệm máu tại cơ sở y tế."
SYMPTOMS = ("Nếu bạn khát nhiều, tiểu nhiều, sụt cân không rõ lý do hoặc nhìn mờ, hãy đi khám ngay, "
            "không cần chờ kết quả ở đây.")
# Survey answer that counts as a risk factor next to BMI >= 23.
RISK_ANSWERS = (("BPHIGH6", 1, "tăng huyết áp"), ("CVDINFR4", 1, "từng nhồi máu cơ tim"),
                ("CVDCRHD4", 1, "đau thắt ngực hoặc bệnh mạch vành"),
                ("EXERANY2", 2, "không tập thể dục trong 30 ngày qua"))
UNKNOWN_LABELS = {"_AGE80": "tuổi", "BMI": "BMI", "SEXVAR": "giới tính", "BPHIGH6": "tăng huyết áp", "CVDINFR4": "nhồi máu cơ tim",
                  "CVDCRHD4": "bệnh mạch vành", "EXERANY2": "tập thể dục",
                  "relative_diabetes": "người thân mắc bệnh", "gestational_diabetes": "đái tháo đường thai kỳ"}


class ScreeningAnswers(BaseModel):
    """Answers used by the rules only. None means the person does not know."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    diagnosed: StrictBool | None = None
    relative_diabetes: StrictBool | None = None
    gestational_diabetes: StrictBool | None = None
    glucose_test: Literal["never", "normal_within_1y", "normal_1_to_3y", "normal_over_3y",
                          "above_normal", "result_unknown"] | None = None


class Reason(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    code: str
    text: str
    source: Literal["moh", "model", "user"]


class Recommendation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    level: Level
    headline: str
    reasons: tuple[Reason, ...]
    notes: tuple[str, ...]
    criteria_met: bool


def moh_reasons(facts: Mapping) -> list[Reason]:
    """Ministry criteria met by the known answers. Reasons name limits, never the person's own values."""
    reasons = []
    if (facts.get("_AGE80") or 0) >= 45:
        reasons.append(Reason(code="age_45", source="moh",
                              text="Bạn từ 45 tuổi trở lên. Bộ Y tế khuyến cáo xét nghiệm từ độ tuổi này."))
    factors = [label for name, risky, label in RISK_ANSWERS if facts.get(name) == risky]
    if facts.get("relative_diabetes"):
        factors.append("có bố mẹ, anh chị em ruột hoặc con mắc đái tháo đường")
    if (facts.get("BMI") or 0) >= 23 and factors:
        reasons.append(Reason(code="bmi_23_with_risk", source="moh",
                              text="BMI của bạn từ 23 trở lên và bạn có thêm yếu tố nguy cơ: " + ", ".join(factors) + "."))
    if facts.get("gestational_diabetes") and facts.get("SEXVAR") == 2:
        reasons.append(Reason(code="gestational_diabetes", source="moh",
                              text="Bạn từng bị đái tháo đường thai kỳ. Bộ Y tế khuyến cáo xét nghiệm ít nhất 3 năm một lần."))
    return reasons


def deciding_unknowns(facts: Mapping) -> list[str]:
    """Unknown answers that could bring the person under the ministry criteria."""
    risky = {"_AGE80": 45, "BMI": 23, "relative_diabetes": True, "SEXVAR": 2, "gestational_diabetes": True,
             **{name: value for name, value, _ in RISK_ANSWERS}}
    if facts.get("SEXVAR") == 1:
        del risky["gestational_diabetes"]
    unknown = {name: value for name, value in risky.items() if facts.get(name) is None}
    # A criterion needs at most two answers, so one other unknown at a time is enough.
    cases = [facts, *({**facts, name: value} for name, value in unknown.items())]
    return [name for name, value in unknown.items()
            if any(not moh_reasons(case) and moh_reasons({**case, name: value}) for case in cases)]


def recommend(values: Mapping, flagged: bool | None, answers: ScreeningAnswers | None = None) -> Recommendation:
    """Combine both grounds. ``flagged`` is None when the model has no score for this person."""
    answers = answers or ScreeningAnswers()
    facts = {**values, **answers.model_dump()}
    if answers.diagnosed:
        return Recommendation(level="already_diagnosed", headline=HEADLINES["already_diagnosed"], criteria_met=False,
                              reasons=(Reason(code="diagnosed", source="user",
                                              text="Bạn cho biết đã được chẩn đoán đái tháo đường."),),
                              notes=("Hãy tiếp tục theo dõi và điều trị theo hướng dẫn của bác sĩ. "
                                     "Bạn vẫn dùng được phần hỏi đáp có nguồn.",))
    reasons = moh_reasons(facts)
    met = bool(reasons)
    if flagged is not None:
        reasons.append(Reason(code="model_flagged" if flagged else "model_not_flagged", source="model",
                              text="Mô hình gắn cờ hồ sơ của bạn." if flagged else "Mô hình không gắn cờ hồ sơ của bạn."))
    test = answers.glucose_test
    if test == "above_normal":
        level = "follow_up_result"
        reasons.insert(0, Reason(code="previous_above_normal", source="user",
                                 text="Bạn cho biết lần xét nghiệm trước có kết quả cao hơn bình thường."))
    elif test == "normal_within_1y" and (met or flagged):
        level = "recently_tested"
        reasons.insert(0, Reason(code="recent_normal", source="user",
                                 text="Bạn đã xét nghiệm trong 1 năm qua và kết quả bình thường. "
                                      "Bộ Y tế khuyến cáo làm lại sau 1 đến 3 năm."))
    elif met:
        level = "test_soon" if flagged else "test_routine"
    elif flagged:
        level = "consider_testing"
    else:
        level = "insufficient_information" if flagged is None else "no_immediate_need"
    if level in {"test_soon", "test_routine", "consider_testing"} and test in {"normal_1_to_3y", "normal_over_3y"}:
        reasons.append(Reason(code="retest_due", source="user",
                              text="Lần xét nghiệm bình thường gần nhất của bạn đã qua hơn "
                                   + ("1 năm." if test == "normal_1_to_3y" else "3 năm.")
                                   + " Bộ Y tế khuyến cáo làm lại sau 1 đến 3 năm."))
    notes = [NOT_A_DIAGNOSIS, SYMPTOMS]
    if level == "consider_testing":
        notes.append("Trong thử nghiệm, khoảng 8 trong 10 người ở mức này là báo nhầm.")
    if level == "recently_tested" and flagged:
        notes.append("Vì mô hình gắn cờ hồ sơ của bạn, hãy hỏi bác sĩ xem có nên làm lại sớm hơn không.")
    if flagged is None and met and level == "test_routine":
        notes.append("Chưa có điểm của mô hình nên chưa xác định được bạn có nên xét nghiệm sớm hơn không.")
    if level == "no_immediate_need":
        notes.append("Kết quả này không loại trừ bệnh. Trong thử nghiệm, khoảng 3 trong 10 người 18–44 tuổi "
                     "đã mắc bệnh vẫn nhận kết luận này.")
    if level == "insufficient_information":
        notes.append("Chưa có điểm của mô hình. Hãy trả lời thêm các câu còn trống rồi đánh giá lại.")
    if level in {"test_soon", "test_routine", "consider_testing"}:
        if test == "never":
            notes.append("Bạn chưa từng xét nghiệm, nên hãy sắp xếp làm lần đầu.")
        elif test is None:
            notes.append("Nếu bạn chưa từng xét nghiệm, hãy sắp xếp làm lần đầu.")
        elif test == "result_unknown":
            notes.append("Hãy tìm lại kết quả lần xét nghiệm trước để đưa cho bác sĩ.")
    if level in {"consider_testing", "no_immediate_need", "insufficient_information"}:
        unknown = deciding_unknowns(facts)
        if unknown:
            notes.append("Bạn chưa cho biết: " + ", ".join(UNKNOWN_LABELS[name] for name in unknown)
                         + ". Câu trả lời có thể làm thay đổi kết luận.")
        notes.append("Ứng dụng chưa hỏi về đột quỵ, chỉ số HDL và triglycerid, hội chứng buồng trứng đa nang "
                     "và dấu hiệu kháng insulin. Đây cũng là các yếu tố trong tiêu chí của Bộ Y tế.")
    return Recommendation(level=level, headline=HEADLINES[level], reasons=tuple(reasons), notes=tuple(notes),
                          criteria_met=met)
