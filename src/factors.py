"""Risk factors of one person: which apply, what the sources say and which can change.

Report keys built from this module:
  factors            list of FactorNote, in the order of FACTORS
  model_explanation  {"method": "factor_reference_comparison",
                      "items": [{"factor": id, "score_without": 0-1, "effect": "raises" | "no_increase"}]} or None
  summary            only after POST /v1/assessments/{id}/summary: {"status": "complete" | "partial" | "unavailable",
                      "claims": [{"statement", "citation_ids", "supports", "kind"}], "citations", "verification",
                      "llm_usage", "trace"}

Every sentence here was written in advance and checked against the quoted passage. No language
model takes part, and advice comes only from the sources, never from the prediction model.
"""
from dataclasses import dataclass, field
import re
from typing import Callable, Literal, Mapping

from pydantic import BaseModel, ConfigDict

from src.screening import MOH_SOURCE, ScreeningAnswers

GROUPS = {"change": "Bạn có thể thay đổi", "manage": "Bạn có thể kiểm soát cùng bác sĩ",
          "fixed": "Không thay đổi được nhưng cần biết", "related": "Bệnh có liên quan"}
EFFECTS = {"raises": "Mô hình: yếu tố này làm tăng điểm của bạn.",
           "no_increase": "Mô hình không tăng điểm vì yếu tố này. Lưu ý này đến từ tài liệu y khoa.",
           "not_used": "Mô hình không dùng câu trả lời này. Lưu ý này đến từ tài liệu y khoa.",
           "unknown": "Chưa có điểm của mô hình để so sánh."}
T2, RISK, LOWERS = "type2_diabetes", "HAS_RISK_FACTOR", "RISK_REDUCED_BY"
NIDDK = "niddk_prevention:1134:688625822e1511a5"
# Shown when the knowledge base is not loaded; tests keep them equal to the active release.
SOURCES = {
    "kcb_vi_risk": ("CÁC YẾU TỐ NGUY CƠ",
        "https://daithaoduong.kcb.vn/cac-yeu-to-nguy-co"),
    "kcb_vi_activity_prevention": ("VẬN ĐỘNG THỂ LỰC ĐỂ PHÒNG BỆNH",
        "https://daithaoduong.kcb.vn/van-dong-the-luc-de-phong-benh"),
    "kcb_vi_gestational": ("ĐÁI THÁO ĐƯỜNG THAI KỲ",
        "https://daithaoduong.kcb.vn/dai-thao-duong-thai-ky"),
    "bvnt_screening_day": ("HƯỞNG ỨNG NGÀY THẾ GIỚI PHÒNG CHỐNG BỆNH ĐÁI THÁO ĐƯỜNG: Hãy chủ động tầm soát phát hiện sớm bệnh đái tháo đường",
        "https://benhviennoitiet.vn/huong-ung-ngay-the-gioi-phong-chong-benh-dai-thao-duong-hay-chu-dong-tam-soat-phat-hien-som-benh-dai-thao-duong/"),
    "niddk_risk": ("Risk Factors for Type 2 Diabetes",
        "https://www.niddk.nih.gov/health-information/diabetes/overview/risk-factors-type-2-diabetes"),
    "niddk_prevention": ("Preventing Type 2 Diabetes",
        "https://www.niddk.nih.gov/health-information/diabetes/overview/preventing-type-2-diabetes"),
    "niddk_overview": ("What Is Diabetes?",
        "https://www.niddk.nih.gov/health-information/diabetes/overview/what-is-diabetes"),
    "mlp_genetics_type2": ("Type 2 diabetes",
        "https://medlineplus.gov/genetics/condition/type-2-diabetes/"),
    "mlp_cholesterol": ("Cholesterol Levels",
        "https://medlineplus.gov/lab-tests/cholesterol-levels/"),
    "who_diabetes": ("Diabetes",
        "https://www.who.int/news-room/fact-sheets/detail/diabetes"),
    "who_hearts_d_pdf": ("HEARTS-D: Diagnosis and management of type 2 diabetes",
        "https://iris.who.int/server/api/core/bitstreams/2a0b4f68-7155-4ad1-b543-945791e31830/content"),
}


@dataclass(frozen=True)
class Factor:
    id: str
    group: Literal["change", "manage", "fixed", "related"]
    title: str
    text: str
    applies: Callable[[Mapping], bool]
    # Exact source sentences behind the text, as (chunk ID, quote).
    passages: tuple[tuple[str, str], ...]
    # Knowledge-graph relations behind the text, as (head, predicate, tail, source to quote).
    relations: tuple[tuple[str, str, str, str], ...]
    # What the language model may be told, without any value of the person.
    summary_name: str
    # A summary may use these words only when the person has the factor.
    terms: str
    # Words that a passage about the factor contains, in either language.
    source_terms: str
    question: str
    # The same answers without the factor, for the comparison inside the model.
    without: Mapping[str, float] = field(default_factory=dict)
    official: bool = False
    # The advice of ``text`` in a few words, for a list. It says nothing that ``text`` does not say.
    short: str = ""


def _is(name, *values):
    return lambda facts: facts.get(name) in values


FACTORS = (
    Factor("bmi", "change", "BMI từ 23 trở lên",
           "Người gốc Á có BMI từ 23 được coi là thừa cân. Thừa cân làm tăng nguy cơ mắc đái tháo đường típ 2. "
           "Giảm 5–7% cân nặng có thể giúp phòng hoặc làm chậm bệnh.",
           lambda facts: (facts.get("BMI") or 0) >= 23,
           (("niddk_risk:2150:97e20f8da6ef2480", "Asian Americans are overweight if their BMI is 23 or higher"),
            (NIDDK, "You may be able to prevent or delay diabetes by losing 5 to 7 percent of your starting weight.")),
           ((T2, RISK, "overweight", "kcb_vi_risk"), (T2, LOWERS, "weight_management", "niddk_prevention")),
           "thừa cân", r"thừa cân|béo phì|giảm cân|cân nặng|\bbmi\b", r"weight|obes|thừa cân|cân nặng",
           "Thừa cân ảnh hưởng thế nào đến nguy cơ đái tháo đường típ 2 và nên giảm cân ra sao?", {"BMI": 22},
           short="giảm 5–7% cân nặng"),
    Factor("inactivity", "change", "Không tập thể dục trong 30 ngày qua",
           "Ít vận động làm tăng nguy cơ mắc đái tháo đường típ 2. Mục tiêu là vận động ít nhất 30 phút mỗi ngày, "
           "5 ngày mỗi tuần. Nếu lâu chưa vận động, hãy bắt đầu chậm rồi tăng dần.",
           _is("EXERANY2", 2),
           ((NIDDK, "Get at least 30 minutes of physical activity 5 days a week."),
            (NIDDK, "Start slowly to build up to your goal.")),
           ((T2, RISK, "physical_inactivity", "kcb_vi_risk"), (T2, LOWERS, "physical_activity", "kcb_vi_activity_prevention")),
           "ít vận động", r"(?:ít|không|thiếu|lười) (?:vận động|hoạt động|tập)", r"activ|vận động|hoạt động thể lực",
           "Vận động giúp phòng đái tháo đường típ 2 như thế nào và nên bắt đầu ra sao?", {"EXERANY2": 1},
           short="vận động 30 phút mỗi ngày, 5 ngày mỗi tuần"),
    Factor("smoking", "change", "Đang hút thuốc",
           "Hút thuốc làm tăng nguy cơ mắc đái tháo đường típ 2. Tránh thuốc lá là một cách giúp phòng hoặc làm chậm bệnh.",
           _is("_SMOKER3", 1, 2),
           (), ((T2, RISK, "smoking", "mlp_genetics_type2"), (T2, LOWERS, "smoking_cessation", "who_diabetes")),
           "hút thuốc", r"hút thuốc|thuốc lá", r"smok|tobacco|thuốc lá", "Hút thuốc liên quan thế nào đến đái tháo đường típ 2?", {"_SMOKER3": 4},
           short="tránh thuốc lá"),
    Factor("above_normal", "manage", "Lần xét nghiệm trước cao hơn bình thường",
           "Đường huyết cao hơn bình thường nhưng chưa tới mức chẩn đoán bệnh gọi là tiền đái tháo đường. "
           "Người có tiền đái tháo đường dễ mắc đái tháo đường típ 2 hơn về sau. "
           "Một lần đo cao chưa đủ để kết luận, nên hãy hỏi bác sĩ về kết quả đó.",
           _is("glucose_test", "above_normal"),
           (("niddk_overview:2175:ee36dddfef9f7410", "People with prediabetes have blood glucose levels that are higher than "
             "normal but not high enough to be diagnosed with type 2 diabetes."),),
           ((T2, RISK, "prediabetes", "niddk_overview"),),
           "đường huyết từng cao hơn bình thường", r"tiền đái tháo đường|tiền tiểu đường", r"prediabetes|higher than normal|cao hơn bình thường",
           "Tiền đái tháo đường là gì và làm sao để không tiến triển thành đái tháo đường típ 2?",
           short="hỏi bác sĩ về kết quả đó"),
    Factor("hypertension", "manage", "Tăng huyết áp",
           "Tăng huyết áp nằm trong các yếu tố nguy cơ của đái tháo đường típ 2. "
           "Hãy theo dõi huyết áp và điều trị theo hướng dẫn của bác sĩ.",
           _is("BPHIGH6", 1), (), ((T2, RISK, "hypertension", "kcb_vi_risk"),),
           "tăng huyết áp", r"huyết áp", r"blood pressure|huyết áp", "Tăng huyết áp liên quan thế nào đến đái tháo đường típ 2?", {"BPHIGH6": 3},
           short="theo dõi huyết áp, điều trị theo hướng dẫn của bác sĩ"),
    Factor("cholesterol", "manage", "Cholesterol cao",
           "Cholesterol cao có thể dẫn đến bệnh tim. WHO xếp bệnh tim mạch và các yếu tố nguy cơ của nó vào nhóm "
           "yếu tố nguy cơ của đái tháo đường típ 2. Bạn có thể làm giảm cholesterol, hãy hỏi bác sĩ cách phù hợp.",
           _is("TOLDHI3", 1),
           (("mlp_cholesterol:6362:ac465a0bdd19087b", "High cholesterol can lead to heart disease"),
            ("who_hearts_d_pdf:0:dc918db58d4b42f3", "cardiovascular disease and its risk factors"),
            ("mlp_cholesterol:1506:d5abe82d08c6f0a0", "If your test shows you have high cholesterol, you can take steps to lower it")),
           (), "cholesterol cao", r"cholesterol|mỡ máu|lipid", r"cholesterol",
           "Cholesterol cao liên quan thế nào đến đái tháo đường?", {"TOLDHI3": 2},
           short="hỏi bác sĩ cách làm giảm"),
    Factor("heart", "manage", "Bệnh tim mạch",
           "Bệnh tim mạch nằm trong các yếu tố nguy cơ của đái tháo đường típ 2. "
           "Hãy hỏi bác sĩ đang điều trị cho bạn về việc kiểm tra đường huyết.",
           lambda facts: facts.get("CVDINFR4") == 1 or facts.get("CVDCRHD4") == 1, (), ((T2, RISK, "heart_disease", "who_hearts_d_pdf"),),
           "bệnh tim mạch", r"tim mạch|bệnh tim|mạch vành|nhồi máu", r"heart|cardiovascular|tim mạch|\btim\b",
           "Bệnh tim mạch và đái tháo đường típ 2 liên quan với nhau thế nào?", {"CVDINFR4": 2, "CVDCRHD4": 2},
           short="hỏi bác sĩ về việc kiểm tra đường huyết"),
    Factor("age", "fixed", "Từ 45 tuổi trở lên",
           "Nguy cơ tăng theo tuổi. Bộ Y tế khuyến cáo xét nghiệm từ 45 tuổi.",
           lambda facts: (facts.get("_AGE80") or 0) >= 45,
           (("niddk_risk:546:4106a952bd27bd06", "the risk increases as a person gets older."),), ((T2, RISK, "age", "kcb_vi_risk"),),
           "tuổi cao", r"tuổi cao|lớn tuổi|cao tuổi|tuổi tác", r"\bage\b|older|tuổi", "Vì sao tuổi càng cao thì nguy cơ đái tháo đường típ 2 càng tăng?",
           {"_AGE80": 35}, official=True,
           short="nguy cơ tăng theo tuổi"),
    Factor("family", "fixed", "Bố mẹ, anh chị em ruột hoặc con mắc đái tháo đường",
           "Có người thân mắc bệnh làm tăng nguy cơ của bạn. Bạn không đổi được điều này, nhưng giữ cân nặng hợp lý "
           "và vận động đều có thể giúp bạn tránh một số yếu tố nguy cơ khác.",
           _is("relative_diabetes", True),
           (("niddk_risk:100:9133afd155289a6a", "you may be able to avoid some risk factors by maintaining a healthy weight "
             "and being physically active."),), ((T2, RISK, "family_history", "kcb_vi_risk"),),
           "có người thân mắc đái tháo đường", r"người thân|gia đình|di truyền|bố mẹ|cha mẹ", r"family|relatives|parent|gia đình",
           "Có người thân mắc đái tháo đường thì nguy cơ của tôi tăng thế nào?",
           short="giữ cân nặng hợp lý và vận động"),
    Factor("gestational", "fixed", "Từng bị đái tháo đường thai kỳ",
           "Người từng bị đái tháo đường thai kỳ dễ mắc đái tháo đường típ 2 về sau hơn. "
           "Nên xét nghiệm ít nhất 3 năm một lần.",
           lambda facts: facts.get("gestational_diabetes") is True and facts.get("SEXVAR") == 2,
           (("kcb_vi_gestational:324:d4c940294d143b17", "– Ở phụ nữ có tiền sử ĐTĐ thai kỳ nên thực hiện xét nghiệm để phát hiện "
             "sự phát triển ĐTĐ hay tiền ĐTĐ ít nhất mỗi 3 năm một lần."),
            ("niddk_prevention:3525:2fef1516e7a1a8f1", "Even if your gestational diabetes goes away, you still have a greater "
             "chance of developing type 2 diabetes within 5 to 10 years.")),
           ((T2, RISK, "gestational_history", "kcb_vi_risk"),),
           "từng bị đái tháo đường thai kỳ", r"thai kỳ|mang thai", r"gestational|thai kỳ",
           "Từng bị đái tháo đường thai kỳ thì cần theo dõi gì sau này?",
           short="xét nghiệm ít nhất 3 năm một lần"),
    Factor("kidney", "related", "Bệnh thận",
           "Đái tháo đường có thể âm thầm gây biến chứng ở thận. "
           "Nếu bạn có bệnh thận, hãy hỏi bác sĩ xem đã kiểm tra đường huyết chưa.",
           _is("CHCKDNY2", 1), (), (("diabetes", "CAN_COMPLICATE", "kidney_disease", "bvnt_screening_day"),),
           "bệnh thận", r"(?<!cẩn )\bthận\b(?! trọng)", r"kidney|\bthận\b", "Đái tháo đường ảnh hưởng đến thận như thế nào?", {"CHCKDNY2": 2},
           short="hỏi bác sĩ xem đã kiểm tra đường huyết chưa"),
)
BY_ID = {factor.id: factor for factor in FACTORS}
MODEL_ANSWERS = frozenset(name for factor in FACTORS for name in factor.without)


class FactorSource(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    title: str
    url: str
    chunk_id: str | None = None
    pdf_page: int | None = None
    quotes: tuple[str, ...] = ()


class FactorNote(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str
    group: Literal["change", "manage", "fixed", "related"]
    title: str
    text: str
    caution: str = ""
    model_effect: Literal["raises", "no_increase", "not_used", "unknown"]
    question: str
    sources: tuple[FactorSource, ...]


def person_factors(values: Mapping, answers: ScreeningAnswers | None = None) -> list[str]:
    """IDs of the factors the known answers show. An unknown answer never counts."""
    facts = {**values, **(answers or ScreeningAnswers()).model_dump()}
    return [factor.id for factor in FACTORS if factor.applies(facts)]


def caution(factor_id: str, values: Mapping) -> str:
    """A safety line for advice that does not suit everyone."""
    if factor_id == "inactivity" and (BY_ID["heart"].applies(values) or values.get("DIFFWALK") == 1):
        return "Bạn cho biết có bệnh tim mạch hoặc khó đi lại, nên hãy hỏi bác sĩ trước khi vận động nhiều hơn."
    if factor_id == "bmi" and values.get("SEXVAR") != 1 and (values.get("_AGE80") or 0) < 50:
        return "Nếu đang mang thai, hãy hỏi bác sĩ trước khi giảm cân."
    return ""


def comparisons(factor_ids) -> dict[str, dict[str, float]]:
    """For each factor the model reads: the answers to replace so that the factor is gone."""
    return {key: dict(BY_ID[key].without) for key in factor_ids if BY_ID[key].without}


def can_summarize(factor_ids) -> bool:
    """A summary connects factors, so it needs two of them, and something the person can change to start with."""
    return len(factor_ids) >= 2 and any(BY_ID[key].group == "change" for key in factor_ids)


def summary_evidence(claims, evidence) -> list[dict]:
    """Only the sentences the report already quotes: whole pages would bring in other factors, ages and units."""
    quotes = {}
    for claim in claims:
        for item in claim["supports"]:
            quotes.setdefault(item["chunk_id"], []).append(item["quote"])
    # Quotes from one list often contain each other, so keep the longest.
    kept = {key: [text for text in dict.fromkeys(texts) if not any(text != other and text in other for other in texts)]
            for key, texts in quotes.items()}
    return [{**item, "text": "\n".join(kept[item["chunk_id"]]), "graph_paths": []}
            for item in evidence if item["chunk_id"] in kept]


def summary_question(factor_ids) -> str:
    """The only text about the person that a language model receives: factor names, no values and no score."""
    names = "; ".join(BY_ID[key].summary_name for key in factor_ids)
    return (f"Một người có các yếu tố sau: {names}. Các yếu tố này liên quan với nhau và với đái tháo đường típ 2 thế nào? "
            "Người đó có thể thay đổi điều gì và nên bắt đầu từ đâu?")


# "thời điểm", "đặc điểm" and similar words are not scores.
SCORE_WORDS = re.compile(r"(?<!thời )(?<!đặc )(?<!quan )(?<!địa )(?<!ưu )(?<!nhược )\bđiểm (?:số|của|mô hình|sàng lọc|nguy cơ|sẽ)|(?:giảm|hạ|tăng) điểm")


def uncited_factors(statement: str, factor_ids, cited: str) -> list[str]:
    """Factors that the statement names although none of the passages it cites is about them."""
    text, cited = " ".join(statement.casefold().split()), cited.casefold()
    return [key for key in factor_ids
            if re.search(BY_ID[key].terms, text) and not re.search(BY_ID[key].source_terms, cited)]


def summary_errors(statement: str, factor_ids, cited: str | None = None) -> list[str]:
    """Checks that only matter for a personal summary, on top of the citation checks.

    ``cited`` is the text of the passages the statement cites. Every factor it names must occur there.
    """
    text = " ".join(statement.casefold().split())
    errors = []
    if any(re.search(factor.terms, text) for factor in FACTORS if factor.id not in factor_ids) or "rượu" in text:
        errors.append("factor_not_reported")
    if cited is not None and uncited_factors(statement, factor_ids, cited):
        errors.append("factor_not_cited")
    if SCORE_WORDS.search(text):
        errors.append("score_promise")
    if re.search(r"\d+ tuổi", text):
        errors.append("age_stated")
    return errors


def factor_supports(factor: Factor, passages: Mapping, relations) -> tuple[list[dict], list[dict]]:
    """Quotes and graph relations behind one factor that are really in the loaded knowledge base.

    ``passages`` maps chunk IDs to chunks. Returns ([{chunk_id, quote}], [relation]); both are empty
    unless every quote and relation of the factor is found.
    """
    supports, edges = [], []
    for chunk_id, quote in factor.passages:
        if quote not in passages.get(chunk_id, {}).get("text", ""):
            return [], []
        supports.append({"chunk_id": chunk_id, "quote": quote})
    for head, predicate, tail, source in factor.relations:
        found = next(((edge, chunk_id, span["quote"]) for edge in relations
                      if (edge["head"], edge["predicate"], edge["tail"]) == (head, predicate, tail)
                      and edge.get("polarity") != "negated" for span in edge["evidence"] for chunk_id in span["chunk_ids"]
                      if chunk_id.split(":")[0] == source and span["quote"] in passages.get(chunk_id, {}).get("text", "")), None)
        if found is None:
            return [], []
        edges.append(found[0])
        supports.append({"chunk_id": found[1], "quote": found[2]})
    return supports, edges


def factor_note(factor_id: str, values: Mapping, effect: str, supports=(), passages: Mapping | None = None) -> FactorNote:
    """What the report shows for one factor. Without ``supports`` the stored sources are named instead."""
    factor, sources = BY_ID[factor_id], []
    quotes = {}
    for item in supports:
        quotes.setdefault(item["chunk_id"], []).append(item["quote"])
    for chunk_id, texts in quotes.items():
        chunk = passages[chunk_id]
        sources.append(FactorSource(title=chunk["title"], url=chunk["url"], chunk_id=chunk_id,
                                    pdf_page=chunk.get("pdf_page"), quotes=tuple(dict.fromkeys(texts))))
    if not sources:
        names = dict.fromkeys([*(chunk.split(":")[0] for chunk, _ in factor.passages), *(row[3] for row in factor.relations)])
        sources = [FactorSource(title=SOURCES[name][0], url=SOURCES[name][1]) for name in names]
    if factor.official:
        sources.append(FactorSource(**MOH_SOURCE))
    return FactorNote(id=factor.id, group=factor.group, title=factor.title, text=factor.text,
                      caution=caution(factor_id, values), model_effect=effect, question=factor.question,
                      sources=tuple(sources))
