import json
from pathlib import Path
import re

import pytest

from src.data.profile import SCREENING19, validate_profile
from src.factors import (
    BY_ID, FACTORS, GROUPS, SOURCES, caution, comparisons, factor_note, factor_supports, person_factors,
    can_summarize, summary_errors, summary_evidence, summary_question,
)
from src.screening import MOH_SOURCE, ScreeningAnswers

RELEASES = Path(__file__).resolve().parents[1] / "knowledge/rag_v2"
# Every answer known and no factor present.
HEALTHY = {"_AGE80": 30, "BMI": 21.0, "SEXVAR": 2, "GENHLTH": 2, "BPHIGH6": 3, "TOLDHI3": 2, "CHCKDNY2": 2,
           "CHECKUP1": 1, "EXERANY2": 1, "CVDINFR4": 2, "DIFFWALK": 2, "MENTHLTH": 0, "ALC_DAYS": 0, "BLIND": 2,
           "EMPLOY1": 1, "CHCCOPD3": 2, "HAVARTH": 2, "_SMOKER3": 4, "CVDCRHD4": 2}
NO = ScreeningAnswers(diagnosed=False, relative_diabetes=False, gestational_diabetes=False, glucose_test="never")


@pytest.fixture(scope="module")
def release():
    version = json.loads((RELEASES / "active.json").read_text(encoding="utf-8"))["version"]
    folder = RELEASES / "releases" / version
    chunks = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
    relations = json.loads((folder / "graph.json").read_text(encoding="utf-8"))["relations"]
    return {chunk["chunk_id"]: chunk for chunk in chunks}, relations


def test_healthy_answers_and_unknown_answers_show_no_factor():
    assert person_factors(HEALTHY, NO) == []
    assert person_factors(HEALTHY) == []
    assert person_factors(dict.fromkeys(SCREENING19), ScreeningAnswers()) == []


@pytest.mark.parametrize("changes, factor", [
    ({"BMI": 23.0}, "bmi"), ({"_AGE80": 45}, "age"), ({"EXERANY2": 2}, "inactivity"),
    ({"_SMOKER3": 1}, "smoking"), ({"_SMOKER3": 2}, "smoking"), ({"BPHIGH6": 1}, "hypertension"),
    ({"TOLDHI3": 1}, "cholesterol"), ({"CVDINFR4": 1}, "heart"), ({"CVDCRHD4": 1}, "heart"),
    ({"CVDINFR4": 1, "CVDCRHD4": None}, "heart"), ({"CHCKDNY2": 1}, "kidney"),
])
def test_one_answer_shows_exactly_its_factor(changes, factor):
    values = validate_profile({**HEALTHY, **changes}).values
    assert person_factors(values, NO) == [factor]


@pytest.mark.parametrize("changes", [
    {"BMI": 22.9}, {"_AGE80": 44}, {"_SMOKER3": 3}, {"BPHIGH6": 2}, {"BPHIGH6": 4},
    {"ALC_DAYS": 30}, {"CHECKUP1": 8}, {"GENHLTH": 5}, {"EMPLOY1": 8},
])
def test_answers_below_the_limits_or_without_a_source_are_not_factors(changes):
    assert person_factors({**HEALTHY, **changes}, NO) == []


@pytest.mark.parametrize("answers, factor", [
    ({"relative_diabetes": True}, "family"), ({"gestational_diabetes": True}, "gestational"),
    ({"glucose_test": "above_normal"}, "above_normal"),
])
def test_extra_answers_show_their_factor_which_the_model_does_not_read(answers, factor):
    assert person_factors(HEALTHY, ScreeningAnswers(**answers)) == [factor]
    assert comparisons([factor]) == {}


@pytest.mark.parametrize("sex", [1, None])
def test_only_women_get_the_gestational_factor(sex):
    assert person_factors({**HEALTHY, "SEXVAR": sex}, ScreeningAnswers(gestational_diabetes=True)) == []


def test_order_follows_the_table_and_groups_are_known():
    values = {**HEALTHY, "_AGE80": 60, "BMI": 30, "CHCKDNY2": 1, "TOLDHI3": 1}
    assert person_factors(values, NO) == ["bmi", "cholesterol", "age", "kidney"]
    order = [list(GROUPS).index(factor.group) for factor in FACTORS]
    assert order == sorted(order) and len(BY_ID) == len(FACTORS)


def test_removing_a_factor_gives_valid_answers_without_it():
    for key, answers in comparisons(BY_ID).items():
        values = validate_profile({**HEALTHY, **answers}).values
        assert not BY_ID[key].applies(values), key


@pytest.mark.parametrize("factor, changes, expected", [
    ("inactivity", {"CVDINFR4": 1}, "hỏi bác sĩ"), ("inactivity", {"DIFFWALK": 1}, "hỏi bác sĩ"), ("inactivity", {}, ""),
    ("bmi", {}, "mang thai"), ("bmi", {"SEXVAR": None}, "mang thai"), ("bmi", {"SEXVAR": 1}, ""),
    ("bmi", {"_AGE80": 50}, ""), ("smoking", {"CVDINFR4": 1}, ""),
])
def test_cautions(factor, changes, expected):
    line = caution(factor, {**HEALTHY, **changes})
    assert expected in line if expected else line == ""


def test_the_language_model_only_receives_factor_names():
    question = summary_question(BY_ID)
    assert re.findall(r"\d+", question) == re.findall(r"(?<=típ )\d", question)
    assert "BMI" not in question and "điểm" not in question
    assert all(factor.summary_name in question for factor in FACTORS)
    assert "hút thuốc" not in summary_question(["bmi", "inactivity"])


@pytest.mark.parametrize("statement, errors", [
    ("Thừa cân và ít vận động cùng làm tăng nguy cơ đái tháo đường típ 2.", []),
    ("Hút thuốc làm tăng nguy cơ.", ["factor_not_reported"]),
    ("Huyết áp cao cũng cần được theo dõi.", ["factor_not_reported"]),
    ("Uống ít RƯỢU giúp phòng bệnh.", ["factor_not_reported"]),
    ("Giảm cân thì điểm sẽ thấp hơn.", ["score_promise"]),
    ("Vận động đều giúp giảm điểm sàng lọc.", ["score_promise"]),
    ("Vận động đều có thể hạ  điểm của bạn.", ["score_promise"]),
    ("Đây là thời điểm của những thay đổi nhỏ.", []),
    ("Đặc điểm của lối sống lành mạnh là vận động đều.", []),
    ("Ưu điểm của vận động là dễ bắt đầu.", []),
    ("Hãy cẩn thận và thận trọng khi bắt đầu vận động.", []),
    ("Đái tháo đường có thể gây hại cho thận.", ["factor_not_reported"]),
])
def test_summary_checks(statement, errors):
    assert summary_errors(statement, ["bmi", "inactivity"]) == errors


def test_every_factor_name_passes_its_own_summary_check():
    for factor in FACTORS:
        assert summary_errors(factor.summary_name, [factor.id]) == [], factor.id


def test_note_without_the_knowledge_base_names_the_stored_sources():
    for factor in FACTORS:
        note = factor_note(factor.id, HEALTHY, "unknown")
        assert note.sources and all(source.title and source.url.startswith("https://") for source in note.sources)
        assert all(source.chunk_id is None and source.quotes == () for source in note.sources)
        assert (note.sources[-1].url == MOH_SOURCE["url"]) == factor.official


def test_supports_are_all_or_nothing(release):
    passages, relations = release
    factor = BY_ID["bmi"]
    first = factor.passages[0][0]
    assert factor_supports(factor, {}, relations) == ([], [])
    assert factor_supports(factor, passages, []) == ([], [])
    assert factor_supports(factor, {**passages, first: {**passages[first], "text": "changed"}}, relations) == ([], [])


@pytest.mark.parametrize("factor", FACTORS, ids=lambda factor: factor.id)
def test_every_sentence_stands_on_the_active_release(release, factor):
    passages, relations = release
    supports, edges = factor_supports(factor, passages, relations)
    assert len(supports) == len(factor.passages) + len(factor.relations) and supports
    assert [(edge["head"], edge["predicate"], edge["tail"]) for edge in edges] == [row[:3] for row in factor.relations]
    assert all(item["quote"] in passages[item["chunk_id"]]["text"] for item in supports)
    note = factor_note(factor.id, HEALTHY, "raises", supports, passages)
    assert {quote for source in note.sources for quote in source.quotes} == {item["quote"] for item in supports}
    # Every number comes from a quote, except the ministry's age limit, which has its own source.
    quoted = set(re.findall(r"\d+", " ".join(item["quote"] for item in supports)))
    allowed = quoted | {"2"} | ({"45"} if factor.official else set())
    assert set(re.findall(r"\d+", factor.text)) <= allowed


def test_stored_sources_equal_the_active_release(release):
    current = {chunk["source_id"]: (chunk["title"], chunk["url"]) for chunk in release[0].values()}
    assert SOURCES == {name: current[name] for name in SOURCES}
    used = {chunk.split(":")[0] for factor in FACTORS for chunk, _ in factor.passages}
    assert set(SOURCES) == used | {row[3] for factor in FACTORS for row in factor.relations}


def test_summary_needs_two_factors_and_one_that_can_change():
    assert can_summarize(["bmi", "age"]) and can_summarize(["smoking", "heart"])
    for factor_ids in ([], ["bmi"], ["age", "hypertension", "heart"]):
        assert not can_summarize(factor_ids)
    assert summary_errors("Bạn từ 35 tuổi trở lên.", ["age"]) == ["age_stated"]


def test_summary_evidence_holds_only_the_longest_quotes():
    evidence = [{"chunk_id": name, "text": "Long page. " + name, "graph_paths": [1]} for name in ("a", "b", "c")]
    claims = [{"supports": [{"chunk_id": "a", "quote": "One"}, {"chunk_id": "a", "quote": "One and two"}]},
              {"supports": [{"chunk_id": "a", "quote": "One"}, {"chunk_id": "b", "quote": "Three"}]}]
    assert [(item["chunk_id"], item["text"]) for item in summary_evidence(claims, evidence)] == [("a", "One and two"), ("b", "Three")]
    assert all(item["graph_paths"] == [] for item in summary_evidence(claims, evidence))
    assert evidence[0]["text"] == "Long page. a"


def test_every_factor_named_in_a_summary_must_occur_in_a_cited_passage():
    text = "Thừa cân và cholesterol cao đều làm tăng nguy cơ."
    assert summary_errors(text, ["bmi", "cholesterol"], "– Thừa cân") == ["factor_not_cited"]
    assert summary_errors(text, ["bmi", "cholesterol"], "– Thừa cân\nHave high Cholesterol levels.") == []


def test_quotes_of_every_factor_contain_its_source_terms(release):
    for factor in FACTORS:
        quotes = " ".join(item["quote"] for item in factor_supports(factor, *release)[0]).casefold()
        assert re.search(factor.source_terms, quotes), factor.id
