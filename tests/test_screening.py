import json
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.data.profile import bmi_from, validate_profile
from src.screening import HEADLINES, UNKNOWN_LABELS, ScreeningAnswers, deciding_unknowns, moh_reasons, recommend


HEALTHY = {"_AGE80": 30, "BMI": 21, "SEXVAR": 2, "BPHIGH6": 3, "TOLDHI3": 2, "CVDINFR4": 2, "CVDCRHD4": 2, "EXERANY2": 1}
NO_HISTORY = {"diagnosed": False, "relative_diabetes": False, "gestational_diabetes": False, "glucose_test": "never"}
RISKS = [{"BPHIGH6": 1}, {"CVDINFR4": 1}, {"CVDCRHD4": 1}, {"EXERANY2": 2}, {"relative_diabetes": True}]
DEMO = json.loads((Path(__file__).parents[1] / "examples/demo_profiles.json").read_text(encoding="utf-8"))["profiles"]


def advise(flagged=False, **changes):
    values = {**HEALTHY, **{k: v for k, v in changes.items() if k not in NO_HISTORY}}
    answers = {**NO_HISTORY, **{k: v for k, v in changes.items() if k in NO_HISTORY}}
    return recommend(values, flagged, ScreeningAnswers(**answers))


def facts(**changes):
    return {**HEALTHY, **NO_HISTORY, **changes}


def codes(items):
    return [item.code for item in items]


@pytest.mark.parametrize("age,met", [(18, False), (44, False), (45, True), (80, True), (None, False)])
def test_age_limit(age, met):
    assert advise(_AGE80=age).criteria_met is met


@pytest.mark.parametrize("risk", RISKS, ids=lambda risk: next(iter(risk)))
@pytest.mark.parametrize("bmi,expected", [(22.9, []), (23, ["bmi_23_with_risk"]), (None, [])])
def test_each_risk_factor_counts_only_from_bmi_23(risk, bmi, expected):
    assert codes(moh_reasons(facts(BMI=bmi, **risk))) == expected


@pytest.mark.parametrize("changes", [{}, {"BPHIGH6": 2}, {"BPHIGH6": 4}, {"BPHIGH6": None}, {"TOLDHI3": 1},
                                     {"EXERANY2": None}, {"relative_diabetes": None}])
def test_high_bmi_without_a_counted_risk_factor_is_not_enough(changes):
    assert moh_reasons(facts(BMI=40, **changes)) == []


@pytest.mark.parametrize("sex,answer,met", [(2, True, True), (2, False, False), (2, None, False),
                                            (1, True, False), (None, True, False)])
def test_gestational_diabetes_counts_only_for_women(sex, answer, met):
    assert advise(SEXVAR=sex, gestational_diabetes=answer).criteria_met is met


def test_every_criterion_and_risk_factor_is_listed():
    reasons = moh_reasons(facts(_AGE80=60, BMI=30, gestational_diabetes=True, **{k: v for risk in RISKS for k, v in risk.items()}))
    assert codes(reasons) == ["age_45", "bmi_23_with_risk", "gestational_diabetes"]
    for label in ("tăng huyết áp", "nhồi máu cơ tim", "bệnh mạch vành", "không tập thể dục", "bố mẹ"):
        assert label in reasons[1].text


@pytest.mark.parametrize("met,flagged,level", [
    (True, True, "test_soon"), (True, False, "test_routine"), (True, None, "test_routine"),
    (False, True, "consider_testing"), (False, False, "no_immediate_need"), (False, None, "insufficient_information"),
])
@pytest.mark.parametrize("test", ["never", "normal_within_1y", "normal_1_to_3y", "normal_over_3y", "above_normal",
                                  "result_unknown", None])
def test_level_precedence(met, flagged, level, test):
    age = 60 if met else 30
    if test == "above_normal":
        level = "follow_up_result"
    elif test == "normal_within_1y" and (met or flagged):
        level = "recently_tested"
    result = advise(flagged, _AGE80=age, glucose_test=test)
    assert (result.level, result.headline, result.criteria_met) == (level, HEADLINES[level], met)
    retest = test in ("normal_1_to_3y", "normal_over_3y") and (met or bool(flagged))
    assert ("retest_due" in codes(result.reasons)) is retest
    assert "không phải chẩn đoán" in result.notes[0] and "đi khám ngay" in result.notes[1]
    diagnosed = advise(flagged, _AGE80=age, glucose_test=test, diagnosed=True)
    assert diagnosed.level == "already_diagnosed" and codes(diagnosed.reasons) == ["diagnosed"]


@pytest.mark.parametrize("flagged,code", [(True, "model_flagged"), (False, "model_not_flagged"), (None, None)])
def test_model_reason_follows_the_flag(flagged, code):
    assert codes(advise(flagged).reasons) == ([code] if code else [])


@pytest.mark.parametrize("changes,expected", [
    ({}, set()),
    ({"_AGE80": None}, {"_AGE80"}),
    ({"BMI": None}, set()),
    ({"BMI": None, "BPHIGH6": 1, "relative_diabetes": None}, {"BMI"}),
    ({"BMI": None, "BPHIGH6": None, "relative_diabetes": None}, {"BMI", "BPHIGH6", "relative_diabetes"}),
    ({"BMI": 22.9, "relative_diabetes": None}, set()),
    ({"BMI": 23, "relative_diabetes": None, "EXERANY2": None}, {"relative_diabetes", "EXERANY2"}),
    ({"_AGE80": None, "BMI": None, "CVDINFR4": 1}, {"_AGE80", "BMI"}),
    ({"gestational_diabetes": None}, {"gestational_diabetes"}),
    ({"gestational_diabetes": None, "SEXVAR": 1}, set()),
    ({"gestational_diabetes": True, "SEXVAR": None}, {"SEXVAR"}),
    ({"gestational_diabetes": None, "SEXVAR": None}, {"SEXVAR", "gestational_diabetes"}),
    ({"gestational_diabetes": False, "SEXVAR": None}, set()),
    ({"TOLDHI3": None}, set()),
    ({"_AGE80": 45, "BMI": None, "relative_diabetes": None}, set()),
])
def test_only_unknowns_that_could_meet_the_criteria_are_named(changes, expected):
    assert set(deciding_unknowns(facts(**changes))) == expected
    notes = [note for note in advise(**changes).notes if note.startswith("Bạn chưa cho biết")]
    assert len(notes) == bool(expected)
    assert all(UNKNOWN_LABELS[name] in notes[0] for name in expected)


def test_no_answers_at_all_is_insufficient_information():
    result = recommend({}, None)
    assert result.level == "insufficient_information" and result.reasons == ()


@pytest.mark.parametrize("flagged", [True, False, None])
def test_reasons_do_not_depend_on_the_exact_age_or_bmi(flagged):
    first, second = (advise(flagged, _AGE80=age, BMI=bmi, BPHIGH6=1) for age, bmi in [(52, 29.41), (77, 38.6)])
    assert first == second


def test_false_alarm_note_matches_the_measured_group():
    path = Path(__file__).parents[1] / "reports/screening_rule/result.json"
    if not path.exists():
        pytest.skip("screening rule measurement is not available")
    levels = json.loads(path.read_text(encoding="utf-8"))["groups"]["18-44"]["levels"]
    false_alarms = round(10 * (1 - levels["consider_testing"]["positive_share"]))
    assert any(f"khoảng {false_alarms} trong 10 người" in note for note in advise(True).notes)


@pytest.mark.parametrize("answers", [{"diagnosed": 1}, {"diagnosed": "yes"}, {"relative_diabetes": 0},
                                     {"gestational_diabetes": "true"}, {"glucose_test": "normal"},
                                     {"glucose_test": True}, {"HbA1c": 6.1}])
def test_wrongly_typed_or_extra_answers_are_rejected(answers):
    with pytest.raises(ValidationError):
        ScreeningAnswers(**answers)


def test_results_are_frozen_and_inputs_unchanged():
    values, answers = dict(HEALTHY), ScreeningAnswers(relative_diabetes=True)
    result = recommend(values, True, answers)
    assert values == HEALTHY
    for item, field in ((result, "level"), (result.reasons[0], "text"), (answers, "diagnosed")):
        with pytest.raises(ValidationError):
            setattr(item, field, None)


@pytest.mark.parametrize("height,weight,expected", [(170, 85, 29.41), (100, 20, 20), (250, 300, 48)])
def test_bmi_from_height_and_weight(height, weight, expected):
    assert bmi_from(height, weight) == expected


@pytest.mark.parametrize("bad", [True, None, math.nan, math.inf, "100", 0, -100])
def test_bmi_rejects_invalid_numbers(bad):
    for pair in ((bad, 85), (170, bad)):
        with pytest.raises(ValueError):
            bmi_from(*pair)


@pytest.mark.parametrize("height,weight", [(99.9, 85), (250.1, 85), (1.7, 85), (170, 19.9), (170, 300.1)])
def test_bmi_rejects_values_outside_the_limits(height, weight):
    with pytest.raises(ValueError):
        bmi_from(height, weight)


@pytest.mark.parametrize("item,flagged,level", [
    (item, *expected) for item, expected in zip(DEMO, [
        (True, "test_soon"), (False, "no_immediate_need"), (False, "test_routine"), (True, "test_soon"),
        (True, "test_soon"), (False, "test_routine"), (None, "test_routine"), (False, "test_routine"),
        (False, "no_immediate_need"), (False, "test_routine"), (False, "recently_tested"),
        (True, "follow_up_result")], strict=True)
], ids=[item["id"] for item in DEMO])
def test_demo_profiles(item, flagged, level):
    values, answers = validate_profile(item["profile"]).values, item.get("answers", {})
    assert recommend(values, flagged, ScreeningAnswers(**answers)).level == level
    if item["id"] in {"demo11", "demo12"}:
        return
    # The extra answers fill the form in; they must not change what the older samples show.
    assert recommend(values, flagged).level == level


def test_only_samples_that_say_so_leave_questions_open():
    for item in DEMO:
        known = {**item["profile"], **item.get("answers", {})}
        assert (len(known) < 23 or None in known.values()) is ("hiếu" in item["title"]), item["id"]


@pytest.mark.parametrize("glucose_test", ["above_normal", "normal_within_1y"])
def test_unknowns_are_not_said_to_change_a_level_set_by_the_last_test(glucose_test):
    notes = advise(True, glucose_test=glucose_test, BMI=30, relative_diabetes=None).notes
    assert not any(note.startswith("Bạn chưa cho biết") for note in notes)


@pytest.mark.parametrize("answer,expected", [("never", True), (None, True), ("normal_over_3y", False)])
def test_routine_advice_tells_untested_people_to_get_a_first_test(answer, expected):
    result = advise(_AGE80=50, glucose_test=answer)
    assert result.level == "test_routine" and any("làm lần đầu" in note for note in result.notes) is expected
