import math

import pytest
from pydantic import ValidationError

from src.contracts import AssessmentRequest, PredictionResult
from src.data.profile import CLINICAL12, CLINICAL12_VERSION, FEATURE_SCHEMA, SCREENING19, validate_profile


@pytest.fixture
def profile():
    return {
        "_AGE80": 52, "BMI": 29.4, "SEXVAR": 1, "GENHLTH": 3,
        "BPHIGH6": 1, "TOLDHI3": 1, "CHCKDNY2": 2, "CHECKUP1": 1,
        "EXERANY2": 2, "CVDINFR4": 2, "DIFFWALK": 2, "MENTHLTH": 0,
        "ALC_DAYS": 4, "BLIND": 2, "EMPLOY1": 1, "CHCCOPD3": 2,
        "HAVARTH": 2, "_SMOKER3": 3, "CVDCRHD4": 2,
    }


def test_complete_profile_is_ready_and_not_mutated(profile):
    original = dict(profile)
    result = validate_profile(profile)
    assert result.ready and result.known_count == 19
    assert list(result.values) == list(SCREENING19)
    assert profile == original


def test_unknowns_are_missing_not_negative_answers(profile):
    profile["TOLDHI3"] = None
    profile["CHCKDNY2"] = None
    result = validate_profile(profile)
    assert result.ready and result.known_count == 17
    assert result.values["TOLDHI3"] is None
    assert result.missing_features == ("TOLDHI3", "CHCKDNY2")


def test_incomplete_profile_requests_information(profile):
    profile.update(TOLDHI3=None, CHCKDNY2=None, CHECKUP1=None)
    assert validate_profile(profile).ready
    profile["BLIND"] = None
    result = validate_profile(profile)
    assert not result.ready
    assert "minimum_16_features" in result.reasons


def test_the_earlier_twelve_input_schema_still_works(profile):
    old = {name: profile[name] for name in CLINICAL12}
    assert validate_profile(old, CLINICAL12_VERSION).ready
    with pytest.raises(ValueError):
        validate_profile(profile, CLINICAL12_VERSION)


@pytest.mark.parametrize("required", ["_AGE80", "BMI"])
def test_required_features_cannot_be_missing(profile, required):
    del profile[required]
    result = validate_profile(profile)
    assert not result.ready
    assert required in result.missing_features


@pytest.mark.parametrize("field,value", [
    ("_AGE80", 17), ("_AGE80", 81), ("_AGE80", 55.2),
    ("BMI", 0), ("BMI", 100), ("BMI", math.nan), ("BMI", math.inf),
    ("BMI", True), ("BMI", "29.4"), ("SEXVAR", 3), ("GENHLTH", 6),
    ("BPHIGH6", 7), ("TOLDHI3", 9), ("CHECKUP1", 9),
    ("MENTHLTH", 88), ("MENTHLTH", -1), ("MENTHLTH", 31),
    ("ALC_DAYS", 31), ("BLIND", 9), ("EMPLOY1", 9), ("_SMOKER3", 0), ("CVDCRHD4", 7),
])
def test_invalid_values_are_rejected(profile, field, value):
    profile[field] = value
    with pytest.raises(ValueError):
        validate_profile(profile)


@pytest.mark.parametrize("extra", ["DIABETE4", "target", "survey_year", "INCOME3", "unknown"])
def test_unknown_or_label_fields_are_rejected(profile, extra):
    profile[extra] = 1
    with pytest.raises(ValueError):
        validate_profile(profile)


def test_original_brfss_categories_have_distinct_meanings(profile):
    assert FEATURE_SCHEMA["BPHIGH6"]["choices"][2] != FEATURE_SCHEMA["BPHIGH6"]["choices"][3]
    profile["BPHIGH6"] = 4
    profile["MENTHLTH"] = 30
    assert validate_profile(profile).ready


def test_request_validates_before_running_any_agent(profile):
    assert AssessmentRequest(profile=profile).profile == profile
    with pytest.raises(ValidationError):
        AssessmentRequest(profile={**profile, "target": 1})
    with pytest.raises(ValidationError):
        AssessmentRequest(profile=profile, question="x" * 2001)


def test_prediction_numeric_contract_is_immutable():
    result = PredictionResult(
        model_id="clinical12_hgb_v1", model_version="1", model_score=.6,
        calibrated_score=.25, threshold=.5, flagged=True,
        missing_features=(), score_type="calibrated_survey_label_score",
    )
    with pytest.raises(ValidationError):
        result.flagged = False
    assert result.target == "self_reported_diabetes_diagnosis"
    with pytest.raises(ValidationError):
        PredictionResult(**{**result.model_dump(), "flagged": False})
    with pytest.raises(ValidationError):
        PredictionResult(**{**result.model_dump(), "calibrated_score": 1.2})
