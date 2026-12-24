"""Typed contracts for the clinical demo, independent of the legacy CLI."""
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.data.profile import validate_profile
from src.screening import ScreeningAnswers


TARGET = "self_reported_diabetes_diagnosis"


class AssessmentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    profile: dict[str, Any]
    question: str | None = Field(default=None, max_length=2000)
    answers: ScreeningAnswers | None = None

    @field_validator("profile")
    @classmethod
    def profile_is_valid(cls, value):
        validate_profile(value)
        return value


class PredictionResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False,
                              protected_namespaces=("model_validate", "model_dump"))
    model_id: str
    model_version: str
    model_score: float = Field(ge=0, le=1)
    calibrated_score: float | None = Field(default=None, ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    flagged: bool
    target: Literal["self_reported_diabetes_diagnosis"] = TARGET
    score_type: Literal["uncalibrated_model_score", "calibrated_survey_label_score"]
    missing_features: tuple[str, ...] = ()

    @model_validator(mode="after")
    def decision_matches_score(self):
        if self.flagged != (self.model_score >= self.threshold):
            raise ValueError("flagged must match the frozen model score and threshold")
        calibrated = self.calibrated_score is not None
        if calibrated != (self.score_type == "calibrated_survey_label_score"):
            raise ValueError("score_type must match the calibration artifact")
        return self


class ModelManifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="allow", allow_inf_nan=False,
                              protected_namespaces=("model_validate", "model_dump"))
    schema_version: Literal["clinical12.v1", "screening19.v1"]
    model_id: str = Field(pattern=r"^[a-zA-Z0-9_.-]+$")
    model_version: str
    family: Literal["lr", "hgb", "catboost", "mlp"]
    features: tuple[str, ...]
    threshold: float = Field(ge=0, le=1)
    bundle_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    target: Literal["self_reported_diabetes_diagnosis"]
    status: Literal["provisional", "validated", "research_only"]
