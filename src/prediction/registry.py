"""Load trusted versioned clinical model artifacts; keep legacy predictor intact."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pydantic import ValidationError
from scipy.special import logit

from src.contracts import ModelManifest, PredictionResult
from src.data.profile import FEATURE_SCHEMA, SCHEMAS, validate_profile


# A smaller difference in log-odds is too close to zero to call an increase.
MIN_LOG_ODDS_INCREASE = 0.05


class ArtifactError(RuntimeError):
    pass


def log_odds(score):
    return logit(np.clip(score, 1e-8, 1 - 1e-8))


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class ClinicalPredictor:
    def __init__(self, model_dir):
        path = Path(model_dir)
        try:
            self.manifest = ModelManifest.model_validate_json((path / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValidationError) as exc:
            raise ArtifactError("invalid or missing model manifest") from exc
        self.features = SCHEMAS[self.manifest.schema_version][0]
        if self.manifest.features != self.features:
            raise ArtifactError("model feature schema mismatch")
        bundle_path = path / "bundle.joblib"
        try:
            if file_hash(bundle_path) != self.manifest.bundle_sha256:
                raise ArtifactError("model artifact hash mismatch")
            # Only an operator-configured, hash-checked local artifact is loaded.
            self.bundle = joblib.load(bundle_path)
        except OSError as exc:
            raise ArtifactError("missing model artifact") from exc
        if tuple(self.bundle.get("columns", ())) != self.features:
            raise ArtifactError("bundle feature schema mismatch")
        if self.bundle.get("threshold") != self.manifest.threshold:
            raise ArtifactError("bundle threshold mismatch")
        self.model = self.bundle["model"]
        self.calibrator = self.bundle.get("calibrator")
        if not callable(getattr(self.model, "predict_proba", None)):
            raise ArtifactError("artifact does not support inference")

    def check(self, profile):
        """Validate only this model's inputs, so an older model still reads a newer form."""
        if set(profile).difference(FEATURE_SCHEMA):
            raise ValueError("profile contains unsupported fields")
        return validate_profile({key: profile.get(key) for key in self.features}, self.manifest.schema_version)

    def predict(self, profile):
        checked = self.check(profile)
        if not checked.ready:
            raise ValueError("incomplete profile; additional health information is required")
        frame = pd.DataFrame([checked.values], columns=self.features, dtype=float)
        raw = float(self.model.predict_proba(frame)[0, 1])
        probability = None
        if self.calibrator is not None:
            feature = np.array([[log_odds(raw)]])
            probability = float(self.calibrator.predict_proba(feature)[0, 1])
        return PredictionResult(
            model_id=self.manifest.model_id, model_version=self.manifest.model_version,
            model_score=raw, calibrated_score=probability,
            threshold=self.manifest.threshold, flagged=raw >= self.manifest.threshold,
            missing_features=checked.missing_features,
            score_type="calibrated_survey_label_score" if probability is not None else "uncalibrated_model_score",
        )

    def explain(self, profile, result, changes):
        """Compare the score with the score of the same answers without each factor.

        ``changes`` maps a factor to the answers that remove it, see ``src.factors.comparisons``.
        """
        checked = self.check(profile)
        if not checked.ready or result.model_id != self.manifest.model_id:
            raise ValueError("explanation needs a scored profile for this model")
        factors = [key for key, answers in changes.items() if set(answers) <= set(self.features)]
        items = []
        if factors:
            replaced = pd.DataFrame([{**checked.values, **changes[key]} for key in factors],
                                    columns=self.features, dtype=float)
            scores = np.asarray(self.model.predict_proba(replaced))[:, 1]
            if scores.shape != (len(factors),) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
                raise ArtifactError("invalid comparison scores")
            differences = log_odds(result.model_score) - log_odds(scores)
            items = [{"factor": key, "score_without": float(score),
                      "effect": "raises" if difference > MIN_LOG_ODDS_INCREASE else "no_increase"}
                     for key, score, difference in zip(factors, scores, differences)]
        return {"method": "factor_reference_comparison", "items": items}


def load_registered_predictor(registry_path):
    registry_path = Path(registry_path).resolve()
    record = json.loads(registry_path.read_text(encoding="utf-8"))
    artifact = (registry_path.parent / record["artifact_directory"]).resolve()
    if not artifact.is_relative_to(registry_path.parent):
        raise ArtifactError("artifact directory must stay inside the registry")
    predictor = ClinicalPredictor(artifact)
    if predictor.manifest.model_id != record["model_id"]:
        raise ArtifactError("registry model id mismatch")
    return predictor
