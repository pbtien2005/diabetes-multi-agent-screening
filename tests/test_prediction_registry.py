import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.data.profile import CLINICAL12, SCREENING19
from src.prediction.registry import ArtifactError, ClinicalPredictor, file_hash, load_registered_predictor


@pytest.fixture
def artifact(tmp_path):
    rng = np.random.default_rng(3)
    x = pd.DataFrame(rng.normal(size=(80, 12)), columns=CLINICAL12)
    y = (x.BMI + x.GENHLTH > 0).astype(int)
    model = LogisticRegression().fit(x, y)
    bundle = {"model": model, "calibrator": None, "columns": list(CLINICAL12), "threshold": .5}
    joblib.dump(bundle, tmp_path / "bundle.joblib")
    manifest = {
        "schema_version": "clinical12.v1", "model_id": "test_lr", "model_version": "1",
        "family": "lr", "features": list(CLINICAL12), "threshold": .5,
        "bundle_sha256": hashlib.sha256((tmp_path / "bundle.joblib").read_bytes()).hexdigest(),
        "target": "self_reported_diabetes_diagnosis", "status": "provisional",
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return tmp_path, bundle, manifest


def test_inference_matches_persisted_model(artifact):
    path, bundle, _ = artifact
    profile = dict(zip(CLINICAL12, [52, 29.4, 1, 3, 1, 1, 2, 1, 2, 2, 2, 0]))
    expected = bundle["model"].predict_proba(pd.DataFrame([profile], columns=CLINICAL12))[0, 1]
    result = ClinicalPredictor(path).predict(profile)
    assert result.model_score == pytest.approx(expected)
    assert result.calibrated_score is None
    assert result.flagged == (expected >= .5)
    assert result.score_type == "uncalibrated_model_score"


def test_incomplete_profile_does_not_run_model(artifact):
    path, _, _ = artifact
    with pytest.raises(ValueError, match="incomplete"):
        ClinicalPredictor(path).predict({"_AGE80": 52, "BMI": 29.4})


def test_tampered_bundle_is_rejected_before_deserialization(artifact):
    path, _, _ = artifact
    (path / "bundle.joblib").write_bytes(b"untrusted")
    with pytest.raises(ArtifactError, match="hash"):
        ClinicalPredictor(path)


def test_mismatched_feature_schema_is_rejected(artifact):
    path, _, manifest = artifact
    manifest["features"] = manifest["features"][:-1]
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ArtifactError, match="feature"):
        ClinicalPredictor(path)


def test_threshold_mismatch_is_rejected(artifact):
    path, _, manifest = artifact
    manifest["threshold"] = .2
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ArtifactError, match="threshold"):
        ClinicalPredictor(path)


PROFILE12 = dict(zip(CLINICAL12, [52, 29.4, 1, 3, 1, 1, 2, 1, 2, 2, 2, None]))


class StepModel:
    """Counts calls and scores .6 with BMI above 25 and high blood pressure, less without them."""
    def __init__(self):
        self.calls = []

    def predict_proba(self, frame):
        self.calls.append(frame.copy())
        score = .3 + .2 * (frame.BMI > 25) + .1 * (frame.BPHIGH6 == 1)
        return np.column_stack([1 - score, score])


def test_explanation_compares_each_factor_in_one_batch_and_keeps_the_decision(artifact):
    predictor = ClinicalPredictor(artifact[0])
    model = predictor.model = StepModel()
    before = dict(PROFILE12)
    result = predictor.predict(PROFILE12)
    changes = {"hypertension": {"BPHIGH6": 3}, "bmi": {"BMI": 22}, "age": {"_AGE80": 35},
               "smoking": {"_SMOKER3": 4}}
    explanation = predictor.explain(PROFILE12, result, changes)
    assert explanation["method"] == "factor_reference_comparison"
    # This twelve-input model never reads smoking, so that factor is left out.
    assert [(row["factor"], row["effect"]) for row in explanation["items"]] == [
        ("hypertension", "raises"), ("bmi", "raises"), ("age", "no_increase")]
    assert [row["score_without"] for row in explanation["items"]] == pytest.approx([.5, .4, .6])
    assert set(explanation["items"][0]) == {"factor", "score_without", "effect"}
    assert len(model.calls) == 2 and len(model.calls[1]) == 3
    for (_, row), answers in zip(model.calls[1].iterrows(), changes.values()):
        others = [name for name in CLINICAL12 if name not in answers]
        pd.testing.assert_series_equal(row[others], model.calls[0].iloc[0][others], check_names=False)
        assert row[list(answers)].to_dict() == answers
    assert PROFILE12 == before and predictor.predict(PROFILE12) == result and result.flagged


@pytest.mark.parametrize("changes", [{}, {"smoking": {"_SMOKER3": 4}}])
def test_nothing_to_compare_does_not_call_the_model(artifact, changes):
    predictor = ClinicalPredictor(artifact[0])
    predictor.model = StepModel()
    result = predictor.predict(PROFILE12)
    model = predictor.model = StepModel()
    assert predictor.explain(PROFILE12, result, changes) == {"method": "factor_reference_comparison", "items": []}
    assert model.calls == []


def test_only_a_clear_increase_counts(artifact):
    predictor = ClinicalPredictor(artifact[0])
    predictor.model = StepModel()
    result = predictor.predict(PROFILE12).model_copy(update={"model_score": .5})
    for score, effect in ((.48, "raises"), (.495, "no_increase"), (.7, "no_increase")):
        predictor.model = SimpleNamespace(predict_proba=lambda frame, score=score: np.array([[1 - score, score]]))
        assert predictor.explain(PROFILE12, result, {"bmi": {"BMI": 22}})["items"][0]["effect"] == effect


def test_explanation_rejects_unusable_input_and_scores(artifact):
    predictor = ClinicalPredictor(artifact[0])
    predictor.model = StepModel()
    result = predictor.predict(PROFILE12)
    changes = {"bmi": {"BMI": 22}}
    with pytest.raises(ValueError, match="scored profile"):
        predictor.explain({**PROFILE12, "BMI": None}, result, changes)
    with pytest.raises(ValueError, match="scored profile"):
        predictor.explain(PROFILE12, result.model_copy(update={"model_id": "other"}), changes)
    for reply in ([[0, np.nan]], [[-1, 2]], [[.5, .5], [.5, .5]]):
        predictor.model = SimpleNamespace(predict_proba=lambda frame, reply=reply: np.array(reply))
        with pytest.raises(ArtifactError, match="comparison"):
            predictor.explain(PROFILE12, result, changes)


def test_twelve_input_model_reads_the_newer_form(artifact):
    predictor = ClinicalPredictor(artifact[0])
    old = dict(zip(CLINICAL12, [52, 29.4, 1, 3, 1, 1, 2, 1, 2, 2, 2, 0]))
    new = {**old, "ALC_DAYS": 4, "_SMOKER3": 3}
    assert predictor.predict(new) == predictor.predict(old)
    with pytest.raises(ValueError, match="unsupported"):
        predictor.predict({**old, "target": 1})


def test_demo_model_is_the_nineteen_input_network():
    import torch
    root = Path(__file__).resolve().parents[1] / "models/screening19"
    predictor = load_registered_predictor(root / "registry.json")
    manifest = predictor.manifest
    assert manifest.family == "mlp" and manifest.features == SCREENING19
    for name, digest in manifest.additional_artifact_hashes.items():
        assert file_hash(root / "mlp_v1" / name) == digest
    weights = torch.load(root / "mlp_v1/weights.pt", map_location="cpu", weights_only=True)
    assert all(torch.equal(value, weights[key]) for key, value in predictor.model.model.state_dict().items())
    profile = dict.fromkeys(SCREENING19)
    profile.update({"_AGE80": 60, "BMI": 33.0, "SEXVAR": 1, "GENHLTH": 4, "BPHIGH6": 1, "CHCKDNY2": 2,
                    "CHECKUP1": 1, "EXERANY2": 2, "CVDINFR4": 2, "DIFFWALK": 1, "MENTHLTH": 0, "ALC_DAYS": 0,
                    "BLIND": 2, "EMPLOY1": 7, "CHCCOPD3": 2, "HAVARTH": 1})
    high = predictor.predict(profile)
    low = predictor.predict({**profile, "_AGE80": 25, "BMI": 21.0, "GENHLTH": 1, "BPHIGH6": 3, "DIFFWALK": 2})
    assert high.flagged and not low.flagged and low.calibrated_score < high.calibrated_score
    assert high.missing_features == ("TOLDHI3", "_SMOKER3", "CVDCRHD4")
