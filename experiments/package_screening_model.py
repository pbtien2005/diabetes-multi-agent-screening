"""Package the locked 19-input MLP of dataset_v3 for the app and check it against its test scores.

    python -m experiments.package_screening_model

Nothing is trained here. The old 12-input model stays in models/clinical12; start the
API with MODEL_REGISTRY=models/clinical12/registry.json to use it again.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from src.data.profile import FEATURE_SCHEMA, SCHEMA_VERSION, SCREENING19
from src.prediction.registry import file_hash, load_registered_predictor
from src.prediction.screening_mlp import ScreeningMLP

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "models/dataset_v3/mlp_chosen"
TARGET = ROOT / "models/screening19"
MODEL_ID = "screening19_mlp_v1"


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    locked = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    assert file_hash(SOURCE / "model.joblib") == locked["model_sha256"], "the trained model changed after it was locked"
    assert tuple(locked["features"]) == SCREENING19
    trained = joblib.load(SOURCE / "model.joblib")
    model = ScreeningMLP(SCREENING19, trained["processor"], trained["state"])
    calibrator = joblib.load(SOURCE / "calibrator.joblib")

    folder = TARGET / "mlp_v1"
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "calibrator": calibrator, "columns": list(SCREENING19),
                 "threshold": locked["threshold"]}, folder / "bundle.joblib")
    torch.save(trained["state"], folder / "weights.pt")
    joblib.dump(trained["processor"], folder / "preprocessor.joblib")
    write(folder / "training_history.json", trained["history"])
    write(folder / "manifest.json", {
        "schema_version": SCHEMA_VERSION, "model_id": MODEL_ID, "model_version": "1", "family": "mlp",
        "features": list(SCREENING19), "threshold": locked["threshold"], "threshold_rule": locked["threshold_rule"],
        "bundle_sha256": file_hash(folder / "bundle.joblib"), "target": "self_reported_diabetes_diagnosis",
        "status": "research_only", "negative_label_includes_prediabetes": True, "calibration": "sigmoid_validation",
        "architecture": "19 inputs, hidden layers 128 and 64, ReLU, dropout 0.2",
        "best_epoch": trained["best_epoch"], "source_model_sha256": locked["model_sha256"],
        "additional_artifact_hashes": {name: file_hash(folder / name) for name in
                                       ["weights.pt", "preprocessor.joblib", "training_history.json"]},
        "feature_schema": {name: FEATURE_SCHEMA[name] for name in SCREENING19},
    })
    write(TARGET / "registry.json", {"schema_version": 1, "model_id": MODEL_ID, "artifact_directory": "mlp_v1"})

    predictor = load_registered_predictor(TARGET / "registry.json")
    frame = pd.read_csv(ROOT / "data/processed/brfss_v3/test.csv", usecols=list(SCREENING19))
    saved = pd.read_csv(ROOT / "reports/dataset_v3/mlp_test_predictions.csv")
    score = predictor.model.predict_proba(frame)[:, 1]
    gap = float(np.abs(score - saved.score).max())
    changed = int(((score >= locked["threshold"]) != saved.flagged).sum())
    ready = frame.notna().sum(axis=1).ge(16) & frame._AGE80.notna() & frame.BMI.notna()
    singles = 0
    # The survey turns 'days per week' into fractions of 30 days; the form only takes whole days.
    whole = frame.ALC_DAYS.isna() | frame.ALC_DAYS.mod(1).eq(0)
    for row in frame[ready & whole].sample(200, random_state=1).index:
        profile = {k: None if pd.isna(v) else v for k, v in frame.loc[row].items()}
        result = predictor.predict(profile)
        assert abs(result.model_score - saved.score[row]) < 1e-5 and result.flagged == saved.flagged[row]
        assert abs(result.calibrated_score - saved.probability[row]) < 1e-5
        singles += 1
    flagged = saved.flagged[ready]
    label = saved.label[ready]
    check = {"status": "passed", "test_rows": len(frame), "largest_score_gap": gap, "changed_flags": changed,
             "single_profiles_checked": singles, "form_coverage": float(ready.mean()),
             "form_recall": float(flagged[label == 1].mean()), "form_precision": float(label[flagged].mean())}
    assert gap < 1e-5 and changed == 0, check
    write(folder / "verification.json", check)
    print(json.dumps(check, indent=2))


if __name__ == "__main__":
    main()
