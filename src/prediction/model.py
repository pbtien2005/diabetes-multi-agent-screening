"""Shared preprocessing, network and input contract for BRFSS inference."""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn

FEATURES = ["_AGE80", "BMI", "SEXVAR", "GENHLTH", "BPHIGH6", "TOLDHI3",
            "EXERANY2", "SMOKE100", "CVDINFR4", "CVDCRHD4", "CVDSTRK3"]
NUMERIC = FEATURES[:2]
CATEGORIES = {"SEXVAR": [1, 2], "GENHLTH": [1, 2, 3, 4, 5],
              "BPHIGH6": [1, 2, 3, 4], **{c: [1, 2] for c in FEATURES[5:]}}


def clean_features(frame):
    if set(frame.columns) != set(FEATURES):
        raise ValueError(f"Expected exactly these columns: {FEATURES}")
    result = frame[FEATURES].apply(pd.to_numeric, errors="raise").astype(float)
    for name, valid in CATEGORIES.items():
        result[name] = result[name].mask(result[name].isin([7, 9]))
        if not result[name].dropna().isin(valid).all():
            raise ValueError(f"Invalid survey code in {name}")
    if not result._AGE80.dropna().between(18, 80).all():
        raise ValueError("_AGE80 must be in [18, 80]; 80 represents 80 or older")
    if not result.BMI.dropna().between(0.01, 99.99).all():
        raise ValueError("BMI must be in kg/m², in [0.01, 99.99]")
    return result


def make_preprocessor():
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value=-1)),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                 categories=[[-1] + CATEGORIES[c] for c in FEATURES[2:]])),
    ])
    return ColumnTransformer([("numeric", numeric, NUMERIC),
                              ("categorical", categorical, FEATURES[2:])])


def make_network(input_dim):
    return nn.Sequential(nn.Linear(input_dim, 64), nn.ReLU(), nn.Dropout(0.2),
                         nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))


def neural_scores(model, data):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([torch.sigmoid(model(batch)).flatten().cpu().numpy()
                               for batch in torch.from_numpy(data).split(8192)])


class Predictor:
    def __init__(self, bundle_path):
        self.path = Path(bundle_path)
        self.metadata = json.loads((self.path / "metadata.json").read_text(encoding="utf-8"))
        if self.metadata["family"] == "mlp":
            self.preprocessor = joblib.load(self.path / "preprocessor.joblib")
            self.model = make_network(self.metadata["input_dim"])
            state = torch.load(self.path / "weights.pt", map_location="cpu", weights_only=True)
            self.model.load_state_dict(state)
        else:
            self.model = joblib.load(self.path / "pipeline.joblib")

    def scores(self, frame):
        clean = clean_features(frame)
        if self.metadata["family"] == "mlp":
            data = self.preprocessor.transform(clean).astype(np.float32)
            return neural_scores(self.model, data)
        return self.model.predict_proba(clean)[:, 1]

    def predict(self, profile):
        frame = pd.DataFrame([profile])
        score = float(self.scores(frame)[0])
        threshold = self.metadata["threshold"]
        return {"model_id": self.metadata["model_id"], "model_score": score,
                "threshold": threshold, "flagged": bool(score >= threshold),
                "target": "self_reported_diabetes_diagnosis",
                "score_type": "uncalibrated_model_score",
                "missing_features": frame[FEATURES].columns[clean_features(frame).isna().iloc[0]].tolist()}
