"""Shared clinical-model training helpers; no I/O or data split side effects."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from src.data.profile import CLINICAL12, CONTINUOUS, FEATURE_SCHEMA


def validate_training_frame(frame):
    if not set(CLINICAL12 + ("target",)).issubset(frame.columns):
        raise ValueError("missing training columns")
    if not frame.target.isin([0, 1]).all() or frame.target.nunique() != 2:
        raise ValueError("training requires both binary classes")
    for name in CLINICAL12:
        values = pd.to_numeric(frame[name], errors="raise").dropna()
        if not np.isfinite(values).all():
            raise ValueError(f"nonfinite training value: {name}")
        spec = FEATURE_SCHEMA[name]
        if spec["kind"] == "category":
            valid = values.isin(spec["choices"])
        else:
            valid = values.between(spec["min"], spec["max"])
            if spec["kind"] == "integer":
                valid &= values.eq(np.floor(values))
        if not valid.all():
            raise ValueError(f"unclean training codes: {name}")


def fit_hgb(frame, max_iter=200, max_leaf_nodes=63, seed=2025):
    validate_training_frame(frame)
    model = HistGradientBoostingClassifier(
        max_iter=max_iter, max_leaf_nodes=max_leaf_nodes, learning_rate=.05,
        class_weight="balanced", early_stopping=False, random_state=seed,
        categorical_features=[c not in CONTINUOUS for c in CLINICAL12],
    )
    weights = np.where(frame._AGE80.le(44) & frame.target.eq(1), 1.5, 1.)
    return model.fit(frame[list(CLINICAL12)], frame.target, sample_weight=weights)
