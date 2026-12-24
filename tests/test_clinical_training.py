import numpy as np
import pandas as pd
import pytest

from src.data.profile import CLINICAL12
from src.prediction.training import fit_hgb, validate_training_frame


def training_frame():
    rng = np.random.default_rng(4)
    n = 120
    frame = pd.DataFrame({
        "_AGE80": rng.integers(18, 81, n), "BMI": rng.uniform(18, 42, n),
        "SEXVAR": rng.integers(1, 3, n), "GENHLTH": rng.integers(1, 6, n),
        "BPHIGH6": rng.integers(1, 5, n), "TOLDHI3": rng.integers(1, 3, n),
        "CHCKDNY2": rng.integers(1, 3, n), "CHECKUP1": rng.integers(1, 5, n),
        "EXERANY2": rng.integers(1, 3, n), "CVDINFR4": rng.integers(1, 3, n),
        "DIFFWALK": rng.integers(1, 3, n), "MENTHLTH": rng.integers(0, 31, n),
        "target": rng.integers(0, 2, n), "survey_year": 2025, "_STATE": 1,
    })
    frame.loc[0, "TOLDHI3"] = np.nan
    return frame


def test_training_keeps_only_clinical_features_and_supports_missing():
    frame = training_frame()
    model = fit_hgb(frame, max_iter=3)
    assert tuple(model.feature_names_in_) == CLINICAL12
    assert np.isfinite(model.predict_proba(frame[list(CLINICAL12)])).all()


@pytest.mark.parametrize("field,value", [("target",4),("MENTHLTH",88),("_AGE80",17),("BMI",np.inf)])
def test_bad_training_codes_are_rejected(field, value):
    frame = training_frame()
    frame.loc[0,field] = value
    with pytest.raises(ValueError):
        validate_training_frame(frame)
