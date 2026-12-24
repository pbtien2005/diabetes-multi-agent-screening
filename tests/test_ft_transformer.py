import joblib
import numpy as np
import pandas as pd
import pytest
import torch

from src.data.profile import CLINICAL12
from src.prediction.ft_transformer import DEFAULT_CONFIG, FTModel, FTPreprocessor, fit_ft, fit_ft_candidate

SMALL = {**DEFAULT_CONFIG, "d": 16, "blocks": 1, "heads": 2, "ffn": 32, "epochs": 4, "batch": 64, "lr": 2e-3}


def frame(seed=42, n=512):
    rng = np.random.default_rng(seed)
    data = pd.DataFrame({
        '_AGE80': rng.integers(18, 81, n), 'BMI': rng.uniform(18, 42, n),
        'SEXVAR': rng.integers(1, 3, n), 'GENHLTH': rng.integers(1, 6, n),
        'BPHIGH6': rng.integers(1, 5, n), 'TOLDHI3': rng.integers(1, 3, n),
        'CHCKDNY2': rng.integers(1, 3, n), 'CHECKUP1': rng.choice([1, 2, 3, 4, 8], n),
        'EXERANY2': rng.integers(1, 3, n), 'CVDINFR4': rng.integers(1, 3, n),
        'DIFFWALK': rng.integers(1, 3, n), 'MENTHLTH': rng.integers(0, 31, n),
        'survey_year': 2025, '_STATE': 1})
    data['target'] = data.BMI.gt(30).astype(int)
    data.loc[0, 'TOLDHI3'] = np.nan
    data.loc[1, 'MENTHLTH'] = np.nan
    data.loc[2, 'BMI'] = np.nan
    return data


def test_model_learns_signal_ignores_metadata_and_roundtrips(tmp_path):
    train, held = frame(), frame(seed=43, n=256)
    model = fit_ft(train, SMALL)
    probabilities = model.predict_proba(held)
    assert probabilities.shape == (256, 2) and np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1)
    assert probabilities[held.target.eq(1), 1].mean() > probabilities[held.target.eq(0), 1].mean()
    altered = held.copy()
    altered['target'] = 1 - altered.target
    altered['_STATE'] = 99
    altered['INCOME3'] = altered.target
    np.testing.assert_array_equal(model.predict_proba(altered), probabilities)
    path = tmp_path / 'ft.joblib'
    joblib.dump(model, path)
    np.testing.assert_allclose(joblib.load(path).predict_proba(held), probabilities, atol=1e-6)
    assert tuple(model.columns) == CLINICAL12
    assert len(model.training_history) == 4
    assert model.training_history[-1]['loss'] < model.training_history[0]['loss']


def test_missing_values_and_none_profiles_are_accepted():
    model = fit_ft(frame(), SMALL)
    profile = {name: frame(n=8).iloc[0][name] for name in CLINICAL12}
    profile['TOLDHI3'] = None
    profile['CHCKDNY2'] = None
    row = pd.DataFrame([profile])
    np.testing.assert_allclose(model.predict_proba(row), model.predict_proba(row.astype(float)))


def test_weights_state_roundtrip_reproduces_scores():
    data = frame()
    model = fit_ft(data, SMALL)
    clone = FTModel.from_state(model.config, model.preprocessor, model.model.state_dict())
    np.testing.assert_allclose(clone.predict_proba(data), model.predict_proba(data), atol=1e-6)


def test_seed_is_reproducible_and_input_not_mutated():
    data = frame()
    before = data.copy(deep=True)
    first = fit_ft(data, {**SMALL, "epochs": 2})
    second = fit_ft(data, {**SMALL, "epochs": 2})
    pd.testing.assert_frame_equal(data, before)
    np.testing.assert_array_equal(first.predict_proba(data), second.predict_proba(data))


def test_deterministic_flag_is_restored():
    before = torch.are_deterministic_algorithms_enabled()
    fit_ft(frame(n=128), {**SMALL, "epochs": 1})
    assert torch.are_deterministic_algorithms_enabled() == before


def test_preprocessor_unseen_and_missing_codes_map_to_zero_and_fit_ignores_holdout():
    data = frame()
    processor = FTPreprocessor().fit(data)
    probe = data.head(3).copy()
    probe.loc[probe.index[0], 'SEXVAR'] = np.nan
    probe.loc[probe.index[1], 'SEXVAR'] = 9
    categories, numbers, missing = processor.transform(probe)
    assert categories[0, 0] == 0 and categories[1, 0] == 0 and categories[2, 0] > 0
    outlier = data.head(1).copy()
    outlier['BMI'] = 99.8
    clipped = processor.transform(outlier)[1][0, 1]
    assert clipped <= (processor.bounds['BMI'][1] - processor.center['BMI']) / processor.scale['BMI'] + 1e-6
    missing_bmi = processor.transform(data.iloc[[2]])
    assert missing_bmi[2][0, 1] == 1 and missing_bmi[1][0, 1] == pytest.approx(
        (processor.median['BMI'] - processor.center['BMI']) / processor.scale['BMI'], abs=1e-6)


def test_invalid_codes_or_config_are_rejected():
    data = frame()
    data.loc[0, 'MENTHLTH'] = 88
    with pytest.raises(ValueError):
        fit_ft(data, SMALL)
    with pytest.raises(ValueError):
        fit_ft(frame(), {**SMALL, "heads": 3})
    with pytest.raises(ValueError):
        fit_ft_candidate({**SMALL, "family": "arbitrary"}, frame())
