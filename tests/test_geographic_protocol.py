import numpy as np
import pandas as pd
import pytest

from src.data.protocol import geographic_folds, select_threshold


def test_all_years_of_held_out_jurisdiction_are_excluded():
    frame = pd.DataFrame([
        {"survey_year": year, "_STATE": state, "target": j % 2}
        for year in [2021, 2023, 2025] for state in range(1, 7) for j in range(6)
    ])
    seen = []
    for fit_idx, hold_idx in geographic_folds(frame, n_splits=3):
        fit, hold = frame.iloc[fit_idx], frame.iloc[hold_idx]
        assert not set(fit._STATE).intersection(hold._STATE)
        assert hold.survey_year.eq(2025).all()
        seen.extend(hold_idx)
    assert sorted(seen) == frame.index[frame.survey_year.eq(2025)].tolist()


def test_threshold_has_required_recall_and_best_available_precision():
    y = np.array([1, 0, 1, 0, 1, 1, 0, 1, 0, 0])
    score = np.array([.9, .8, .7, .6, .5, .4, .3, .2, .1, .05])
    t = select_threshold(y, score, min_recall=.8)
    assert t == pytest.approx(.4)
    assert ((score >= t) & (y == 1)).sum() / y.sum() >= .8


def test_threshold_rejects_degenerate_labels():
    with pytest.raises(ValueError):
        select_threshold(np.zeros(3), np.array([.1, .2, .3]))
