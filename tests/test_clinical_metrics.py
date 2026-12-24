import numpy as np
import pandas as pd
import pytest

from src.evaluation.clinical import assess_group, calibrated_probabilities, clustered_intervals, predictions_for_frame


def test_calibration_matches_float64_scalar_inference_for_float32_mlp_scores():
    from scipy.special import expit, logit

    class Calibration:
        def predict_proba(self, features):
            positive = expit(14 * features[:, 0] - 2)
            return np.column_stack([1 - positive, positive])

    scores = np.array([.467, .5, .542], dtype=np.float32)
    expected = np.array([expit(14 * logit(float(raw)) - 2) for raw in scores])
    np.testing.assert_array_equal(calibrated_probabilities(Calibration(), scores), expected)


def test_locked_predictions_are_scored_with_paired_constant_baseline():
    rows = pd.DataFrame({
        'label': [0, 1, 1, 0],
        'flagged': [False, True, False, True],
        'probability': [.1, .8, .4, .7],
        'constant_probability': [.5, .5, .5, .5],
    })
    result = assess_group(rows)
    assert result['recall'] == .5 and result['precision'] == .5
    assert result['brier'] == pytest.approx(.225)
    assert result['constant_brier'] == .25
    assert result['confusion'] == [[1, 1], [1, 1]]


def test_bootstrap_resamples_whole_states_and_reports_undefined_subgroups():
    rows = pd.DataFrame({
        'state': [1, 1, 2, 2],
        'label': [1, 0, 1, 0],
        'flagged': [True, True, False, False],
        'probability': [.8, .8, .2, .2],
        'constant_probability': [.5, .5, .5, .5],
    })
    result = clustered_intervals(rows, n_boot=300)
    assert result['clusters'] == 2
    assert result['recall']['ci95'] == [0., 1.]
    assert result['precision']['valid_replicates'] < 300
    assert result['brier']['ci95'] == pytest.approx([.34, .34])
    assert assess_group(rows.iloc[:0])['recall'] is None


def test_evaluation_frame_uses_locked_raw_threshold_and_separates_form_coverage():
    from src.data.profile import CLINICAL12
    rows = pd.DataFrame([{key: 1 for key in CLINICAL12}] * 2)
    rows['_AGE80'] = [23, 65]
    rows.loc[1, 'BMI'] = np.nan
    rows['_STATE'] = [1, 2]
    rows['survey_year'] = [2025, 2025]
    rows['source_row'] = [3, 5]
    rows['target'] = [1, 0]
    result = predictions_for_frame(rows, np.array([.7, .2]), np.array([.4, .1]), .6, .15)
    assert result.flagged.tolist() == [True, False]
    assert result.demo_supported.tolist() == [True, False]
    assert result.missing_features.tolist() == [0, 1]
