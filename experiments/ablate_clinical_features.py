"""Hold HGB training fixed and compare clinical12 with all 22 harmonized fields."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier

from src.data.profile import CLINICAL12, CONTINUOUS
from src.data.protocol import geographic_folds, select_threshold
from src.evaluation.clinical import predictions_for_frame, summarize_predictions
from src.prediction.registry import file_hash
from src.prediction.study import calibrate, write_json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/brfss_multiyear'
OUTPUT = ROOT / 'reports/clinical12_hgb_ablation'
ALL22 = (*CLINICAL12, 'SMOKE100', 'CVDCRHD4', 'CVDSTRK3', 'PHYSHLTH',
         'EDUCA', '_SMOKER3', 'INCOME3', 'EMPLOY1', 'MARITAL', 'MEDCOST1')


def fit(frame, features):
    model = HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=63,
        learning_rate=.05, class_weight='balanced', early_stopping=False, random_state=2025,
        categorical_features=[name not in (*CONTINUOUS, 'PHYSHLTH') for name in features])
    weights = np.where(frame._AGE80.le(44) & frame.target.eq(1), 1.5, 1.)
    return model.fit(frame[list(features)], frame.target, sample_weight=weights)


def main():
    paths = {name: DATA / f'{name}.csv' for name in ['train', 'validation']}
    train, validation = (pd.read_csv(paths[name]) for name in ['train', 'validation'])
    assert train.split.eq('train').all() and validation.split.eq('validation').all()
    assert validation.survey_year.eq(2025).all() and not set(train._STATE) & set(validation._STATE)
    current = train.survey_year.eq(2025).to_numpy()
    y = train.target.to_numpy()[current]
    prior = float(y.mean())
    results = {}
    for name, features in [('HGB12', CLINICAL12), ('HGB22', ALL22)]:
        scores = np.full(len(train), np.nan)
        for fold, (fit_rows, held_rows) in enumerate(geographic_folds(train)):
            print('FIT_ABLATION', name, fold, len(fit_rows), flush=True)
            model = fit(train.iloc[fit_rows], features)
            scores[held_rows] = model.predict_proba(train.iloc[held_rows][list(features)])[:, 1]
        assert np.isfinite(scores[current]).all() and np.isnan(scores[~current]).all()
        threshold = select_threshold(y, scores[current])
        calibration = calibrate(y, scores[current])
        model = fit(train, features)
        raw = model.predict_proba(validation[list(features)])[:, 1]
        probability = calibration.predict_proba(
            logit(np.clip(raw, 1e-8, 1 - 1e-8)).reshape(-1, 1))[:, 1]
        predictions = predictions_for_frame(validation, raw, probability, threshold, prior)
        results[name] = {'features': list(features), 'threshold': threshold,
                         'validation': summarize_predictions(predictions)}
        OUTPUT.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(OUTPUT / f'{name.lower()}_validation_predictions.csv', index=False)
    report = {'status': 'complete', 'models': results, 'external_test_read': False,
              'data_hashes': {name: file_hash(path) for name, path in paths.items()},
              'fit_recipe': 'Same train rows, geographic 3-fold OOF2025, HGB 63 leaves and 200 rounds, same weights and recall target.',
              'comparison_scope': 'Reused development validation. HGB22 adds non-demo variables and does not enter demo selection.'}
    write_json(OUTPUT / 'evaluation.json', report)
    print(json.dumps({name: item['validation']['all_records'] for name, item in results.items()}))


if __name__ == '__main__':
    main()
