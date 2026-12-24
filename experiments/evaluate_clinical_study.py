"""Score already-frozen nested artifacts and reused geographic benchmarks."""
import argparse
import json
from pathlib import Path
import re

import pandas as pd

from src.data.profile import CLINICAL12
from src.evaluation.clinical import assess_group, calibrated_probabilities, predictions_for_frame, summarize_predictions
from src.prediction.registry import ClinicalPredictor, file_hash
from src.prediction.study import write_json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/brfss_multiyear'


def evaluate(run_id):
    output = ROOT / 'reports' / f'clinical12_{run_id}'
    artifacts = ROOT / 'models/clinical12' / run_id
    status = json.loads((output / 'status.json').read_text(encoding='utf-8'))
    if status['status'] != 'selection_complete' or status['external_holdouts_read']:
        raise RuntimeError('complete train-only selection before reading the reused benchmarks')
    predictions_path = output / 'outer_predictions.csv'
    if file_hash(predictions_path) != status['outer_predictions_sha256']:
        raise ValueError('outer predictions changed after selection')
    selection_path = output / 'final_selection.json'
    selection = json.loads(selection_path.read_text(encoding='utf-8'))
    train_path = DATA / 'train.csv'
    if file_hash(train_path) != status['source_signature']['train_sha256']:
        raise ValueError('training data changed since selection')
    outer = pd.read_csv(predictions_path, float_precision='round_trip')
    if not outer.survey_year.eq(2025).all() or outer.duplicated(['dataset_row', 'family']).any():
        raise ValueError('invalid outer prediction scope')
    if not outer.flagged.eq(outer.raw_score.ge(outer.threshold)).all():
        raise ValueError('outer threshold decisions changed')
    train = pd.read_csv(train_path, usecols=[*CLINICAL12, '_STATE', 'survey_year', 'target'])
    current = train.survey_year.eq(2025)
    prior = float(train.loc[current, 'target'].mean())
    missing_counts = train[list(CLINICAL12)].isna().sum(axis=1).to_numpy()
    outer['missing_features'] = missing_counts[outer.dataset_row.to_numpy()]
    summaries = {}
    for family, rows in outer.groupby('family'):
        if set(rows.dataset_row) != set(train.index[current]):
            raise ValueError('each family must cover exactly the 2025 train rows')
        summaries[family] = summarize_predictions(rows)
        summaries[family]['by_outer_fold'] = [
            {'fold': int(fold), **assess_group(group)} for fold, group in rows.groupby('outer_fold')]
    evaluation = {
        'run_id': run_id,
        'target': 'self_reported_diabetes_diagnosis',
        'selected_artifacts': selection['artifacts'],
        'outer': summaries,
        'reused_benchmarks': {},
        'selection_sha256': file_hash(selection_path),
        'limits': [
            'Outer metrics estimate the selection procedure within development jurisdictions.',
            'Validation and test jurisdictions were reused in earlier project experiments.',
            'Intervals resample held jurisdictions conditional on the fitted models.',
            'Scores are evaluated unweighted on survey respondents.',
        ],
    }
    held_states = set()
    for split in ['validation', 'test']:
        path = DATA / f'{split}.csv'
        frame = pd.read_csv(path)
        if not frame.split.eq(split).all() or not frame.survey_year.eq(2025).all():
            raise ValueError('unexpected reused benchmark rows')
        states = set(frame._STATE)
        if states & set(train._STATE) or states & held_states:
            raise ValueError('benchmark jurisdiction overlap')
        held_states.update(states)
        benchmarks = {}
        for role in ['selected', 'deep_learning']:
            predictor = ClinicalPredictor(artifacts / role)
            expected = selection['artifacts'][role]
            if predictor.manifest.model_id != expected['model_id'] or predictor.manifest.bundle_sha256 != expected['bundle_sha256']:
                raise ValueError('selection record does not match the frozen artifact')
            raw = predictor.model.predict_proba(frame[list(CLINICAL12)])[:, 1]
            probability = calibrated_probabilities(predictor.calibrator, raw)
            rows = predictions_for_frame(frame, raw, probability, predictor.manifest.threshold, prior)
            rows.to_csv(output / f'{role}_{split}_predictions.csv', index=False)
            benchmarks[role] = summarize_predictions(rows)
        evaluation['reused_benchmarks'][split] = {
            'data_sha256': file_hash(path), 'jurisdictions': sorted(map(int, states)), 'models': benchmarks}
    write_json(output / 'evaluation.json', evaluation)
    result = evaluation['outer']['selection_procedure']['all_records']
    print(json.dumps({'run_id': run_id, 'outer_selection_procedure': result,
                      'reused_benchmarks': list(evaluation['reused_benchmarks'])}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-id', default='nested_v1')
    args = parser.parse_args()
    if not re.fullmatch(r'nested_v[1-9][0-9]*', args.run_id):
        parser.error('invalid versioned run ID')
    evaluate(args.run_id)
