"""Measure completed geographic folds during the locked study.

This report uses verified saved predictions. It cannot fit a candidate,
choose deployment settings, or read the reused validation and test sets.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from src.data.profile import CLINICAL12
from src.data.protocol import geographic_folds
from src.evaluation.clinical import assess_group, calibrated_probabilities, predictions_for_frame, summarize_predictions
from src.prediction.registry import file_hash
from src.prediction.study import NestedClinicalStudy, calibrate, digest, select_winner, write_json


ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def no_training(*args, **kwargs):
    raise RuntimeError('a completed fold has a missing checkpoint')


def summarize(run_id):
    models = ROOT / 'models/clinical12' / run_id
    manifest = read_json(models / 'study_manifest.json')
    signature = read_json(models / 'source_signature.json')
    train_path = ROOT / 'data/processed/brfss_multiyear/train.csv'
    if (manifest['source_signature'] != signature or signature['external_holdouts_read']
            or file_hash(train_path) != signature['train_sha256']):
        raise ValueError('checkpoint recipe no longer matches the train-only inputs')
    for relative, expected in signature['code_hashes'].items():
        if file_hash(ROOT / relative) != expected:
            raise ValueError('locked training code changed')
    frame = pd.read_csv(train_path)
    if not frame.split.eq('train').all():
        raise ValueError('checkpoint reporting expects the original training frame')
    frame['_dataset_row'] = np.arange(len(frame))
    study = NestedClinicalStudy(models, signature, fit_fn=no_training)
    study.recipe_hash = digest(manifest)
    saved_audits = {int(path.stem.removeprefix('outer').removesuffix('_audit')): path
                    for path in models.glob('outer*_audit.json')}
    fold_summaries = []
    pooled = {}
    for fold, (fit_indices, held_indices) in enumerate(geographic_folds(frame, n_splits=5)):
        if fold not in saved_audits:
            continue
        audit = read_json(saved_audits[fold])
        fit = frame.iloc[fit_indices].reset_index(drop=True)
        held = frame.iloc[held_indices].reset_index(drop=True)
        if (audit['outer_fold'] != fold or set(audit['fit_states']) != set(fit._STATE)
                or set(audit['held_states']) != set(held._STATE)
                or set(fit._STATE) & set(held._STATE) or not held.survey_year.eq(2025).all()):
            raise ValueError('outer-fold geographic audit does not match the held rows')
        # oof and score compare recipe, row IDs and SHA-256 before returning any scores.
        oof, summaries, current = study.oof(fit, f'outer{fold}')
        winner = select_winner(summaries)
        if winner != audit['winner'] or summaries != audit['inner_selection']:
            raise ValueError('stored candidate selection differs from the verified OOF scores')
        labels = fit.target.to_numpy()[current]
        prior = float(labels.mean())
        row = {'fold': fold, 'held_2025_rows': len(held), 'winner': winner['config']['id'], 'models': {}}
        for family in ('lr', 'hgb', 'catboost', 'mlp'):
            best = select_winner([candidate for candidate in summaries if candidate['config']['family'] == family])
            config = best['config']
            if audit['best_per_family'][family] != config['id']:
                raise ValueError('family checkpoint disagrees with the outer-fold audit')
            raw = study.score(config, fit, held, f'outer{fold}_final_{family}')
            calibrator = calibrate(labels, oof[config['id']][current])
            probability = calibrated_probabilities(calibrator, raw)
            predictions = predictions_for_frame(held, raw, probability, best['threshold'], prior)
            row['models'][family] = {'candidate': config['id'], 'threshold': best['threshold'],
                                     **assess_group(predictions)}
            pooled.setdefault(family, []).append(predictions)
            if config == winner['config']:
                pooled.setdefault('selection_procedure', []).append(predictions)
        fold_summaries.append(row)
    if not fold_summaries:
        raise ValueError('no finished outer folds are available')
    if len(fold_summaries) != len(saved_audits):
        raise ValueError('unexpected outer audit file')
    pooled_summaries = {family: summarize_predictions(pd.concat(predictions, ignore_index=True))
                        for family, predictions in pooled.items()}
    pooled_results = {family: summary['all_records'] for family, summary in pooled_summaries.items()}
    result = {
        'run_id': run_id, 'status': 'interim_completed_folds',
        'outer_folds_included': len(fold_summaries), 'outer_folds_planned': 5,
        'external_holdouts_read': False, 'changed_model_selection': False,
        'folds': fold_summaries, 'pooled_completed_folds': pooled_results,
        'subgroups_and_uncertainty': pooled_summaries,
        'scope': 'Only the finished outer 2025 folds. Final scores and model activation are separate.',
    }
    write_json(ROOT / 'reports' / f'clinical12_{run_id}' / 'interim_outer_evaluation.json', result)
    print(json.dumps({'status':result['status'],'folds':len(fold_summaries),
                      'selected_procedure':pooled_results['selection_procedure']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-id', default='nested_v1')
    args = parser.parse_args()
    if not re.fullmatch(r'nested_v[1-9][0-9]*', args.run_id):
        parser.error('invalid versioned run ID')
    summarize(args.run_id)
