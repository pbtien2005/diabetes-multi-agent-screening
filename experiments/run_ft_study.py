"""FT-Transformer clinical12 study: pilot (learning rate only) and the reduced full protocol.

Protocol: inner 3-fold geographic OOF on the 2025 train rows, threshold (recall>=0.8) and sigmoid
calibration from that OOF, then one fit on the whole train. Validation/test are never read here;
they are scored afterwards by experiments/evaluate_ft_study.py.
"""
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
import torch

from src.data.profile import CLINICAL12, CLINICAL12_VERSION as SCHEMA_VERSION, FEATURE_SCHEMA
from src.data.protocol import geographic_folds
from src.prediction.candidates import CANDIDATES, fit_candidate
from src.prediction.ft_transformer import DEFAULT_CONFIG, FTModel, fit_ft
from src.prediction.registry import file_hash
from src.prediction.study import NestedClinicalStudy, calibrate, digest, operating_summary, write_json
from src.prediction.training import validate_training_frame

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / 'data/processed/brfss_multiyear/train.csv'
PILOT_LEARNING_RATES = (3e-4, 1e-3)
SOURCES = ['experiments/run_ft_study.py', 'src/prediction/ft_transformer.py', 'src/data/profile.py',
           'src/data/protocol.py', 'src/prediction/training.py', 'src/prediction/study.py',
           'src/prediction/candidates.py']


def paths(run_id):
    return ROOT / 'models/clinical12' / run_id, ROOT / 'reports' / ('clinical12_' + run_id)


def logging_fit(config, frame, seed=2025):
    def report(epoch, model):
        row = model.training_history[-1]
        print(f"  epoch {epoch}/{config['epochs']} loss {row['loss']:.5f} {row['seconds']:.0f}s", flush=True)
    return fit_ft(frame, config, seed=seed, epoch_callback=report)


class FTStudy(NestedClinicalStudy):
    """One fixed candidate through the shared geographic fold/checkpoint machinery."""
    def __init__(self, output_dir, source_signature, config, fit_fn=logging_fit, seed=2025):
        super().__init__(output_dir, source_signature, fit_fn, seed)
        self.config = config

    def prepare(self, data):
        validate_training_frame(data)
        if not {'_STATE', 'survey_year', 'source_row', 'split'} <= set(data.columns):
            raise ValueError('study requires geographic/year/source/split metadata')
        if not data.split.eq('train').all():
            raise ValueError('external holdouts cannot enter model fitting')
        if data[['survey_year', 'source_row']].duplicated().any():
            raise ValueError('duplicate source rows')
        columns = [*CLINICAL12, 'target', '_STATE', 'survey_year', 'source_row', 'split']
        fingerprint = hashlib.sha256(pd.util.hash_pandas_object(data[columns], index=False).to_numpy().tobytes()).hexdigest()
        manifest = {'source_signature': self.source_signature, 'dataframe_sha256': fingerprint, 'seed': self.seed,
                    'config': self.config, 'features': list(CLINICAL12), 'inner_folds': 3, 'calibration_year': 2025,
                    'selection': 'single preregistered recipe; threshold precision at recall>=0.8 from train OOF 2025',
                    'positive_young_weight': 1.5, 'holdout_access': 'train_only'}
        path = self.output_dir / 'study_manifest.json'
        if path.exists() and json.loads(path.read_text(encoding='utf-8')) != manifest:
            raise RuntimeError('study inputs/code changed; use a new versioned output directory')
        write_json(path, manifest)
        self.recipe_hash = digest(manifest)
        frame = data.reset_index(drop=True).copy()
        frame['_dataset_row'] = np.arange(len(frame))
        return frame

    def oof(self, frame, context='final'):
        scores = np.full(len(frame), np.nan)
        for fold, (fit_idx, hold_idx) in enumerate(geographic_folds(frame, n_splits=3)):
            fit, hold = frame.iloc[fit_idx], frame.iloc[hold_idx]
            assert not set(fit._STATE) & set(hold._STATE)
            assert hold.survey_year.eq(2025).all()
            scores[hold_idx] = self.score(self.config, fit, hold, f'{context}_inner{fold}')
        current = frame.survey_year.eq(2025).to_numpy()
        if not np.isfinite(scores[current]).all() or not np.isnan(scores[~current]).all():
            raise ValueError('OOF coverage must be exactly the 2025 training rows')
        summary = operating_summary(self.config, frame.target.to_numpy()[current], scores[current])
        return scores, summary, current


def pilot(args):
    _, report_dir = paths(args.run_id)
    report_dir.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(TRAIN)
    if not data.split.eq('train').all():
        raise ValueError('pilot may only read train rows')
    sample, _ = train_test_split(data, train_size=100_000, stratify=data.target, random_state=2025)
    fit, hold = train_test_split(sample, test_size=.1, stratify=sample.target, random_state=2025)
    labels = hold.target.to_numpy()
    reference_model = fit_candidate(CANDIDATES[1], fit)
    reference = float(average_precision_score(labels, reference_model.predict_proba(hold)[:, 1]))
    print('PILOT rows', len(fit), 'hold', len(hold), 'LR AP', round(reference, 4), flush=True)
    trials = []
    for rate in PILOT_LEARNING_RATES:
        curve = []
        def track(epoch, model):
            curve.append(float(average_precision_score(labels, model.predict_proba(hold)[:, 1])))
            print(f'  lr {rate} epoch {epoch} hold AP {curve[-1]:.4f}', flush=True)
        tick = perf_counter()
        model = fit_ft(fit, {**DEFAULT_CONFIG, 'lr': rate}, epoch_callback=track)
        losses = [row['loss'] for row in model.training_history]
        trials.append({'lr': rate, 'hold_ap_by_epoch': curve, 'loss_by_epoch': losses,
                       'seconds': perf_counter() - tick, 'final_ap': curve[-1],
                       'loss_decreased': losses[-1] < losses[0]})
    best = max(trials, key=lambda trial: (round(trial['final_ap'], 4), -trial['lr']))
    passed = best['loss_decreased'] and best['final_ap'] > reference
    write_json(report_dir / 'pilot.json', {
        'scope': 'random 100k train subsample, random 90/10 split; no geographic fold or OOF label used',
        'fit_rows': len(fit), 'hold_rows': len(hold), 'logistic_reference_ap': reference,
        'epochs': DEFAULT_CONFIG['epochs'], 'trials': trials, 'chosen_lr': best['lr'], 'passed': bool(passed)})
    print('PILOT', 'PASSED' if passed else 'FAILED', 'chosen lr', best['lr'], flush=True)


def export_bundle(directory, model, calibrator, threshold, source_signature, model_id, frame):
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump({'model': model, 'calibrator': calibrator, 'columns': list(CLINICAL12), 'threshold': threshold},
                directory / 'bundle.tmp')
    (directory / 'bundle.tmp').replace(directory / 'bundle.joblib')
    torch.save(model.model.state_dict(), directory / 'weights.pt')
    joblib.dump(model.preprocessor, directory / 'preprocessor.joblib')
    write_json(directory / 'training_history.json', model.training_history)
    manifest = {'schema_version': SCHEMA_VERSION, 'model_id': model_id, 'model_version': directory.parent.name,
                'family': 'ft_transformer', 'features': list(CLINICAL12), 'threshold': threshold,
                'bundle_sha256': file_hash(directory / 'bundle.joblib'),
                'target': 'self_reported_diabetes_diagnosis', 'status': 'research_only',
                'negative_label_includes_prediabetes': True, 'calibration': 'sigmoid_train_oof2025',
                'feature_schema': FEATURE_SCHEMA, 'candidate': model.config, 'source_signature': source_signature,
                'additional_artifact_hashes': {name: file_hash(directory / name) for name in
                                               ['weights.pt', 'preprocessor.joblib', 'training_history.json']},
                'selection': 'single preregistered recipe; train-only inner geographic 3-fold OOF2025',
                'intended_use': 'BRFSS research comparison; not registered for the demo; not validated in Vietnam.'}
    write_json(directory / 'manifest.json', manifest)
    bundle = joblib.load(directory / 'bundle.joblib')
    ready = frame._AGE80.notna() & frame.BMI.notna() & frame[list(CLINICAL12)].notna().sum(axis=1).ge(10)
    sample = frame.loc[ready, list(CLINICAL12)].head(32)
    expected = model.predict_proba(sample)[:, 1]
    np.testing.assert_allclose(bundle['model'].predict_proba(sample)[:, 1], expected, atol=1e-6)
    rebuilt = FTModel.from_state(model.config, joblib.load(directory / 'preprocessor.joblib'),
                                 torch.load(directory / 'weights.pt', weights_only=True))
    np.testing.assert_allclose(rebuilt.predict_proba(sample)[:, 1], expected, atol=1e-6)
    probabilities = bundle['calibrator'].predict_proba(logit(np.clip(expected, 1e-8, 1 - 1e-8)).reshape(-1, 1))[:, 1]
    assert np.isfinite(probabilities).all() and bundle['threshold'] == threshold
    write_json(directory / 'verification.json', {'roundtrip_profiles': len(sample), 'weights_rebuild_checked': True,
               'features': list(CLINICAL12), 'source_signature': source_signature, 'status': 'passed'})
    return {'model_id': model_id, 'artifact_directory': directory.name, 'candidate': model.config,
            'threshold': threshold, 'bundle_sha256': manifest['bundle_sha256']}


def run(args):
    model_dir, report_dir = paths(args.run_id)
    pilot_path = report_dir / 'pilot.json'
    if not pilot_path.exists() or not json.loads(pilot_path.read_text(encoding='utf-8'))['passed']:
        raise RuntimeError('a passed pilot (pilot.json) is required before the full run')
    chosen = json.loads(pilot_path.read_text(encoding='utf-8'))['chosen_lr']
    config = {**DEFAULT_CONFIG, 'lr': chosen}
    start = perf_counter()
    model_dir.mkdir(parents=True, exist_ok=True)
    source_signature = {'code_hashes': {name: file_hash(ROOT / name) for name in SOURCES}, 'run_id': args.run_id,
        'train_sha256': file_hash(TRAIN), 'pilot_sha256': file_hash(pilot_path), 'python': platform.python_version(),
        'versions': {name: importlib.metadata.version(name) for name in ['numpy', 'pandas', 'scikit-learn', 'torch', 'joblib']},
        'external_holdouts_read': False}
    signature_path = model_dir / 'source_signature.json'
    if signature_path.exists() and json.loads(signature_path.read_text(encoding='utf-8')) != source_signature:
        raise RuntimeError('versioned study source/data changed; do not overwrite completed folds')
    write_json(signature_path, source_signature)
    status_path = report_dir / 'status.json'
    if status_path.exists() and json.loads(status_path.read_text(encoding='utf-8')).get('status') == 'selection_complete':
        print('ALREADY_COMPLETE', flush=True)
        return
    write_json(status_path, {'status': 'running', 'phase': 'inner_oof', 'external_holdouts_read': False,
                             'started_at': datetime.now(timezone.utc).isoformat()})
    data = pd.read_csv(TRAIN)
    study = FTStudy(model_dir, source_signature, config)
    frame = study.prepare(data)
    scores, summary, current = study.oof(frame)
    labels = frame.target.to_numpy()[current]
    oof = pd.DataFrame({'dataset_row': frame._dataset_row[current], 'source_row': frame.source_row[current],
                        'state': frame._STATE[current], 'label': labels, 'raw_score': scores[current]})
    report_dir.mkdir(parents=True, exist_ok=True)
    oof.to_csv(report_dir / 'oof_predictions.csv', index=False)
    write_json(status_path, {'status': 'running', 'phase': 'final_fit', 'oof_summary': summary,
                             'external_holdouts_read': False})
    print('OOF', json.dumps(summary), flush=True)
    calibrator = calibrate(labels, scores[current])
    tick = perf_counter()
    print('FIT_FINAL rows', len(frame), flush=True)
    model = logging_fit(config, frame.copy(deep=False))
    artifact = export_bundle(model_dir / 'transformer', model, calibrator, summary['threshold'], source_signature,
                             'clinical12_' + args.run_id + '_transformer', frame)
    write_json(report_dir / 'final_selection.json', {'artifact': artifact, 'inner_selection': [summary],
        'final_fit_seconds': perf_counter() - tick, 'calibration_rows': int(current.sum()), 'calibration_years': [2025],
        'external_holdouts_read': False, 'deployment_registry_updated': False})
    write_json(status_path, {'status': 'selection_complete', 'seconds_this_invocation': perf_counter() - start,
        'finished_at': datetime.now(timezone.utc).isoformat(), 'oof_predictions_sha256': file_hash(report_dir / 'oof_predictions.csv'),
        'source_signature': source_signature, 'external_holdouts_read': False, 'deployment_registry_updated': False})
    print('FT_SELECTION_COMPLETE', json.dumps(artifact), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['pilot', 'run'])
    parser.add_argument('--run-id', default='ft_v1')
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    if not re.fullmatch(r'ft_v[1-9][0-9]*', args.run_id):
        parser.error('run-id must have the form ft_v1, ft_v2, ...')
    torch.set_num_threads(args.threads)
    {'pilot': pilot, 'run': run}[args.stage](args)


if __name__ == '__main__':
    main()
