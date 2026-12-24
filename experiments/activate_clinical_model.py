"""Verify the locked clinical study and optionally select its model for the local demo."""
import argparse
import json
from pathlib import Path
import re

import torch

from src.data.profile import CLINICAL12
from src.prediction.candidates import CANDIDATES
from src.prediction.registry import ClinicalPredictor, file_hash, load_registered_predictor
from src.prediction.study import select_winner, write_json


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FAMILIES = {'lr', 'hgb', 'catboost', 'mlp', 'selection_procedure'}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify_selected_release(root, run_id):
    models = root / 'models/clinical12'
    study_models = models / run_id
    study_reports = root / 'reports' / f'clinical12_{run_id}'
    status = read_json(study_reports / 'status.json')
    if status['status'] != 'selection_complete' or status['external_holdouts_read']:
        raise ValueError('train-only model selection must finish first')

    final_selection = study_reports / 'final_selection.json'
    selection = read_json(final_selection)
    evaluation = read_json(study_reports / 'evaluation.json')
    if evaluation['run_id'] != run_id or evaluation['selection_sha256'] != file_hash(final_selection):
        raise ValueError('evaluation does not match the selected model version')
    if evaluation['selected_artifacts'] != selection['artifacts']:
        raise ValueError('evaluation refers to different artifacts')
    if file_hash(study_reports / 'outer_predictions.csv') != status['outer_predictions_sha256']:
        raise ValueError('outer predictions changed after selection')
    if set(evaluation['outer']) != REQUIRED_FAMILIES or set(evaluation['reused_benchmarks']) != {'validation', 'test'}:
        raise ValueError('complete study evaluation is required')
    outer_folds = read_json(study_reports / 'outer_folds.json')
    if {fold['outer_fold'] for fold in outer_folds} != set(range(5)):
        raise ValueError('all five outer folds must be present')
    if any(set(fold['held_states']) & set(fold['fit_states']) or fold['calibration_years'] != [2025]
           for fold in outer_folds):
        raise ValueError('invalid geographic or calibration scope')
    if selection['external_holdouts_read'] or selection['calibration_years'] != [2025]:
        raise ValueError('final selection calibration scope changed')

    candidates = selection['inner_selection']
    if {row['config']['id'] for row in candidates} != {config['id'] for config in CANDIDATES}:
        raise ValueError('full-train selection must compare all eight candidates')
    winner = select_winner(candidates)['config']
    mlp_winner = select_winner([row for row in candidates if row['config']['family'] == 'mlp'])['config']
    for role, chosen in [('selected', winner), ('deep_learning', mlp_winner)]:
        expected = selection['artifacts'][role]
        directory = study_models / role
        predictor = ClinicalPredictor(directory)
        manifest = predictor.manifest
        if (manifest.model_id != expected['model_id'] or manifest.bundle_sha256 != expected['bundle_sha256']
                or manifest.threshold != expected['threshold'] or manifest.candidate != chosen
                or expected['candidate'] != chosen or predictor.calibrator is None):
            raise ValueError(f'{role} differs from frozen train-only selection')
        verification = read_json(directory / 'verification.json')
        if (verification['status'] != 'passed' or verification['roundtrip_profiles'] < 32
                or tuple(verification['features']) != CLINICAL12
                or verification['source_signature'] != status['source_signature']):
            raise ValueError(f'{role} needs inference roundtrip verification')
        for name, digest in manifest.additional_artifact_hashes.items():
            path = (directory / name).resolve()
            if not path.is_relative_to(directory.resolve()) or file_hash(path) != digest:
                raise ValueError(f'{role} additional artifact mismatch')
        if role == 'deep_learning':
            required = {'weights.pt', 'preprocessor.joblib', 'training_history.json'}
            if not required <= set(manifest.additional_artifact_hashes):
                raise ValueError('independent MLP weights, preprocessor and training history are required')
            weights = torch.load(directory / 'weights.pt', map_location='cpu', weights_only=True)
            bundled = predictor.model.model.state_dict()
            if set(weights) != set(bundled) or any(not torch.equal(value, bundled[key]) for key, value in weights.items()):
                raise ValueError('independent MLP weights differ from the prediction bundle')

    selected = load_registered_predictor(study_models / 'registry.json')
    model = selection['artifacts']['selected']
    if selected.manifest.model_id != model['model_id'] or selected.manifest.bundle_sha256 != model['bundle_sha256']:
        raise ValueError('study registry does not point to its selected artifact')
    return {
        'schema_version': 1,
        'model_id': selected.manifest.model_id,
        'artifact_directory': f'{run_id}/selected',
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-id', default='nested_v1')
    parser.add_argument('--activate', action='store_true', help='atomically change the local demo registry')
    args = parser.parse_args()
    if not re.fullmatch(r'nested_v[1-9][0-9]*', args.run_id):
        parser.error('invalid versioned run ID')
    registry = ROOT / 'models/clinical12/registry.json'
    old = read_json(registry)
    new = verify_selected_release(ROOT, args.run_id)
    activated = False
    if args.activate and old != new:
        report_dir = ROOT / 'reports' / f'clinical12_{args.run_id}'
        backup = report_dir / 'previous_demo_registry.json'
        if not backup.exists():
            write_json(backup, old)
        write_json(registry, new)
        try:
            assert load_registered_predictor(registry).manifest.model_id == new['model_id']
        except Exception:
            write_json(registry, old)
            raise
        activated = True
    result = {'status': 'passed', 'candidate_registry': new,
              'active_registry': read_json(registry), 'activated_this_invocation': activated}
    write_json(ROOT / 'reports' / f'clinical12_{args.run_id}' / 'release_verification.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
