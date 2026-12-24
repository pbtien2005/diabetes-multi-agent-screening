"""Score the frozen FT-Transformer bundle on the reused validation/test benchmarks and write the report."""
import argparse
import json
from pathlib import Path
import re

import joblib
import pandas as pd

from src.data.profile import CLINICAL12
from src.evaluation.clinical import calibrated_probabilities, predictions_for_frame, summarize_predictions
from src.prediction.registry import file_hash
from src.prediction.study import write_json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/brfss_multiyear'
NESTED = ROOT / 'reports/clinical12_nested_v1'
ROLES = {'selected': 'CatBoost d6', 'deep_learning': 'MLP 128-64'}


def pct(value):
    return 'n/a' if value is None else f'{100 * value:.2f}%'


def row(label, group):
    return (f"| {label} | {pct(group['recall'])} | {pct(group['precision'])} | {group['ap']:.4f} | "
            f"{group['brier']:.4f} |")


def evaluate(run_id):
    reports = ROOT / 'reports' / f'clinical12_{run_id}'
    directory = ROOT / 'models/clinical12' / run_id / 'transformer'
    status = json.loads((reports / 'status.json').read_text(encoding='utf-8'))
    if status['status'] != 'selection_complete' or status['external_holdouts_read']:
        raise RuntimeError('complete train-only selection before reading the reused benchmarks')
    if file_hash(reports / 'oof_predictions.csv') != status['oof_predictions_sha256']:
        raise ValueError('OOF predictions changed after selection')
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if file_hash(directory / 'bundle.joblib') != manifest['bundle_sha256']:
        raise ValueError('model artifact hash mismatch')
    train_path = DATA / 'train.csv'
    if file_hash(train_path) != status['source_signature']['train_sha256']:
        raise ValueError('training data changed since selection')
    bundle = joblib.load(directory / 'bundle.joblib')
    selection = json.loads((reports / 'final_selection.json').read_text(encoding='utf-8'))
    train = pd.read_csv(train_path, usecols=['_STATE', 'survey_year', 'target'])
    prior = float(train.loc[train.survey_year.eq(2025), 'target'].mean())
    benchmarks, held_states = {}, set()
    for split in ['validation', 'test']:
        path = DATA / f'{split}.csv'
        frame = pd.read_csv(path)
        states = set(frame._STATE)
        if not frame.split.eq(split).all() or not frame.survey_year.eq(2025).all():
            raise ValueError('unexpected reused benchmark rows')
        if states & set(train._STATE) or states & held_states:
            raise ValueError('benchmark jurisdiction overlap')
        held_states |= states
        raw = bundle['model'].predict_proba(frame[list(CLINICAL12)])[:, 1]
        probability = calibrated_probabilities(bundle['calibrator'], raw)
        rows = predictions_for_frame(frame, raw, probability, bundle['threshold'], prior)
        rows.to_csv(reports / f'transformer_{split}_predictions.csv', index=False)
        benchmarks[split] = {'data_sha256': file_hash(path), 'jurisdictions': sorted(map(int, states)),
                             'summary': summarize_predictions(rows)}
    evaluation = {'run_id': run_id, 'model_id': manifest['model_id'], 'candidate': manifest['candidate'],
                  'threshold': bundle['threshold'], 'inner_oof2025': selection['inner_selection'][0],
                  'reused_benchmarks': benchmarks,
                  'limits': ['One seed, one geographic split; no nested outer estimate for this model.',
                             'Validation and test jurisdictions were reused in earlier project experiments.',
                             'Scores are unweighted on survey respondents of a self-reported label.']}
    write_json(reports / 'evaluation.json', evaluation)
    write_report(reports, evaluation)
    print(json.dumps({'run_id': run_id, 'validation': benchmarks['validation']['summary']['all_records'],
                      'test': benchmarks['test']['summary']['all_records']}), flush=True)


def write_report(reports, evaluation):
    nested = json.loads((NESTED / 'evaluation.json').read_text(encoding='utf-8'))
    inner = json.loads((NESTED / 'final_selection.json').read_text(encoding='utf-8'))['inner_selection']
    mine = evaluation['inner_oof2025']
    lines = ['# Kết quả FT-Transformer (clinical12)', '',
             f"Mô hình `{evaluation['model_id']}`: FT-Transformer d={evaluation['candidate']['d']}, "
             f"{evaluation['candidate']['blocks']} block, {evaluation['candidate']['heads']} head, "
             f"{evaluation['candidate']['epochs']} epoch cố định, lr {evaluation['candidate']['lr']}. "
             f"Ngưỡng gắn cờ {evaluation['threshold']:.4f}, hiệu chỉnh sigmoid từ OOF 2025 của train.", '',
             '## So sánh trên OOF 2025 (3-fold theo bang trong train)', '',
             'Cùng dữ liệu, cùng fold và cùng quy tắc chọn ngưỡng (precision cao nhất với recall ≥ 80%) như các họ mô hình khác trong nested_v1. '
             'Đây chưa phải ước lượng nested 5×3.', '',
             '| Mô hình | Recall | Precision | AP |', '|---|---:|---:|---:|']
    for item in inner:
        lines.append(f"| {item['config']['id']} | {pct(item['recall'])} | {pct(item['precision'])} | {item['ap']:.4f} |")
    lines.append(f"| **{mine['config']['id']} (FT-Transformer)** | {pct(mine['recall'])} | {pct(mine['precision'])} | {mine['ap']:.4f} |")
    lines += ['', '## Mốc mô tả trên các bang validation và test (đã dùng nhiều lần)', '']
    for split in ['validation', 'test']:
        lines += [f'### {split}', '', '| Mô hình | Recall | Precision | AP | Brier |', '|---|---:|---:|---:|---:|']
        for role, name in ROLES.items():
            lines.append(row(name, nested['reused_benchmarks'][split]['models'][role]['all_records']))
        summary = evaluation['reused_benchmarks'][split]['summary']
        lines.append(row('**FT-Transformer**', summary['all_records']))
        young = summary['age18_44']
        base = nested['reused_benchmarks'][split]['models']['selected']['age18_44']
        lines += ['', f"Nhóm 18–44 tuổi: FT-Transformer recall {pct(young['recall'])}, precision {pct(young['precision'])}; "
                      f"CatBoost d6 recall {pct(base['recall'])}, precision {pct(base['precision'])}.", '']
    lines += ['## Giới hạn', ''] + [f'- {text}' for text in evaluation['limits']]
    (reports / 'ket_qua.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-id', default='ft_v1')
    args = parser.parse_args()
    if not re.fullmatch(r'ft_v[1-9][0-9]*', args.run_id):
        parser.error('invalid versioned run ID')
    evaluate(args.run_id)
