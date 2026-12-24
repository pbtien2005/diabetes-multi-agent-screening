"""Replay raw BRFSS preparation into a new directory and compare canonical rows."""
import argparse
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd

from experiments.audit_brfss_features import valid_mask
from src.prediction.registry import file_hash

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ('train', 'validation', 'test')
YEARS = (2021, 2023, 2025)


def rebuild(output):
    original = ROOT / 'data/processed/brfss_multiyear'
    features = json.loads((ROOT / 'reports/brfss_feature_audit/common_schema.json').read_text(
        encoding='utf-8'))['raw_features_common22']
    states = json.loads((ROOT / 'reports/brfss_2025_binary.json').read_text(
        encoding='utf-8'))['jurisdictions_by_split']
    for i, name in enumerate(SPLITS):
        for other in SPLITS[i + 1:]:
            if set(states[name]) & set(states[other]):
                raise ValueError('geographic split overlap')
    output.mkdir(parents=True, exist_ok=False)
    counts = {name: {'rows': 0, 'positive': 0} for name in SPLITS}
    raw_hashes = {}
    for year in YEARS:
        path = next((ROOT / 'data/raw').rglob(f'LLCP{year}XPT.zip'))
        raw_hashes[str(year)] = file_hash(path)
        offset = 0
        with ZipFile(path) as archive:
            members = [name for name in archive.namelist() if name.strip().upper().endswith('.XPT')]
            if len(members) != 1:
                raise ValueError('expected one XPT per BRFSS archive')
            with archive.open(members[0]) as binary:
                for chunk in pd.read_sas(binary, format='xport', chunksize=25000):
                    chunk['source_row'] = np.arange(offset + 1, offset + len(chunk) + 1)
                    offset += len(chunk)
                    eligible = chunk.DIABETE4.isin([1, 3, 4])
                    if year != 2025:
                        eligible &= chunk._STATE.isin(states['train'])
                    part = chunk.loc[eligible, features + ['_STATE', 'source_row']].copy()
                    for feature in features:
                        part[feature] = part[feature].where(valid_mask(part[feature], feature))
                    part['_BMI5'] /= 100
                    part.rename(columns={'_BMI5': 'BMI'}, inplace=True)
                    for feature in ['PHYSHLTH', 'MENTHLTH']:
                        part[feature] = part[feature].replace(88, 0)
                    part['target'] = chunk.loc[eligible, 'DIABETE4'].eq(1).astype(int)
                    part['survey_year'] = year
                    for split in SPLITS:
                        rows = part.loc[part._STATE.isin(states[split])].copy()
                        if rows.empty:
                            continue
                        rows['split'] = split
                        rows.to_csv(output / f'{split}.csv', mode='a', index=False,
                                    header=not counts[split]['rows'])
                        counts[split]['rows'] += len(rows)
                        counts[split]['positive'] += int(rows.target.sum())
        print('REBUILT_YEAR', year, 'raw_rows', offset, flush=True)
    for split in SPLITS:
        filename = f'{split}.csv'
        with pd.read_csv(output / filename, chunksize=50000) as rebuilt:
            with pd.read_csv(original / filename, chunksize=50000) as reference:
                for left, right in zip(rebuilt, reference, strict=True):
                    pd.testing.assert_frame_equal(left, right, check_dtype=False, check_exact=True)
        counts[split]['canonical_sha256'] = file_hash(original / filename)
        counts[split]['rebuild_sha256'] = file_hash(output / filename)
    report = {'status': 'passed', 'raw_hashes': raw_hashes, 'splits': counts,
              'canonical_rows_equal': True, 'pre_existing_year_csv_used': False,
              'note': 'Rebuild verified every row in original order, including labels and missing values.'}
    (output / 'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (ROOT / 'reports/brfss_study_data_rebuild.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-id', default='clean_rebuild_v1')
    args = parser.parse_args()
    if not re.fullmatch(r'clean_rebuild_v[1-9][0-9]*', args.run_id):
        parser.error('choose a new run ID of the form clean_rebuild_v1')
    rebuild(ROOT / 'data/processed' / args.run_id)
