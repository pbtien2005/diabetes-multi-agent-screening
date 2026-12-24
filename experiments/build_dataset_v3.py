"""Build train/validation/test from the raw CDC files, independently of older splits.

    python -m experiments.build_dataset_v3 build
    python -m experiments.build_dataset_v3 check

Rules
- Rows: every respondent of BRFSS 2021, 2023 and 2025 in every state who answered
  the diabetes question with yes (1) or no (3, 4). Pregnancy-only diabetes (2),
  don't know, refused and blank are excluded because the label is unknown.
- Values: a code is kept only if the codebook lists it as an answer. Don't know,
  refused and blank become missing. Rows are never dropped for missing inputs.
- Split: 70/15/15 by respondent, stratified by year, state and label, fixed seed.
  Each respondent is one row, so no person can be in two sets.
- Nothing is learned from the data here: no imputation, scaling or resampling.
"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/brfss_v3'
OUT = ROOT / 'reports/dataset_v3'
YEARS = (2021, 2023, 2025)
SPLITS = {'train': .70, 'validation': .15, 'test': .15}
SEED = 2026
ID = ['survey_year', 'source_row', 'state']

YES_NO = (1, 2)
# Output name: (raw column, or raw column per year; codes that are real answers)
CODED = {
    'SEXVAR': ('SEXVAR', YES_NO),
    'GENHLTH': ('GENHLTH', (1, 2, 3, 4, 5)),
    'BPHIGH6': ('BPHIGH6', (1, 2, 3, 4)),
    'TOLDHI3': ('TOLDHI3', YES_NO),
    'CHCKDNY2': ('CHCKDNY2', YES_NO),
    'CHECKUP1': ('CHECKUP1', (1, 2, 3, 4, 8)),
    'EXERANY2': ('EXERANY2', YES_NO),
    'CVDINFR4': ('CVDINFR4', YES_NO),
    'DIFFWALK': ('DIFFWALK', YES_NO),
    'CVDCRHD4': ('CVDCRHD4', YES_NO),
    'CVDSTRK3': ('CVDSTRK3', YES_NO),
    'HAVARTH': (('HAVARTH5', 'HAVARTH4', 'HAVARTH4'), YES_NO),
    'CHCCOPD3': ('CHCCOPD3', YES_NO),
    'ADDEPEV3': ('ADDEPEV3', YES_NO),
    'ASTHMA3': ('ASTHMA3', YES_NO),
    'SKIN_CANCER': (('CHCSCNCR', 'CHCSCNC1', 'CHCSCNC1'), YES_NO),
    'OTHER_CANCER': (('CHCOCNCR', 'CHCOCNC1', 'CHCOCNC1'), YES_NO),
    'BLIND': ('BLIND', YES_NO),
    'DEAF': ('DEAF', YES_NO),
    'DECIDE': ('DECIDE', YES_NO),
    'DIFFDRES': ('DIFFDRES', YES_NO),
    'DIFFALON': ('DIFFALON', YES_NO),
    'EDUCA': ('EDUCA', tuple(range(1, 7))),
    'EMPLOY1': ('EMPLOY1', tuple(range(1, 9))),
    'INCOME3': ('INCOME3', tuple(range(1, 12))),
    'MARITAL': ('MARITAL', tuple(range(1, 7))),
    'RENTHOM1': ('RENTHOM1', (1, 2, 3)),
    'VETERAN3': ('VETERAN3', YES_NO),
    'INSURANCE': (('PRIMINSR', 'PRIMINS1', 'PRIMINS2'), (*range(1, 11), 88)),
    'SMOKE100': ('SMOKE100', YES_NO),
    '_SMOKER3': ('_SMOKER3', (1, 2, 3, 4)),
    'USENOW3': ('USENOW3', (1, 2, 3)),
    'HIVTST7': ('HIVTST7', YES_NO),
    'PREGNANT': ('PREGNANT', YES_NO),
    '_URBSTAT': ('_URBSTAT', YES_NO),
}
# Counts of days in the past 30 days: 88 means none.
DAYS = ['MENTHLTH', 'PHYSHLTH', 'POORHLTH']
ALCOHOL = {'ALCDAY': ('ALCDAY5', 'ALCDAY4', 'ALCDAY4'), 'AVEDRNK': ('AVEDRNK3', 'AVEDRNK3', 'AVEDRNK4'),
           'DRNK3GE5': 'DRNK3GE5', 'MAXDRNKS': 'MAXDRNKS'}
OTHER = ['_AGE80', '_BMI5', 'HTIN4', 'WTKG3', 'CHILDREN']
FEATURES = ['_AGE80', 'BMI', 'MENTHLTH', *CODED, 'PHYSHLTH', 'POORHLTH', 'ALC_DAYS', 'ALC_AVG', 'BINGE',
            'MAX_DRINKS', 'HTIN4', 'WTKG3', 'CHILDREN']


def raw_names(year):
    """{raw column in this year's file: name used below}"""
    i = YEARS.index(year)
    pairs = {**{k: v[0] for k, v in CODED.items()}, **ALCOHOL, **{n: n for n in [*DAYS, *OTHER]}}
    return {(raw if isinstance(raw, str) else raw[i]): name for name, raw in pairs.items()}


def clean(raw):
    """Raw survey codes to values. One row in, one row out."""
    raw = raw.mask(raw.abs().lt(1e-60), 0)  # XPT stores an exact zero as a tiny number
    out = pd.DataFrame(index=raw.index)
    out['_AGE80'] = raw._AGE80.where(raw._AGE80.between(18, 80))
    bmi = raw._BMI5 / 100
    out['BMI'] = bmi.where(bmi.between(.01, 99.99))
    for name in DAYS:
        out[name] = raw[name].where(raw[name].between(1, 30)).mask(raw[name].eq(88), 0)
    # Not asked after zero bad days, so the answer is zero rather than unknown.
    out['POORHLTH'] = out.POORHLTH.mask(out.PHYSHLTH.eq(0) & out.MENTHLTH.eq(0), 0)
    for name, (_, codes) in CODED.items():
        out[name] = raw[name].where(raw[name].isin(codes))
    code = raw.ALCDAY
    days = pd.Series(np.nan, index=raw.index)
    days = days.mask(code.between(101, 107), (code - 100) * 30 / 7)  # days per week
    days = days.mask(code.between(201, 230), code - 200)             # days per month
    out['ALC_DAYS'] = days.mask(code.eq(888), 0)
    none = out.ALC_DAYS.eq(0)
    out['ALC_AVG'] = raw.AVEDRNK.where(raw.AVEDRNK.between(1, 76)).mask(raw.AVEDRNK.eq(88), 0).mask(none, 0)
    out['BINGE'] = raw.DRNK3GE5.where(raw.DRNK3GE5.between(1, 76)).mask(raw.DRNK3GE5.eq(88), 0).mask(none, 0)
    out['MAX_DRINKS'] = raw.MAXDRNKS.where(raw.MAXDRNKS.between(1, 76)).mask(none, 0)
    out['HTIN4'] = raw.HTIN4.where(raw.HTIN4.between(36, 95))
    out['WTKG3'] = raw.WTKG3.where(raw.WTKG3.between(2268, 29500)) / 100
    out['CHILDREN'] = raw.CHILDREN.where(raw.CHILDREN.between(1, 87)).mask(raw.CHILDREN.eq(88), 0)
    return out[FEATURES]


def read_year(year):
    names, parts, answers, offset = raw_names(year), [], {}, 0
    path = next((ROOT / 'data/raw').rglob(f'LLCP{year}XPT.zip'))
    with zipfile.ZipFile(path) as archive:
        member = next(n for n in archive.namelist() if n.strip().upper().endswith('.XPT'))
        with archive.open(member) as source, pd.read_sas(source, format='xport', chunksize=40000) as reader:
            for chunk in reader:
                row = np.arange(offset + 1, offset + len(chunk) + 1)
                offset += len(chunk)
                for value, n in chunk.DIABETE4.value_counts(dropna=False).items():
                    key = 'blank' if pd.isna(value) else str(int(value))
                    answers[key] = answers.get(key, 0) + int(n)
                keep = chunk.DIABETE4.isin([1, 3, 4]).to_numpy()
                part = clean(chunk[list(names)].rename(columns=names))[keep]
                part.insert(0, 'survey_year', year)
                part.insert(1, 'source_row', row[keep])
                part.insert(2, 'state', chunk._STATE[keep].astype(int))
                part['target'] = chunk.DIABETE4[keep].eq(1).astype(int)
                # Same answers to every question, ignoring only the serial numbers.
                part['fingerprint'] = pd.util.hash_pandas_object(
                    chunk[keep].drop(columns=['SEQNO', '_PSU']), index=False).to_numpy()
                parts.append(part)
    return year, offset, answers, pd.concat(parts, ignore_index=True)


def assign_split(frame, seed=SEED):
    """70/15/15 inside every year x state x label cell, independent of row order in the cell."""
    order = np.random.default_rng(seed).permutation(len(frame))
    shuffled = frame.iloc[order]
    cell = shuffled.groupby(['survey_year', 'state', 'target'])
    # A random start per cell keeps small cells from always favouring one set.
    start = pd.Series(np.random.default_rng(seed + 1).random(cell.ngroups))
    position = ((cell.cumcount() + start[cell.ngroup()].to_numpy()) / cell.target.transform('size')) % 1
    names, edges = list(SPLITS), np.cumsum(list(SPLITS.values()))[:-1]
    result = pd.Series(np.array(names)[np.searchsorted(edges, position.to_numpy(), side='right')],
                       index=shuffled.index)
    return result.reindex(frame.index)


def build():
    from joblib import Parallel, delayed
    results = Parallel(n_jobs=3)(delayed(read_year)(y) for y in YEARS)
    frame = pd.concat([r[3] for r in results], ignore_index=True)
    repeated = frame.duplicated(['survey_year', 'fingerprint'], keep='first')
    frame = frame[~repeated].drop(columns='fingerprint').reset_index(drop=True)
    split = assign_split(frame)
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in SPLITS:
        part = frame[split.eq(name)]
        part.to_csv(DATA / f'{name}.csv', index=False)
        print(name, len(part), 'positive', round(part.target.mean(), 4), flush=True)
    report = {'raw_rows': {str(y): n for y, n, _, _ in results},
              'diabetes_answers': {str(y): dict(sorted(a.items())) for y, _, a, _ in results},
              'duplicate_interviews_removed': int(repeated.sum()), 'rows': len(frame),
              'split': SPLITS, 'stratified_by': ['survey_year', 'state', 'target'], 'seed': SEED,
              'features': FEATURES}
    (OUT / 'build.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'features'}), flush=True)


def check():
    """Fail loudly on any broken rule, then compare every shared row with the older files."""
    sets = {n: pd.read_csv(DATA / f'{n}.csv') for n in SPLITS}
    everyone = pd.concat(sets, names=['split']).reset_index('split')
    assert not everyone.duplicated(['survey_year', 'source_row']).any(), 'a respondent appears twice'
    assert len(everyone) == json.loads((OUT / 'build.json').read_text())['rows']
    assert set(everyone.target.unique()) == {0, 1} and everyone.target.notna().all()
    assert everyone.groupby('split').state.nunique().nunique() == 1, 'a state is missing from one set'
    rows = []
    for name, part in sets.items():
        rows.append({'split': name, 'rows': len(part), 'positive': int(part.target.sum()),
                     'positive_share': part.target.mean(), 'states': part.state.nunique(),
                     **{f'rows_{y}': int(part.survey_year.eq(y).sum()) for y in YEARS},
                     'young_positive': int((part.target.eq(1) & part._AGE80.le(44)).sum())})
    summary = pd.DataFrame(rows)
    train = sets['train'][FEATURES]
    # Largest standardized difference of any mean, and largest difference of any missing share.
    summary['max_mean_gap_sd'] = [float(((p[FEATURES].mean() - train.mean()) / train.std()).abs().max())
                                  for p in sets.values()]
    summary['max_missing_gap'] = [float((p[FEATURES].isna().mean() - train.isna().mean()).abs().max())
                                  for p in sets.values()]
    summary.to_csv(OUT / 'summary.csv', index=False)
    print(summary.round(4).T.to_string(header=False), flush=True)
    everyone[FEATURES].isna().groupby(everyone.survey_year).mean().T.round(4).to_csv(OUT / 'missing_by_year.csv')

    old = pd.concat([pd.read_pickle(ROOT / f'data/processed/brfss_features_v2/{n}.pkl') for n in SPLITS],
                    ignore_index=True)
    both = everyone.merge(old, on=['survey_year', 'source_row'], suffixes=('', '_old'), how='inner')
    shared = [f for f in FEATURES if f in old]
    different = {f: int((~np.isclose(both[f], both[f + '_old'], equal_nan=True)).sum()) for f in shared}
    result = {'old_rows': len(old), 'old_rows_found_in_new': len(both), 'features_compared': len(shared),
              'label_differences': int(both.target.ne(both.target_old).sum()),
              'state_differences': int(both.state.ne(both._STATE).sum()),
              'value_differences': {k: v for k, v in different.items() if v},
              'new_rows_never_used_before': len(everyone) - len(both)}
    (OUT / 'compare_with_old.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=1), flush=True)


if __name__ == '__main__':
    {'build': build, 'check': check}[sys.argv[1]]()
