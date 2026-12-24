"""Search for better questionnaire inputs than clinical12 on BRFSS 2021/2023/2025.

    python -m experiments.select_features_v2 prepare   # join extra raw answers
    python -m experiments.select_features_v2 select    # group selection, train only

The selection stage reads the training jurisdictions only. The rule below was
fixed before any score was computed. Nothing here touches the deployed model.
"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.profile import CLINICAL12

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/processed/brfss_multiyear'
DATA = ROOT / 'data/processed/brfss_features_v2'
OUT = ROOT / 'reports/feature_selection_v2'

# Questions a user can answer. Each group is added or rejected as a whole.
GROUPS = {
    'alcohol': ['ALC_DAYS', 'ALC_AVG'],
    'alcohol_heavy': ['BINGE', 'MAX_DRINKS'],
    'chronic': ['HAVARTH', 'CHCCOPD3', 'ADDEPEV3', 'ASTHMA3'],
    'heart': ['CVDCRHD4', 'CVDSTRK3'],
    'social': ['EDUCA', 'EMPLOY1', 'INCOME3', 'MARITAL', 'RENTHOM1'],
    'disability': ['BLIND', 'DEAF', 'DECIDE', 'DIFFDRES', 'DIFFALON'],
    'bad_days': ['PHYSHLTH', 'POORHLTH'],
    'smoking': ['SMOKE100', '_SMOKER3', 'USENOW3'],
    'body': ['HTIN4', 'WTKG3'],
    'household': ['CHILDREN'],
}
# Likely consequences of a diagnosis. Scored for reference, never selectable.
REFERENCE = {
    'ref_cholesterol_drug': ['CHOLMED3'],
    'ref_vaccines': ['PNEUVAC4', 'FLUSHOT7'],
    'ref_care_contact': ['PERSDOC3', 'CHOLCHK3'],
}
NUMERIC = ['_AGE80', 'BMI', 'MENTHLTH', 'PHYSHLTH', 'POORHLTH', 'ALC_DAYS', 'ALC_AVG',
           'BINGE', 'MAX_DRINKS', 'HTIN4', 'WTKG3', 'CHILDREN']
ORDINAL = ['GENHLTH']
RULE = {'model': 'HGB 200 rounds, 31 leaves, project class/age weights',
        'folds': '3 geographic folds of train, scored on 2025 rows',
        'add_group_if_mean_ap_gain_at_least': .003,
        'and_share_of_states_improved_at_least': .6,
        'drop_added_variable_if_ap_loss_below': .0005}

RAW_NAMES = {'ALCDAY': {2021: 'ALCDAY5', 2023: 'ALCDAY4', 2025: 'ALCDAY4'},
             'AVEDRNK': {2021: 'AVEDRNK3', 2023: 'AVEDRNK3', 2025: 'AVEDRNK4'},
             'HAVARTH': {2021: 'HAVARTH5', 2023: 'HAVARTH4', 2025: 'HAVARTH4'}}
SAME_NAMES = ['DRNK3GE5', 'MAXDRNKS', 'CHCCOPD3', 'ADDEPEV3', 'ASTHMA3', 'RENTHOM1', 'BLIND', 'DEAF',
              'DECIDE', 'DIFFDRES', 'DIFFALON', 'POORHLTH', 'USENOW3', 'HTIN4', 'WTKG3', 'CHILDREN',
              'CHOLMED3', 'PNEUVAC4', 'FLUSHOT7', 'PERSDOC3', 'CHOLCHK3']


def clean_extra(raw):
    """Turn survey codes into values. Skipped-because-zero questions become 0, not missing."""
    out = pd.DataFrame(index=raw.index)
    days = raw.ALCDAY
    out['ALC_DAYS'] = np.select([days.eq(888), days.between(101, 107), days.between(201, 230)],
                                [0., (days - 100) * 30 / 7, days - 200], np.nan)
    dry = out.ALC_DAYS.eq(0)
    for name, source in [('ALC_AVG', 'AVEDRNK'), ('BINGE', 'DRNK3GE5'), ('MAX_DRINKS', 'MAXDRNKS')]:
        value = raw[source].where(raw[source].between(1, 76))
        if source != 'MAXDRNKS':  # 88 means none, except MAXDRNKS where it is invalid
            value = value.mask(raw[source].eq(88), 0)
        out[name] = value.mask(dry, 0)
    for name in ['HAVARTH', 'CHCCOPD3', 'ADDEPEV3', 'ASTHMA3', 'BLIND', 'DEAF', 'DECIDE', 'DIFFDRES',
                 'DIFFALON', 'CHOLMED3', 'PNEUVAC4', 'FLUSHOT7']:
        out[name] = raw[name].where(raw[name].isin([1, 2]))
    for name in ['RENTHOM1', 'USENOW3', 'PERSDOC3']:
        out[name] = raw[name].where(raw[name].isin([1, 2, 3]))
    out['CHOLCHK3'] = raw.CHOLCHK3.where(raw.CHOLCHK3.isin([1, 2, 3, 4, 5, 6, 8]))
    out['CHILDREN'] = raw.CHILDREN.where(raw.CHILDREN.between(1, 87)).mask(raw.CHILDREN.eq(88), 0)
    poor = raw.POORHLTH.where(raw.POORHLTH.between(1, 30)).mask(raw.POORHLTH.eq(88), 0)
    out['POORHLTH'] = poor.mask(raw.PHYSHLTH.eq(0) & raw.MENTHLTH.eq(0), 0)
    out['HTIN4'] = raw.HTIN4.where(raw.HTIN4.between(36, 95))
    out['WTKG3'] = raw.WTKG3.where(raw.WTKG3.between(2268, 29500)) / 100
    return out


def read_extra(year, rows, names=None):
    """Read answers ({raw column: new name}) for the given 1-based source rows of one survey year."""
    if names is None:
        names = {source[year]: name for name, source in RAW_NAMES.items()}
        names.update({name: name for name in SAME_NAMES})
    path = next((ROOT / 'data/raw').rglob(f'LLCP{year}XPT.zip'))
    parts, offset = [], 0
    with zipfile.ZipFile(path) as archive:
        member = next(n for n in archive.namelist() if n.strip().upper().endswith('.XPT'))
        with archive.open(member) as source, pd.read_sas(source, format='xport', chunksize=40000) as reader:
            for chunk in reader:
                numbers = np.arange(offset + 1, offset + len(chunk) + 1)
                offset += len(chunk)
                keep = np.isin(numbers, rows)
                part = chunk.loc[keep, [*names, '_STATE', 'DIABETE4']].rename(columns=names)
                part = part.rename(columns={'_STATE': 'raw_state'})
                part['source_row'], part['survey_year'] = numbers[keep], year
                parts.append(part)
    frame = pd.concat(parts, ignore_index=True)
    values = frame.columns.drop(['raw_state', 'source_row', 'survey_year'])
    # XPT encodes an exact zero as a tiny denormal number.
    frame[values] = frame[values].mask(frame[values].abs().lt(1e-60), 0)
    return frame


def prepare():
    from joblib import Parallel, delayed
    DATA.mkdir(parents=True, exist_ok=True)
    splits = {name: pd.read_csv(SOURCE / f'{name}.csv') for name in ['train', 'validation', 'test']}
    rows = pd.concat([s[['survey_year', 'source_row']] for s in splits.values()])
    extra = pd.concat(Parallel(n_jobs=3)(delayed(read_extra)(int(y), g.source_row.to_numpy())
                                         for y, g in rows.groupby('survey_year')), ignore_index=True)
    for name, frame in splits.items():
        merged = frame.merge(extra, on=['survey_year', 'source_row'], how='left', validate='one_to_one')
        assert len(merged) == len(frame)
        assert merged.raw_state.eq(merged._STATE).all(), 'joined to the wrong respondent'
        assert merged.DIABETE4.eq(1).eq(merged.target.eq(1)).all(), 'label mismatch after join'
        cleaned = clean_extra(merged)
        result = pd.concat([frame, cleaned], axis=1)
        assert not result.columns.duplicated().any()
        result.to_pickle(DATA / f'{name}.pkl')
        print(name, result.shape, 'positive', round(float(frame.target.mean()), 4), flush=True)
        if name == 'train':
            valid = cleaned.notna().groupby(frame.survey_year).mean().T.round(3)
            OUT.mkdir(parents=True, exist_ok=True)
            valid.to_csv(OUT / 'coverage_train.csv')
            print(valid.to_string(), flush=True)


def all_columns():
    return [*CLINICAL12, *(c for g in [*GROUPS.values(), *REFERENCE.values()] for c in g)]


def score_fold(columns, fold):
    """Fit on one geographic fold; return AP overall and per held-out state."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score
    from src.data.protocol import geographic_folds
    frame = pd.read_pickle(DATA / 'train.pkl')[[*dict.fromkeys(
        [*columns, '_AGE80', 'target', '_STATE', 'survey_year'])]]
    fit, hold = list(geographic_folds(frame, n_splits=3))[fold]
    train, test = frame.iloc[fit], frame.iloc[hold]
    weights = np.where(train._AGE80.le(44) & train.target.eq(1), 1.5, 1.)
    model = HistGradientBoostingClassifier(
        max_iter=200, max_leaf_nodes=31, learning_rate=.05, class_weight='balanced', early_stopping=False,
        random_state=2025, categorical_features=[c not in NUMERIC + ORDINAL for c in columns])
    model.fit(train[columns], train.target, sample_weight=weights)
    score = model.predict_proba(test[columns])[:, 1]
    label, state = test.target.to_numpy(), test._STATE.to_numpy()
    return {'ap': float(average_precision_score(label, score)),
            'states': {str(int(s)): float(average_precision_score(label[state == s], score[state == s]))
                       for s in np.unique(state)}}


class Scorer:
    """Caches every scored column set so an interrupted run resumes."""
    def __init__(self):
        self.path = OUT / 'cv_scores.json'
        self.cache = json.loads(self.path.read_text()) if self.path.exists() else {}

    def __call__(self, sets):
        from joblib import Parallel, delayed
        jobs = [(c, f) for c in sets for f in range(3) if f'{"|".join(c)}#{f}' not in self.cache]
        for start in range(0, len(jobs), 9):
            batch = jobs[start:start + 9]
            done = Parallel(n_jobs=3)(delayed(score_fold)(c, f) for c, f in batch)
            self.cache.update({f'{"|".join(c)}#{f}': r for (c, f), r in zip(batch, done)})
            self.path.write_text(json.dumps(self.cache))
        return [[self.cache[f'{"|".join(c)}#{f}'] for f in range(3)] for c in sets]


def compare(new, old):
    gains = [n['ap'] - o['ap'] for n, o in zip(new, old)]
    states = [n['states'][s] > o['states'][s] for n, o in zip(new, old) for s in n['states']]
    return {'ap': float(np.mean([n['ap'] for n in new])), 'gain': float(np.mean(gains)),
            'worst_fold_gain': float(min(gains)), 'states_improved': float(np.mean(states))}


def select():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'rule.json').write_text(json.dumps({**RULE, 'groups': GROUPS, 'reference_only': REFERENCE}, indent=2))
    score, columns, remaining, log = Scorer(), list(CLINICAL12), dict(GROUPS), []
    base = score([columns])[0]
    print('clinical12 AP', round(np.mean([f['ap'] for f in base]), 4), flush=True)
    for round_number in range(1, len(GROUPS) + 1):
        trial = {**remaining, **(REFERENCE if round_number == 1 else {})}
        results = {n: compare(r, base) for n, r in zip(trial, score([columns + v for v in trial.values()]))}
        for name, r in sorted(results.items(), key=lambda kv: -kv[1]['gain']):
            log.append({'round': round_number, 'group': name, **r})
            print(round_number, f"{name:22s} AP {r['ap']:.4f} gain {r['gain']:+.4f} "
                  f"worst fold {r['worst_fold_gain']:+.4f} states up {r['states_improved']:.0%}", flush=True)
        passing = [n for n in remaining if results[n]['gain'] >= RULE['add_group_if_mean_ap_gain_at_least']
                   and results[n]['states_improved'] >= RULE['and_share_of_states_improved_at_least']]
        if not passing:
            break
        best = max(passing, key=lambda n: results[n]['gain'])
        columns += remaining.pop(best)
        base = score([columns])[0]
        print('ADD', best, len(columns), flush=True)
        if not remaining:
            break
    while len(columns) > len(CLINICAL12):
        added = columns[len(CLINICAL12):]
        losses = {c: -compare(r, base)['gain'] for c, r in
                  zip(added, score([[k for k in columns if k != c] for c in added]))}
        print('loss when dropped', {k: round(v, 4) for k, v in sorted(losses.items(), key=lambda kv: kv[1])}, flush=True)
        weakest = min(losses, key=losses.get)
        if losses[weakest] >= RULE['drop_added_variable_if_ap_loss_below']:
            break
        log.append({'round': 'drop', 'group': weakest, 'gain': -losses[weakest]})
        columns = [c for c in columns if c != weakest]
        base = score([columns])[0]
        print('DROP', weakest, len(columns), flush=True)
    pd.DataFrame(log).to_csv(OUT / 'selection_log.csv', index=False)
    result = {'columns': columns, 'added': columns[len(CLINICAL12):],
              'cv_ap': float(np.mean([f['ap'] for f in base])), 'rule': RULE, 'holdouts_read': False}
    (OUT / 'selected.json').write_text(json.dumps(result, indent=2))
    print('SELECTED', len(columns), result['added'], 'AP', round(result['cv_ap'], 4), flush=True)


if __name__ == '__main__':
    {'prepare': prepare, 'select': select}[sys.argv[1]]()
