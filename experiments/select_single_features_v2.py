"""One-variable-at-a-time forward selection, continuing select_features_v2.

    python -m experiments.select_single_features_v2 prepare
    python -m experiments.select_single_features_v2 select   # train jurisdictions only
    python -m experiments.select_single_features_v2 curve    # development validation, never test
    python -m experiments.select_single_features_v2 plot

Rule, fixed before scoring: start from clinical12 and add the variable with the
largest mean AP gain over 3 geographic folds until there are 20 inputs. The path
is a menu of question counts; it is not a significance test for each variable.
Gains are refreshed lazily: variables are rescored in order of their last gain
until the best fresh gain beats every remaining older gain.
"""
import json
import sys

import numpy as np
import pandas as pd

from experiments.select_features_v2 import DATA, GROUPS, NUMERIC, ORDINAL, OUT, compare, read_extra
from src.data.profile import CLINICAL12

MORE_NAMES = {'INSURANCE': {2021: 'PRIMINSR', 2023: 'PRIMINS1', 2025: 'PRIMINS2'},
              # 2021 asked about all skin cancer; later years exclude melanoma.
              'SKIN_CANCER': {2021: 'CHCSCNCR', 2023: 'CHCSCNC1', 2025: 'CHCSCNC1'},
              'OTHER_CANCER': {2021: 'CHCOCNCR', 2023: 'CHCOCNC1', 2025: 'CHCOCNC1'}}
MORE_SAME = ['VETERAN3', '_URBSTAT', 'HIVTST7', 'PREGNANT']  # LMTJOIN3 is out: ~70% coverage after 2021
CANDIDATES = [*(c for g in GROUPS.values() for c in g), *MORE_NAMES, *MORE_SAME]
MAX_INPUTS = 20


def clean_more(raw):
    out = pd.DataFrame(index=raw.index)
    out['INSURANCE'] = raw.INSURANCE.where(raw.INSURANCE.isin([*range(1, 11), 88]))
    for name in ['SKIN_CANCER', 'OTHER_CANCER', *MORE_SAME]:
        out[name] = raw[name].where(raw[name].isin([1, 2]))
    return out


def prepare():
    from joblib import Parallel, delayed
    for split in ['train', 'validation']:
        frame = pd.read_pickle(DATA / f'{split}.pkl')
        jobs = []
        for year, group in frame.groupby('survey_year'):
            names = {**{s[year]: n for n, s in MORE_NAMES.items()}, **{n: n for n in MORE_SAME}}
            jobs.append(delayed(read_extra)(int(year), group.source_row.to_numpy(), names))
        extra = pd.concat(Parallel(n_jobs=3)(jobs), ignore_index=True)
        keys = frame[['survey_year', 'source_row', '_STATE', 'target']]
        merged = keys.merge(extra, on=['survey_year', 'source_row'], how='left', validate='one_to_one')
        assert merged.raw_state.eq(merged._STATE).all() and merged.DIABETE4.eq(1).eq(merged.target.eq(1)).all()
        more = clean_more(merged)
        full = pd.concat([frame, more], axis=1)
        columns = [*CLINICAL12, *CANDIDATES]
        np.save(DATA / f'{split}_matrix.npy', full[columns].to_numpy(np.float32))
        np.savez(DATA / f'{split}_keys.npz', target=full.target, state=full._STATE, year=full.survey_year)
        print(split, full[columns].shape, more.notna().groupby(frame.survey_year).mean().T.round(3).to_string(),
              sep='\n', flush=True)


def load(split):
    columns = [*CLINICAL12, *CANDIDATES]
    keys = np.load(DATA / f'{split}_keys.npz')
    return (np.load(DATA / f'{split}_matrix.npy', mmap_mode='r'), columns,
            pd.DataFrame({'target': keys['target'], '_STATE': keys['state'], 'survey_year': keys['year']}))


def fit_scores(matrix, columns, names, target, fit, hold_matrix, hold):
    from sklearn.ensemble import HistGradientBoostingClassifier
    index = [columns.index(n) for n in names]
    x, y = matrix[:, index][fit], target[fit]
    weights = np.where((x[:, names.index('_AGE80')] <= 44) & (y == 1), 1.5, 1.)
    model = HistGradientBoostingClassifier(
        max_iter=200, max_leaf_nodes=31, learning_rate=.05, class_weight='balanced', early_stopping=False,
        random_state=2025, categorical_features=[n not in NUMERIC + ORDINAL for n in names])
    return model.fit(x, y, sample_weight=weights).predict_proba(hold_matrix[:, index][hold])[:, 1]


def score_fold(names, fold):
    from sklearn.metrics import average_precision_score
    from src.data.protocol import geographic_folds
    matrix, columns, keys = load('train')
    fit, hold = list(geographic_folds(keys, n_splits=3))[fold]
    target, state = keys.target.to_numpy(), keys._STATE.to_numpy()[hold]
    score, label = fit_scores(matrix, columns, names, target, fit, matrix, hold), target[hold]
    return {'ap': float(average_precision_score(label, score)),
            'states': {str(int(s)): float(average_precision_score(label[state == s], score[state == s]))
                       for s in np.unique(state)}}


def select():
    from joblib import Parallel, delayed
    path = OUT / 'single_cv_scores.json'
    cache = json.loads(path.read_text()) if path.exists() else {}

    def score(sets):
        jobs = [(s, f) for s in sets for f in range(3) if f'{"|".join(s)}#{f}' not in cache]
        for start in range(0, len(jobs), 12):
            batch = jobs[start:start + 12]
            done = Parallel(n_jobs=4)(delayed(score_fold)(s, f) for s, f in batch)
            cache.update({f'{"|".join(s)}#{f}': r for (s, f), r in zip(batch, done)})
            path.write_text(json.dumps(cache))
        return [[cache[f'{"|".join(s)}#{f}'] for f in range(3)] for s in sets]

    chosen, left = list(CLINICAL12), list(CANDIDATES)
    base = score([chosen])[0]
    last = {c: np.inf for c in left}
    steps = [{'inputs': len(chosen), 'added': '(clinical12)', 'cv_ap': float(np.mean([f['ap'] for f in base]))}]
    print(steps[0], flush=True)
    while len(chosen) < MAX_INPUTS and left:
        fresh = {}
        while True:
            stale = sorted((c for c in left if c not in fresh), key=lambda c: -last[c])
            best = max(fresh, key=lambda c: fresh[c]['gain']) if fresh else None
            if best and (not stale or fresh[best]['gain'] >= last[stale[0]]):
                break
            batch = stale if np.isinf(last[stale[0]]) else stale[:4]
            for c, result in zip(batch, score([chosen + [c] for c in batch])):
                fresh[c] = compare(result, base)
                last[c] = fresh[c]['gain']
        if len(chosen) == len(CLINICAL12):
            pd.DataFrame([{'variable': c, **r} for c, r in fresh.items()]).sort_values(
                'gain', ascending=False).to_csv(OUT / 'single_round1.csv', index=False)
            print({c: round(r['gain'], 4) for c, r in sorted(fresh.items(), key=lambda kv: -kv[1]['gain'])}, flush=True)
        chosen.append(best)
        left.remove(best)
        base = score([chosen])[0]
        steps.append({'inputs': len(chosen), 'added': best, 'cv_ap': fresh[best]['ap'], 'gain': fresh[best]['gain'],
                      'worst_fold_gain': fresh[best]['worst_fold_gain'],
                      'states_improved': fresh[best]['states_improved'], 'rescored': len(fresh)})
        print(steps[-1], flush=True)
    everything = [*CLINICAL12, *CANDIDATES]
    ceiling = float(np.mean([f['ap'] for f in score([everything])[0]]))
    pd.DataFrame(steps).to_csv(OUT / 'single_path.csv', index=False)
    (OUT / 'single_path.json').write_text(json.dumps(
        {'path': chosen, 'steps': steps, 'all_inputs': len(everything), 'all_inputs_cv_ap': ceiling,
         'holdouts_read': False}, indent=2))
    print('ALL', len(everything), round(ceiling, 4), flush=True)


def curve_point(names):
    from sklearn.metrics import average_precision_score, precision_recall_curve
    matrix, columns, keys = load('train')
    other, _, other_keys = load('validation')
    label, state = other_keys.target.to_numpy(), other_keys._STATE.to_numpy()
    score = fit_scores(matrix, columns, names, keys.target.to_numpy(), slice(None), other, slice(None))
    precision, recall, _ = precision_recall_curve(label, score)
    return {'inputs': len(names), 'validation_ap': float(average_precision_score(label, score)),
            'precision_at_recall80': float(precision[:-1][recall[:-1] >= .8].max()),
            'states': {int(s): float(average_precision_score(label[state == s], score[state == s]))
                       for s in np.unique(state)}}


def curve():
    from joblib import Parallel, delayed
    path = json.loads((OUT / 'single_path.json').read_text())['path']
    sets = [path[:k] for k in range(len(CLINICAL12), len(path) + 1)] + [[*CLINICAL12, *CANDIDATES]]
    points = Parallel(n_jobs=3)(delayed(curve_point)(s) for s in sets)
    for p in points:
        states = p.pop('states')
        first = first if p is not points[0] else states
        p['states_above_clinical12'] = sum(states[s] > first[s] for s in states)
    pd.DataFrame(points).to_csv(OUT / 'single_curve_validation.csv', index=False)
    print(pd.DataFrame(points).round(4).to_string(index=False))


LABELS = {'ALC_DAYS': 'Số ngày uống rượu bia', 'BLIND': 'Khó nhìn', 'EMPLOY1': 'Việc làm',
          'CHCCOPD3': 'Bệnh phổi COPD', 'EDUCA': 'Học vấn', 'POORHLTH': 'Số ngày sức khỏe cản trở',
          'CVDCRHD4': 'Bệnh mạch vành', 'SMOKE100': 'Từng hút 100 điếu'}


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path = pd.read_csv(OUT / 'single_path.csv')
    curve = pd.read_csv(OUT / 'single_curve_validation.csv')
    curve = curve[curve.inputs.le(MAX_INPUTS)]
    ink, muted = '#191919', '#666666'
    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=150)
    for x, y, color, name in [(curve.inputs, curve.validation_ap, '#f47230', 'Validation (7 bang riêng)'),
                              (path.inputs, path.cv_ap, '#257de0', 'Trong tập train (3 fold theo bang)')]:
        ax.plot(x, y, color=color, lw=2, marker='o', ms=8, mec='white', mew=2, label=name)
        for i in [0, 1, len(x) - 1]:
            ax.annotate(f'{y.iloc[i]:.3f}', (x.iloc[i], y.iloc[i]), xytext=(0, 9 if i else -17), textcoords='offset points',
                        ha='center', fontsize=9, color=ink)
    ax.set_xticks(path.inputs, ['12\nbiến cũ', *(f"{n}\n+ {LABELS[v]}" for n, v in
                                              zip(path.inputs[1:], path.added[1:]))], fontsize=8, color=muted,
                  rotation=35, ha='right', rotation_mode='anchor')
    ax.set_ylim(.41, .46)
    ax.set_ylabel('AP (trục bắt đầu từ 0,41)', color=muted)
    ax.set_title('Sau biến rượu bia, mỗi câu hỏi thêm vào giúp rất ít', loc='left', color=ink, fontsize=13)
    ax.grid(axis='y', color='#e8e8e8', lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=muted)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.spines['bottom'].set_color('#cccccc')
    ax.legend(frameon=False, loc='lower right', labelcolor=ink, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / 'single_curve.png')


if __name__ == '__main__':
    {'prepare': prepare, 'select': select, 'curve': curve, 'plot': plot}[sys.argv[1]]()
