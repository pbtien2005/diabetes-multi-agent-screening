"""Why does precision stay near 31% at 80% recall? Explains a result, selects nothing.

    python -m experiments.precision_limit

Fits the tree model on train with fewer or more inputs and rows and reads it on
validation, then describes the test rows the deployed MLP flags at 80% recall.
"""
import zipfile

import numpy as np
import pandas as pd

from experiments.study_v3 import DATA, FEATURES, OUT, ROOT, SEED, fit_hgb, inputs, load
from src.data.protocol import select_threshold

RUNS = [(12, 1.), (19, .05), (19, .2), (19, .5), (19, 1.), (47, 1.)]


def fit_run(count, share):
    from sklearn.metrics import average_precision_score, precision_recall_curve
    names = {12: inputs('clinical12'), 19: inputs('selected'), 47: FEATURES}[count]
    matrix, target = np.load(DATA / 'train_matrix.npy', mmap_mode='r'), np.load(DATA / 'train_target.npy')
    rows = np.sort(np.random.default_rng(SEED).permutation(len(target))[:int(len(target) * share)])
    model = fit_hgb(np.asarray(matrix[:, [FEATURES.index(n) for n in names]])[rows], target[rows], names)
    valid = load('validation', [*names, 'target'])
    score = model.predict_proba(valid[names].to_numpy(np.float32))[:, 1]
    precision, recall, _ = precision_recall_curve(valid.target, score)
    return {'inputs': count, 'train_rows': len(rows), 'ap': average_precision_score(valid.target, score),
            'precision_at_recall_80': precision[recall >= .8].max(),
            'recall_at_precision_40': recall[precision >= .4].max()}


def prediabetes_rows(year):
    """Rows answered 'no, but pre-diabetes or borderline' (DIABETE4 = 4)."""
    path, offset, found = next((ROOT / 'data/raw').rglob(f'LLCP{year}XPT.zip')), 0, []
    with zipfile.ZipFile(path) as archive:
        member = next(n for n in archive.namelist() if n.strip().upper().endswith('.XPT'))
        with archive.open(member) as source, pd.read_sas(source, format='xport', chunksize=60000) as reader:
            for chunk in reader:
                found += list(offset + 1 + np.flatnonzero(chunk.DIABETE4.eq(4)))
                offset += len(chunk)
    return pd.DataFrame({'survey_year': year, 'source_row': found, 'prediabetes': True})


def profiles(prediabetes):
    from src.prediction.registry import load_registered_predictor
    names = inputs('selected')
    model = load_registered_predictor(ROOT / 'models/screening19/registry.json').model
    valid = load('validation', [*names, 'target'])
    threshold = select_threshold(valid.target.to_numpy(), model.predict_proba(valid[names])[:, 1], min_recall=.8)
    test = load('test', ['survey_year', 'source_row', 'target', *names])
    test = test.merge(prediabetes, how='left', on=['survey_year', 'source_row'])
    flagged = pd.read_csv(OUT / 'mlp_test_predictions.csv').score.to_numpy() >= threshold
    yes = lambda column: 100 * column.dropna().eq(1).mean()
    rows = []
    for name, mask in {'flagged_with_label': flagged & test.target.eq(1), 'flagged_without_label': flagged & test.target.eq(0),
                       'not_flagged_without_label': ~flagged & test.target.eq(0)}.items():
        part = test[mask]
        rows.append({'group': name, 'rows': len(part), 'mean_age': part._AGE80.mean(), 'mean_bmi': part.BMI.mean(),
                     'hypertension_pct': yes(part.BPHIGH6), 'high_cholesterol_pct': yes(part.TOLDHI3),
                     'fair_or_poor_health_pct': 100 * part.GENHLTH.dropna().ge(4).mean(),
                     'prediabetes_pct': 100 * part.prediabetes.eq(True).mean()})
    return pd.DataFrame(rows)


def main():
    from joblib import Parallel, delayed
    prediabetes = pd.concat(Parallel(n_jobs=3)(delayed(prediabetes_rows)(y) for y in (2021, 2023, 2025)))
    fits = pd.DataFrame(Parallel(n_jobs=2)(delayed(fit_run)(*run) for run in RUNS))
    fits.to_csv(OUT / 'precision_limit_fits.csv', index=False)
    groups = profiles(prediabetes)
    groups.to_csv(OUT / 'precision_limit_profiles.csv', index=False)
    print(fits.round(4).to_string(), groups.round(2).T.to_string(), sep='\n')


if __name__ == '__main__':
    main()
