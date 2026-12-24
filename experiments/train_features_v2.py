"""Train CatBoost and the MLP on the inputs chosen by select_features_v2.

    python -m experiments.train_features_v2 fit <catboost|mlp> <0|1|2|final>
    python -m experiments.train_features_v2 lock       # threshold + calibration, train only
    python -m experiments.train_features_v2 evaluate <validation|test>

Model settings, weights, folds and the recall>=80% threshold rule are the ones
of the deployed clinical12 study, so the inputs are the only change. Artifacts go
to models/features_v2; the demo registry is never written here.
"""
import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter

for _name in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(_name, '4')

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import average_precision_score, roc_auc_score

from experiments.select_features_v2 import DATA, NUMERIC, ORDINAL, OUT, ROOT
from src.data.protocol import geographic_folds, select_threshold
from src.prediction.study import calibrate, write_json

MODELS = ROOT / 'models/features_v2'
OLD = ROOT / 'reports/clinical12_nested_v1'
OLD_NAME = {'catboost': 'selected', 'mlp': 'deep_learning'}
SEED = 2025


def columns():
    return json.loads((OUT / 'selected.json').read_text())['columns']


def sample_weights(frame):
    from sklearn.utils.class_weight import compute_sample_weight
    return compute_sample_weight('balanced', frame.target) * np.where(
        frame._AGE80.le(44) & frame.target.eq(1), 1.5, 1.)


def catboost_frame(frame, names):
    result = frame[names].copy()
    for name in names:
        if name not in NUMERIC + ORDINAL:
            result[name] = result[name].map(lambda v: 'missing' if np.isnan(v) else str(int(v)))
    return result


def fit_catboost(frame, names):
    from catboost import CatBoostClassifier
    model = CatBoostClassifier(iterations=400, depth=6, learning_rate=.05, loss_function='Logloss',
                               random_seed=SEED, thread_count=4, allow_writing_files=False, verbose=False,
                               cat_features=[n for n in names if n not in NUMERIC + ORDINAL])
    return model.fit(catboost_frame(frame, names), frame.target, sample_weight=sample_weights(frame))


def network(width):
    from torch import nn
    return nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Dropout(.2),
                         nn.Linear(128, 64), nn.ReLU(), nn.Dropout(.2), nn.Linear(64, 1))


def fit_mlp(frame, names, epochs=50):
    import torch
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    numeric = [n for n in names if n in NUMERIC]
    processor = ColumnTransformer([
        ('numeric', make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler()), numeric),
        ('category', make_pipeline(SimpleImputer(strategy='constant', fill_value=-1),
                                   OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
         [n for n in names if n not in numeric])])
    x = torch.from_numpy(processor.fit_transform(frame[names]).astype(np.float32))
    y = torch.from_numpy(frame.target.to_numpy(np.float32))
    w = torch.from_numpy(sample_weights(frame).astype(np.float32))
    net = network(x.shape[1])
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=1e-4)
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction='none')
    rng = np.random.default_rng(SEED)
    for _ in range(epochs):
        net.train()
        order = torch.from_numpy(rng.permutation(len(x)))
        for index in order.split(4096):
            optimizer.zero_grad(set_to_none=True)
            loss = (loss_fn(net(x[index]).flatten(), y[index]) * w[index]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
            optimizer.step()
    return {'processor': processor, 'state': net.state_dict(), 'width': x.shape[1]}


def predict(family, model, frame, names):
    if family == 'catboost':
        return model.predict_proba(catboost_frame(frame, names))[:, 1]
    import torch
    net = network(model['width'])
    net.load_state_dict(model['state'])
    net.eval()
    x = torch.from_numpy(model['processor'].transform(frame[names]).astype(np.float32))
    with torch.inference_mode():
        return torch.cat([torch.sigmoid(net(b)) for b in x.split(8192)]).flatten().numpy().astype(float)


def fit(family, part):
    names, start = columns(), perf_counter()
    folder = MODELS / family
    folder.mkdir(parents=True, exist_ok=True)
    train = pd.read_pickle(DATA / 'train.pkl')[[*names, 'target', '_STATE', 'survey_year']]
    fit_fn = {'catboost': fit_catboost, 'mlp': fit_mlp}[family]
    if part == 'final':
        joblib.dump(fit_fn(train, names), folder / 'model.joblib')
    else:
        rows, hold = list(geographic_folds(train, n_splits=3))[int(part)]
        assert not set(train._STATE.iloc[rows]) & set(train._STATE.iloc[hold])
        score = predict(family, fit_fn(train.iloc[rows], names), train.iloc[hold], names)
        np.savez_compressed(folder / f'oof_{part}.npz', index=hold, score=score)
        print(family, part, 'AP', round(average_precision_score(train.target.iloc[hold], score), 4), end=' ')
    print(family, part, f'{perf_counter() - start:.0f}s', flush=True)


def lock():
    names = columns()
    train = pd.read_pickle(DATA / 'train.pkl')[['target', 'survey_year']]
    current = train.survey_year.eq(2025).to_numpy()
    for family in OLD_NAME:
        oof = np.full(len(train), np.nan)
        for part in range(3):
            with np.load(MODELS / family / f'oof_{part}.npz') as saved:
                oof[saved['index']] = saved['score']
        assert np.isfinite(oof[current]).all() and np.isnan(oof[~current]).all()
        label = train.target.to_numpy()[current]
        joblib.dump(calibrate(label, oof[current]), MODELS / family / 'calibrator.joblib')
        write_json(MODELS / family / 'manifest.json', {
            'family': family, 'features': names, 'threshold': select_threshold(label, oof[current]),
            'oof_ap': float(average_precision_score(label, oof[current])), 'prior': float(label.mean()),
            'model_sha256': hashlib.sha256((MODELS / family / 'model.joblib').read_bytes()).hexdigest(),
            'status': 'research_only', 'deployed': False})
        print(family, json.loads((MODELS / family / 'manifest.json').read_text())['threshold'], flush=True)


def measure(label, score, probability, flagged, age):
    young = age <= 44
    return {'ap': float(average_precision_score(label, score)), 'auc': float(roc_auc_score(label, score)),
            'precision': float(label[flagged].mean()), 'recall': float(flagged[label == 1].mean()),
            'brier': float(np.mean((probability - label) ** 2)), 'flagged_share': float(flagged.mean()),
            'young_recall': float(flagged[young & (label == 1)].mean()),
            'young_precision': float(label[young & flagged].mean())}


def evaluate(split):
    names = columns()
    frame = pd.read_pickle(DATA / f'{split}.pkl')
    label, state = frame.target.to_numpy(), frame._STATE.to_numpy()
    report = {}
    for family, old_name in OLD_NAME.items():
        folder = MODELS / family
        manifest = json.loads((folder / 'manifest.json').read_text())
        assert manifest['features'] == names
        assert hashlib.sha256((folder / 'model.joblib').read_bytes()).hexdigest() == manifest['model_sha256']
        score = predict(family, joblib.load(folder / 'model.joblib'), frame, names)
        probability = joblib.load(folder / 'calibrator.joblib').predict_proba(
            logit(np.clip(score, 1e-8, 1 - 1e-8)).reshape(-1, 1))[:, 1]
        flagged = score >= manifest['threshold']
        old = pd.read_csv(OLD / f'{old_name}_{split}_predictions.csv')
        assert old.source_row.equals(frame.source_row) and old.label.equals(frame.target), 'rows differ'
        old_flag = old.flagged.to_numpy(bool)
        pd.DataFrame({'source_row': frame.source_row, 'state': state, 'label': label, 'raw_score': score,
                      'probability': probability, 'flagged': flagged}).to_csv(
                          OUT / f'{family}_{split}_predictions.csv', index=False)
        gains, rng = [], np.random.default_rng(SEED)
        for _ in range(300):
            i = rng.integers(0, len(label), len(label))
            gains.append([average_precision_score(label[i], score[i])
                          - average_precision_score(label[i], old.raw_score.to_numpy()[i]),
                          label[i][flagged[i]].mean() - label[i][old_flag[i]].mean()])
        per_state = {int(s): float(average_precision_score(label[state == s], score[state == s])
                                   - average_precision_score(label[state == s], old.raw_score[state == s]))
                     for s in np.unique(state)}
        age = frame._AGE80.to_numpy()
        report[family] = {
            'new': measure(label, score, probability, flagged, age),
            'clinical12': measure(label, old.raw_score.to_numpy(), old.probability.to_numpy(), old_flag, age),
            'ap_gain_ci95': np.percentile([g[0] for g in gains], [2.5, 97.5]).tolist(),
            'precision_gain_ci95': np.percentile([g[1] for g in gains], [2.5, 97.5]).tolist(),
            'ap_gain_by_state': per_state}
        for version in ['clinical12', 'new']:
            print(split, family, version, {k: round(v, 4) for k, v in report[family][version].items()})
        print('  AP gain 95%', np.round(report[family]['ap_gain_ci95'], 4), 'precision gain 95%',
              np.round(report[family]['precision_gain_ci95'], 4), 'states up',
              sum(v > 0 for v in per_state.values()), '/', len(per_state), flush=True)
    write_json(OUT / f'{split}.json', {'split': split, 'rows': len(frame), 'features': names, 'models': report})


if __name__ == '__main__':
    {'fit': fit, 'lock': lock, 'evaluate': evaluate}[sys.argv[1]](*sys.argv[2:])
