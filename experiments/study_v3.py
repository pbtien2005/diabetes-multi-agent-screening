"""Choose inputs, train and evaluate on the rebuilt dataset (build_dataset_v3).

    python -m experiments.study_v3 select                 # train only, 3-fold CV
    python -m experiments.study_v3 fit <mlp|catboost|ft> <clinical12|chosen>
    python -m experiments.study_v3 lock                   # calibration + threshold on validation
    python -m experiments.study_v3 test                   # locked models

Roles: train fits models and chooses inputs; validation chooses the stopping
point of each model, the calibration and the threshold; test is only read by the last command.
Model settings and weights are those of the deployed clinical12 study.
CatBoost needs .ml_deps in PYTHONPATH. The demo registry is never written.
"""
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from experiments import train_features_v2 as models_v2
from experiments.build_dataset_v3 import DATA, FEATURES, OUT, ROOT
from experiments.select_features_v2 import NUMERIC, ORDINAL
from src.data.profile import CLINICAL12

MODELS = ROOT / 'models/dataset_v3'
SEED = 2025
RULE = {'start': 'clinical12', 'model': 'HGB 200 rounds, 31 leaves, project class/age weights',
        'folds': '3 folds inside train, stratified by label',
        'add': 'the variable with the largest mean AP gain, one at a time',
        'stop_when_best_gain_below': .0005, 'max_inputs': 20}
# The 12-input MLP only shows what the new inputs add; the others share the 19 inputs.
RUNS = [('mlp', 'clinical12'), ('mlp', 'chosen'), ('catboost', 'chosen'), ('ft', 'chosen')]
FAMILIES = list(dict.fromkeys(family for family, _ in RUNS))
MAX_EPOCHS, PATIENCE = 60, 10
# Raised from .80 at the project owner's request: a missed patient costs more than a
# false alarm. The .80 test results had already been seen when this was decided.
MIN_RECALL = .85


def load(split, columns=None):
    return pd.read_csv(DATA / f'{split}.csv', usecols=columns)


def inputs(name):
    if name == 'clinical12':
        return list(CLINICAL12)
    return json.loads((OUT / 'selected.json').read_text())['columns']


def fit_hgb(x, y, names):
    from sklearn.ensemble import HistGradientBoostingClassifier
    weights = np.where((x[:, names.index('_AGE80')] <= 44) & (y == 1), 1.5, 1.)
    return HistGradientBoostingClassifier(
        max_iter=200, max_leaf_nodes=31, learning_rate=.05, class_weight='balanced', early_stopping=False,
        random_state=SEED, categorical_features=[n not in NUMERIC + ORDINAL for n in names]).fit(
            x, y, sample_weight=weights)


def score_fold(names, fold):
    from sklearn.metrics import average_precision_score
    matrix = np.load(DATA / 'train_matrix.npy', mmap_mode='r')
    target, folds = np.load(DATA / 'train_target.npy'), np.load(DATA / 'train_folds.npy')
    index, hold = [FEATURES.index(n) for n in names], folds == fold
    x = np.asarray(matrix[:, index])
    model = fit_hgb(x[~hold], target[~hold], names)
    return float(average_precision_score(target[hold], model.predict_proba(x[hold])[:, 1]))


def select():
    from joblib import Parallel, delayed
    from sklearn.model_selection import StratifiedKFold
    train = load('train', [*FEATURES, 'target'])
    target = train.target.to_numpy()
    folds = np.empty(len(train), dtype=np.int8)
    for i, (_, hold) in enumerate(StratifiedKFold(3, shuffle=True, random_state=SEED).split(folds, target)):
        folds[hold] = i
    np.save(DATA / 'train_matrix.npy', train[FEATURES].to_numpy(np.float32))
    np.save(DATA / 'train_target.npy', target)
    np.save(DATA / 'train_folds.npy', folds)
    del train
    (OUT / 'selection_rule.json').write_text(json.dumps(RULE, indent=2))
    path = OUT / 'cv_scores.json'
    cache = json.loads(path.read_text()) if path.exists() else {}

    def score(sets):
        jobs = [(s, f) for s in sets for f in range(3) if f'{"|".join(s)}#{f}' not in cache]
        for start in range(0, len(jobs), 12):
            batch = jobs[start:start + 12]
            done = Parallel(n_jobs=4)(delayed(score_fold)(s, f) for s, f in batch)
            cache.update({f'{"|".join(s)}#{f}': r for (s, f), r in zip(batch, done)})
            path.write_text(json.dumps(cache))
        return [np.array([cache[f'{"|".join(s)}#{f}'] for f in range(3)]) for s in sets]

    chosen, left = list(CLINICAL12), [f for f in FEATURES if f not in CLINICAL12]
    base = score([chosen])[0]
    last = {c: np.inf for c in left}
    steps = [{'inputs': 12, 'added': '(clinical12)', 'cv_ap': base.mean(), 'kept': True}]
    print(steps[0], flush=True)
    kept, going = list(chosen), True
    while len(chosen) < RULE['max_inputs']:
        fresh = {}
        while True:  # rescore in order of the last gain until nothing older can win
            stale = sorted((c for c in left if c not in fresh), key=lambda c: -last[c])
            best = max(fresh, key=lambda c: fresh[c].mean()) if fresh else None
            if best and (not stale or fresh[best].mean() >= last[stale[0]]):
                break
            batch = stale if np.isinf(last[stale[0]]) else stale[:4]
            for c, result in zip(batch, score([chosen + [c] for c in batch])):
                fresh[c] = result - base
                last[c] = fresh[c].mean()
        if len(chosen) == 12:
            first = pd.DataFrame([{'variable': c, 'gain': g.mean(), 'worst_fold_gain': g.min()}
                                  for c, g in fresh.items()]).sort_values('gain', ascending=False)
            first.to_csv(OUT / 'selection_round1.csv', index=False)
            print(first.round(5).to_string(index=False), flush=True)
        gain = fresh[best]
        going = going and gain.mean() >= RULE['stop_when_best_gain_below']
        chosen.append(best)
        left.remove(best)
        base = base + gain
        if going:
            kept.append(best)
        steps.append({'inputs': len(chosen), 'added': best, 'cv_ap': base.mean(), 'gain': gain.mean(),
                      'worst_fold_gain': gain.min(), 'kept': going})
        print(steps[-1], flush=True)
    everything = float(score([list(FEATURES)])[0].mean())
    pd.DataFrame(steps).to_csv(OUT / 'selection_path.csv', index=False)
    (OUT / 'selected.json').write_text(json.dumps(
        {'columns': kept, 'added': kept[12:], 'rule': RULE, 'all_inputs': len(FEATURES),
         'all_inputs_cv_ap': everything}, indent=2))
    print('SELECTED', len(kept), kept[12:], 'ALL', len(FEATURES), round(everything, 4), flush=True)


def fit_lr(frame, names):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    numeric = [n for n in names if n in NUMERIC]
    model = make_pipeline(ColumnTransformer([
        ('numeric', make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler()), numeric),
        ('category', make_pipeline(SimpleImputer(strategy='constant', fill_value=-1),
                                   OneHotEncoder(handle_unknown='ignore')),
         [n for n in names if n not in numeric])]), LogisticRegression(max_iter=500))
    return model.fit(frame[names], frame.target,
                     logisticregression__sample_weight=models_v2.sample_weights(frame))


def fit_mlp(train, valid, names):
    """MLP 128-64 with the settings of train_features_v2, kept at its best validation epoch."""
    import copy
    import torch
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import average_precision_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    torch.set_num_threads(6)
    torch.manual_seed(SEED)
    numeric = [n for n in names if n in NUMERIC]
    processor = ColumnTransformer([
        ('numeric', make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler()), numeric),
        ('category', make_pipeline(SimpleImputer(strategy='constant', fill_value=-1),
                                   OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=np.float32)),
         [n for n in names if n not in numeric])])
    x = torch.from_numpy(processor.fit_transform(train[names]).astype(np.float32))  # learned on train only
    y = torch.from_numpy(train.target.to_numpy(np.float32))
    w = torch.from_numpy(models_v2.sample_weights(train).astype(np.float32))
    net = models_v2.network(x.shape[1])
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=1e-4)
    loss_fn, rng = torch.nn.BCEWithLogitsLoss(reduction='none'), np.random.default_rng(SEED)
    model, history, best, state = {'processor': processor, 'width': x.shape[1]}, [], -1., None
    for epoch in range(1, MAX_EPOCHS + 1):
        net.train()
        total = 0.
        for index in torch.from_numpy(rng.permutation(len(x))).split(4096):
            optimizer.zero_grad(set_to_none=True)
            loss = (loss_fn(net(x[index]).flatten(), y[index]) * w[index]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
            optimizer.step()
            total += loss.item() * len(index)
        current = copy.deepcopy(net.state_dict())
        ap = float(average_precision_score(
            valid.target, models_v2.predict('mlp', {**model, 'state': current}, valid, names)))
        history.append({'epoch': epoch, 'train_loss': total / len(x), 'validation_ap': ap})
        if ap > best:
            best, state, best_epoch = ap, current, epoch
        if epoch - best_epoch >= PATIENCE:
            break
    return {**model, 'state': state, 'history': history, 'best_epoch': best_epoch}


def fit_catboost(train, valid, names):
    """CatBoost depth 6, lr .05 as deployed, but the number of trees is chosen on validation."""
    from catboost import CatBoostClassifier, Pool
    cat = [n for n in names if n not in NUMERIC + ORDINAL]
    pools = [Pool(models_v2.catboost_frame(f, names), f.target, weight=models_v2.sample_weights(f), cat_features=cat)
             for f in (train, valid)]
    model = CatBoostClassifier(iterations=3000, depth=6, learning_rate=.05, loss_function='Logloss',
                               random_seed=SEED, thread_count=4, allow_writing_files=False, verbose=200)
    return model.fit(pools[0], eval_set=pools[1], early_stopping_rounds=100, use_best_model=True)


def ft_tensors(model, frame):
    """Category 0 means missing or unseen; numbers use bounds, median and scale learned on train."""
    import torch
    category = np.zeros((len(frame), len(model['codes'])), dtype=np.int64)
    for i, (name, codes) in enumerate(model['codes'].items()):
        value = frame[name].to_numpy()
        place = np.clip(np.searchsorted(codes, np.nan_to_num(value, nan=codes[0])), 0, len(codes) - 1)
        category[:, i] = np.where(codes[place] == value, place + 1, 0)
    number = np.zeros((len(frame), len(model['numbers'])), dtype=np.float32)
    missing = np.zeros_like(number)
    for i, (name, (low, high, median, mean, std)) in enumerate(model['numbers'].items()):
        value = frame[name].to_numpy()
        missing[:, i] = np.isnan(value)
        number[:, i] = (np.clip(np.where(np.isnan(value), median, value), low, high) - mean) / std
    return [torch.from_numpy(a) for a in (category, number, missing)]


def ft_network(model):
    from src.prediction.ft_transformer import DEFAULT_CONFIG as c, FTNet
    return FTNet([len(v) + 1 for v in model['codes'].values()], len(model['numbers']), c['d'], c['blocks'],
                 c['heads'], c['ffn'], c['dropout'])


def ft_predict(model, frame):
    import torch
    net = ft_network(model)
    net.load_state_dict(model['state'])
    net.eval()
    parts = ft_tensors(model, frame)
    with torch.inference_mode():
        return torch.cat([torch.sigmoid(net(*(p[i:i + 8192] for p in parts)))
                          for i in range(0, len(frame), 8192)]).numpy().astype(float)


def fit_ft(train, valid, names, epochs=None, progress=None):
    """FT-Transformer with the project's configuration, kept at its best validation epoch."""
    import copy
    import torch
    from sklearn.metrics import average_precision_score
    from src.prediction.ft_transformer import DEFAULT_CONFIG as c, optimizer_groups
    torch.set_num_threads(8)
    torch.manual_seed(SEED)
    model = {'codes': {}, 'numbers': {}}
    for name in names:
        value = train[name].dropna().to_numpy()
        if name in NUMERIC:
            low, high = np.percentile(value, [.1, 99.9])
            value = np.clip(value, low, high)
            model['numbers'][name] = (low, high, np.median(value), value.mean(), value.std())
        else:
            model['codes'][name] = np.unique(value)
    parts = ft_tensors(model, train)
    y = torch.from_numpy(train.target.to_numpy(np.float32))
    w = torch.from_numpy(models_v2.sample_weights(train).astype(np.float32))
    net, epochs = ft_network(model), epochs or c['epochs']
    optimizer = torch.optim.AdamW(optimizer_groups(net, c['weight_decay']), lr=c['lr'])
    steps = -(-len(y) // c['batch'])
    total, warmup = steps * epochs, steps * c['warmup_epochs']
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: (s + 1) / warmup if s < warmup else
                                                 .01 + .495 * (1 + np.cos(np.pi * (s - warmup) / max(1, total - warmup))))
    loss_fn, rng, best, history = torch.nn.BCEWithLogitsLoss(reduction='none'), np.random.default_rng(SEED), -1., []
    for epoch in range(1, epochs + 1):
        net.train()
        running, start = 0., perf_counter()
        for index in torch.from_numpy(rng.permutation(len(y))).split(c['batch']):
            optimizer.zero_grad(set_to_none=True)
            loss = (loss_fn(net(*(p[index] for p in parts)), y[index]) * w[index]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), c['clip'])
            optimizer.step()
            schedule.step()
            running += loss.item() * len(index)
        current = {**model, 'state': copy.deepcopy(net.state_dict())}
        ap = float(average_precision_score(valid.target, ft_predict(current, valid)))
        history.append({'epoch': epoch, 'train_loss': running / len(y), 'validation_ap': ap,
                        'seconds': perf_counter() - start})
        print('ft epoch', epoch, round(ap, 4), f"{history[-1]['seconds']:.0f}s", flush=True)
        if ap > best:
            best, kept = ap, {**current, 'best_epoch': epoch}
        if progress:
            progress(kept, history)
    return {**kept, 'history': history}


def predict(family, model, frame, names):
    if family == 'ft':
        return ft_predict(model, frame)
    if family == 'hgb':
        return model.predict_proba(frame[names].to_numpy(np.float32))[:, 1]
    if family == 'lr':
        return model.predict_proba(frame[names])[:, 1]
    return models_v2.predict(family, model, frame, names)


def folder(family, name):
    return MODELS / f'{family}_{name}'


def fit(family, name):
    names, start = inputs(name), perf_counter()
    train = load('train', [*names, 'target'])
    if family == 'hgb':
        model = fit_hgb(train[names].to_numpy(np.float32), train.target.to_numpy(), names)
    elif family == 'catboost':
        model = fit_catboost(train, load('validation', [*names, 'target']), names)
        print('trees', model.tree_count_, flush=True)
    elif family == 'ft':
        model = fit_ft(train, load('validation', [*names, 'target']), names, progress=lambda kept, history:
                       pd.DataFrame(history).to_csv(OUT / f'ft_{name}_history.csv', index=False))
    elif family == 'mlp':
        model = fit_mlp(train, load('validation', [*names, 'target']), names)
        pd.DataFrame(model['history']).to_csv(OUT / f'mlp_{name}_history.csv', index=False)
        print('best epoch', model['best_epoch'], 'of', len(model['history']), flush=True)
    else:
        model = {'lr': fit_lr}[family](train, names)
    folder(family, name).mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder(family, name) / 'model.joblib')
    print(family, name, len(names), f'{perf_counter() - start:.0f}s', flush=True)


def apply(family, name, frame):
    path = folder(family, name)
    manifest = json.loads((path / 'manifest.json').read_text())
    assert hashlib.sha256((path / 'model.joblib').read_bytes()).hexdigest() == manifest['model_sha256']
    from scipy.special import logit
    score = predict(family, joblib.load(path / 'model.joblib'), frame, manifest['features'])
    probability = joblib.load(path / 'calibrator.joblib').predict_proba(
        logit(np.clip(score, 1e-8, 1 - 1e-8)).reshape(-1, 1))[:, 1]
    return score, probability, score >= manifest['threshold']


def measure(label, score, probability, flagged, age):
    from sklearn.metrics import precision_recall_curve
    precision, recall, _ = precision_recall_curve(label, score)
    result = models_v2.measure(label, score, probability, flagged, age)
    p, r = result['precision'], result['recall']
    return {**result, 'f2': 5 * p * r / (4 * p + r), 'specificity': float((~flagged[label == 0]).mean()),
            'recall_at_precision40': float(recall[:-1][precision[:-1] >= .4].max())}


def lock():
    from src.data.protocol import select_threshold
    from src.prediction.study import calibrate
    frame = load('validation')
    label, rows = frame.target.to_numpy(), []
    for family, name in RUNS:
        path = folder(family, name)
        score = predict(family, joblib.load(path / 'model.joblib'), frame, inputs(name))
        joblib.dump(calibrate(label, score), path / 'calibrator.joblib')
        (path / 'manifest.json').write_text(json.dumps({
            'family': family, 'features': inputs(name), 'threshold': select_threshold(label, score, min_recall=MIN_RECALL),
            'threshold_rule': f'highest precision with recall >= {MIN_RECALL:.2f} on validation',
            'model_sha256': hashlib.sha256((path / 'model.joblib').read_bytes()).hexdigest(),
            'status': 'research_only', 'deployed': False}, indent=2))
        rows.append({'model': family, 'inputs': name, 'n': len(inputs(name)),
                     **measure(label, *apply(family, name, frame), frame._AGE80.to_numpy())})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / 'validation_results.csv', index=False)
    print(table.round(4).to_string(index=False), flush=True)


def test():
    from sklearn.metrics import average_precision_score
    frame = load('test')
    label, age = frame.target.to_numpy(), frame._AGE80.to_numpy()
    # Respondents of the 14 states held out before were never read for 2021 and 2023.
    old = pd.concat([pd.read_pickle(ROOT / f'data/processed/brfss_features_v2/{n}.pkl')[['survey_year', 'source_row']]
                     for n in ['train', 'validation', 'test']])
    unused = frame.merge(old, on=['survey_year', 'source_row'], how='left', indicator=True)._merge.eq(
        'left_only').to_numpy()
    results, scored = [], {}
    for family, name in RUNS:
        s = scored[family, name] = apply(family, name, frame)
        results.append({'model': family, 'inputs': name, 'n': len(inputs(name)), **measure(label, *s, age)})
    table = pd.DataFrame(results)
    table.to_csv(OUT / 'test_results.csv', index=False)
    print(table.round(4).to_string(index=False), flush=True)
    parts = []
    for family in FAMILIES:
        s = scored[family, 'chosen']
        masks = {**{f'year {y}': frame.survey_year.eq(y).to_numpy() for y in (2021, 2023, 2025)},
                 'never used before': unused}
        for part, m in masks.items():
            parts.append({'model': family, 'part': part, 'rows': int(m.sum()), 'positive_share': label[m].mean(),
                          **measure(label[m], *(v[m] for v in s), age[m])})
    parts = pd.DataFrame(parts)
    parts.to_csv(OUT / 'test_by_part.csv', index=False)
    print(parts.round(4).to_string(index=False), flush=True)
    rng, gains = np.random.default_rng(SEED), {}
    draws = [rng.integers(0, len(label), len(label)) for _ in range(200)]
    values = {run: np.array([[average_precision_score(label[i], s[0][i]), label[i][s[2][i]].mean(),
                              s[2][i][label[i] == 1].mean()] for i in draws]) for run, s in scored.items()}
    for run, v in values.items():  # intervals of each model, and of its paired change from the 19-input MLP
        change = v - values['mlp', 'chosen']
        gains['_'.join(run)] = {k: {'ci95': np.percentile(v[:, j], [2.5, 97.5]).round(4).tolist(),
                                    'minus_mlp_chosen_ci95': np.percentile(change[:, j], [2.5, 97.5]).round(4).tolist()}
                                for j, k in enumerate(['ap', 'precision', 'recall'])}
    (OUT / 'test_intervals.json').write_text(json.dumps(gains, indent=2))
    print(json.dumps(gains), flush=True)
    for family in FAMILIES:
        s = scored[family, 'chosen']
        pd.DataFrame({'survey_year': frame.survey_year, 'source_row': frame.source_row, 'state': frame.state,
                      'label': label, 'score': s[0], 'probability': s[1], 'flagged': s[2]}).to_csv(
                          OUT / f'{family}_test_predictions.csv', index=False)


if __name__ == '__main__':
    {'select': select, 'fit': fit, 'lock': lock, 'test': test}[sys.argv[1]](*sys.argv[2:])
