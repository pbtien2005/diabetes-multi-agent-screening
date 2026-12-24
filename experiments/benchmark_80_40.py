"""Evaluate the joint 80% recall / 40% precision target. Never score test."""
import json
from pathlib import Path
from experiments.train_binary import load_split
from src.prediction.model import FEATURES
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/benchmark_80_40'


def frontier(y, scores):
    p, r, t = precision_recall_curve(y, scores)
    i = max(np.flatnonzero(r[:-1] >= .8), key=lambda j: (p[j], r[j]))
    return dict(threshold=t[i], precision_at_80=p[i], recall_at_40=r[:-1][p[:-1] >= .4].max(initial=0))


def groups(raw, split, jurisdictions, x, y):
    rows = raw.loc[raw._STATE.isin(jurisdictions[split]) & raw.DIABETE4.isin([1, 3, 4])]
    np.testing.assert_array_equal(y, rows.DIABETE4.eq(1))
    np.testing.assert_allclose(x.BMI, rows._BMI5 / 100, equal_nan=True)
    np.testing.assert_array_equal(x._AGE80, rows._AGE80)
    return rows._STATE.to_numpy()


def train(x, y, factor):
    weights = np.where((y == 1) & x._AGE80.le(44), factor, 1.)
    model = HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=63, learning_rate=.05,
                early_stopping=False, class_weight='balanced', random_state=2025,
                categorical_features=[c in FEATURES[2:] and c != 'GENHLTH' for c in FEATURES])
    return model.fit(x, y, sample_weight=weights)


def totals(y, prob, flags, young, prior):
    return [len(y), y.sum(), flags.sum(), (flags & (y == 1)).sum(),
            y[young].sum(), flags[young].sum(), (flags[young] & (y[young] == 1)).sum(),
            np.square(prob-y).sum(), np.square(prior-y).sum()]


def summarize(counts):
    n, pos, alerts, tp, yp, ya, ytp, err, base = counts.T
    return dict(recall=tp/pos, precision=tp/alerts, young_recall=ytp/yp, young_precision=ytp/ya,
                brier=err/n, constant_brier=base/n, brier_gain=(base-err)/n)


def log_odds(s):
    return logit(np.clip(s, 1e-8, 1-1e-8)).reshape(-1, 1)


def main():
    OUT.mkdir(exist_ok=True)
    x, y = load_split('train')
    v, z = load_split('validation')
    raw = pd.read_csv(ROOT/'outputs/dataset_view_20261105/brfss_2025_full.csv',
                      usecols=['_STATE', 'DIABETE4', '_AGE80', '_BMI5'])
    juris = json.loads((ROOT/'reports/brfss_2025_binary.json').read_text())['jurisdictions_by_split']
    g = groups(raw, 'train', juris, x, y)
    gv = groups(raw, 'validation', juris, v, z)
    scores = {}
    for run in ['binary_v1', 'comparison_v2']:
        for path in sorted((ROOT/'models'/run).glob('*/validation_scores.csv')):
            data = pd.read_csv(path, float_precision='round_trip')
            np.testing.assert_array_equal(data.label, z)
            scores[path.parent.name] = data.score.to_numpy()
    cat = scores['catboost_d8_balanced_extended']
    scores['mean_Cat_MLP'] = (cat + scores['mlp_balanced_s2025']) / 2
    scores['mean_HGB_MLP_LR'] = (scores['hgb_d6_balanced'] + scores['mlp_balanced_s2025'] + scores['lr_balanced_c1'])/3
    folds = list(GroupKFold(5).split(x, y, g))
    summary, state_rows, intervals = [], [], []
    fig, ax = plt.subplots()
    ax.plot([0,1], [0,1], '--', color='gray')
    for factor in [1., 1.5, 2.]:
        print('Training youth weight', factor, flush=True)
        oof = np.full(len(y), np.nan)
        for fit, hold in folds:
            assert not set(g[fit]) & set(g[hold])
            m = train(x.iloc[fit], y[fit], factor)
            oof[hold] = m.predict_proba(x.iloc[hold])[:,1]
        assert np.isfinite(oof).all()
        threshold = frontier(y, oof)['threshold']
        calibrator = LogisticRegression(C=1000).fit(log_odds(oof), y)
        assert calibrator.coef_[0,0] > 0
        prob_threshold = calibrator.predict_proba(log_odds([threshold]))[0,1]
        model = train(x, y, factor)
        s = model.predict_proba(v)[:,1]
        prob = calibrator.predict_proba(log_odds(s))[:,1]
        flags = s >= threshold
        np.testing.assert_array_equal(flags, prob >= prob_threshold)
        scores[f'HGB_age_x{factor}'] = s
        if factor == 2.:
            scores['mean_Cat_weightedHGB'] = (cat+s)/2
        by_state = []
        young = v._AGE80.le(44).to_numpy()
        for state in np.unique(gv):
            mask = gv == state
            counts = np.array(totals(z[mask], prob[mask], flags[mask], young[mask], y.mean()))
            by_state.append(counts)
            state_rows.append(dict(factor=factor, state=state, n=int(mask.sum()), positive=int(z[mask].sum()),
                                   young_positive=int(z[mask & young].sum()), **summarize(counts)))
        a = np.array(by_state)
        overall = summarize(a.sum(axis=0))
        summary.append(dict(factor=factor, raw_threshold=threshold, calibrated_threshold=prob_threshold,
                            raw_brier=np.mean((s-z)**2), **overall))
        indices = np.random.default_rng(2025).integers(0, len(a), size=(5000,len(a)))
        draws = summarize(a[indices].sum(axis=1))
        for key in overall:
            lo, hi = np.quantile(draws[key], [.025, .975])
            values = summarize(a)[key]
            intervals.append(dict(factor=factor, metric=key, low=lo, high=hi, state_min=values.min(), state_max=values.max()))
        f, p = calibration_curve(z, prob, n_bins=10, strategy='quantile')
        ax.plot(p, f, marker='o', label=f'Calibrated HGB x{factor}')
        if factor == 1.:
            f0, p0 = calibration_curve(z, s, n_bins=10, strategy='quantile')
            ax.plot(p0, f0, ':', label='Raw HGB x1')
    ax.set(xlabel='Mean predicted probability / raw score', ylabel='Observed positive fraction', title='BRFSS validation | calibration by decile')
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT/'calibration.png', dpi=150)
    front = pd.DataFrame([dict(model=k, **frontier(z, s)) for k,s in scores.items()]).sort_values('precision_at_80', ascending=False)
    front.to_csv(OUT/'frontier.csv', index=False)
    pd.DataFrame(summary).to_csv(OUT/'locked.csv', index=False)
    pd.DataFrame(intervals).to_csv(OUT/'uncertainty.csv', index=False)
    pd.DataFrame(state_rows).to_csv(OUT/'by_state.csv', index=False)
    print(front.head(3).to_string(index=False)); print(front.nlargest(1,'recall_at_40').to_string(index=False))
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == '__main__':
    main()
