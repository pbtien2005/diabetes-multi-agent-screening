"""Nested feature ablations with train-only thresholds and calibration."""
from experiments.compare_models import load_data, ROOT
from experiments.benchmark_80_40 import frontier, totals, summarize, log_odds
from experiments.train_binary import write_json, sha256
from src.prediction.model import FEATURES
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
import matplotlib.pyplot as plt

OUT = ROOT / 'reports/feature_expansion'
MODELS = ROOT / 'models/feature_expansion'
EXTRA = ['_SMOKER3', '_RFDRHV9', '_FRUTSU1', '_VEGESU1', 'INCOME3', 'EMPLOY1',
         'MARITAL', 'CHCKDNY2', 'CHECKUP1', 'MEDCOST1', 'BPMEDS1']
FIRST = ['SLEPTIM1', 'PHYSHLTH', 'MENTHLTH', 'DIFFWALK', 'EDUCA']
SETS = {'base11': FEATURES, 'lifestyle20': FEATURES + FIRST + EXTRA[:4],
        'social23': FEATURES + FIRST + EXTRA[:7],
        'history27': FEATURES + FIRST + EXTRA}


def fit(x, y, columns):
    numeric = ['_AGE80', 'BMI', 'GENHLTH', 'SLEPTIM1', 'PHYSHLTH', 'MENTHLTH', '_FRUTSU1', '_VEGESU1']
    model = HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=63, learning_rate=.05,
              class_weight='balanced', early_stopping=False, random_state=2025,
              categorical_features=[c not in numeric for c in columns])
    w = np.where(x._AGE80.le(44) & (y == 1), 1.5, 1.)
    return model.fit(x[columns], y, sample_weight=w)


def main():
    OUT.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    x, v = load_data()
    raw_path = ROOT/'outputs/dataset_view_20261105/brfss_2025_full.csv'
    raw = pd.read_csv(raw_path, usecols=['DIABETE4', '_STATE'] + EXTRA)
    raw = raw.loc[raw.DIABETE4.isin([1,3,4])].reset_index(drop=True)
    splits = pd.read_csv(ROOT/'data/processed/brfss_2025_binary.csv', usecols=['diabetes_reported', 'split'])
    np.testing.assert_array_equal(raw.DIABETE4.eq(1).astype(int), splits.diabetes_reported)
    for name in ['_SMOKER3', '_RFDRHV9', 'EMPLOY1', 'MARITAL']:
        raw[name] = raw[name].mask(raw[name].eq(9))
    raw.INCOME3 = raw.INCOME3.mask(raw.INCOME3.isin([77,99]))
    for name in ['CHCKDNY2', 'CHECKUP1', 'MEDCOST1', 'BPMEDS1']:
        raw[name] = raw[name].mask(raw[name].isin([7,9]))
    raw[['_FRUTSU1', '_VEGESU1']] /= 100
    for name, low, high in [('_SMOKER3',1,4),('_RFDRHV9',1,2),('INCOME3',1,11),('EMPLOY1',1,8),
                              ('MARITAL',1,6),('CHCKDNY2',1,2),('MEDCOST1',1,2),('BPMEDS1',1,2)]:
        assert raw[name].dropna().between(low,high).all()
    assert raw.CHECKUP1.dropna().isin([1,2,3,4,8]).all()
    for frame, split in [(x,'train'),(v,'validation')]:
        frame[EXTRA] = raw.loc[splits.split.eq(split),EXTRA].reset_index(drop=True)
    gt = raw.loc[splits.split.eq('train'),'_STATE'].to_numpy()
    gv = raw.loc[splits.split.eq('validation'),'_STATE'].to_numpy()
    assert not set(gt) & set(gv)
    y, z = x.diabetes_reported.to_numpy(), v.diabetes_reported.to_numpy()
    manifest = {'script_sha256':sha256(__import__('pathlib').Path(__file__)),
                'raw_sha256':sha256(raw_path), 'weight':1.5, 'folds':5, 'sets':SETS,
                'old_test_sha256':sha256(ROOT/'reports/binary_v1/test_results.json')}
    write_json(MODELS/'manifest.json', manifest)
    pd.concat([x[SETS['history27']].isna().mean().rename('train'),
               v[SETS['history27']].isna().mean().rename('validation')],axis=1).to_csv(OUT/'missingness.csv')
    folds = list(GroupKFold(5).split(x,y,gt))
    rows, states = [], []
    fig, ax = plt.subplots()
    ax.plot([0,1],[0,1],'--',color='gray')
    for name, columns in SETS.items():
        print('TRAIN', name, flush=True)
        oof = np.full(len(y),np.nan)
        for train, hold in folds:
            assert not set(gt[train]) & set(gt[hold])
            model = fit(x.iloc[train],y[train],columns)
            oof[hold] = model.predict_proba(x.iloc[hold][columns])[:,1]
        assert np.isfinite(oof).all()
        threshold = frontier(y,oof)['threshold']
        cal = LogisticRegression(C=1000).fit(log_odds(oof),y)
        assert cal.coef_[0,0]>0
        model = fit(x,y,columns)
        s = model.predict_proba(v[columns])[:,1]
        prob = cal.predict_proba(log_odds(s))[:,1]
        flags = s >= threshold
        youth = v._AGE80.le(44).to_numpy()
        result = dict(name=name, features=len(columns),
                      **summarize(np.array(totals(z,prob,flags,youth,y.mean()))),
                      **frontier(z,s))
        # The oracle validation threshold is diagnostic, not the locked operating threshold.
        result['locked_threshold'] = threshold
        rows.append(result)
        counts=[]
        for state in np.unique(gv):
            mask=gv==state
            a=np.array(totals(z[mask],prob[mask],flags[mask],youth[mask],y.mean()))
            counts.append(a)
            states.append(dict(name=name,state=state,**summarize(a)))
        a=np.array(counts)
        idx=np.random.default_rng(2025).integers(0,len(a),(5000,len(a)))
        draws=summarize(a[idx].sum(axis=1))
        write_json(OUT/f'{name}_intervals.json', {k:np.quantile(val,[.025,.975]).tolist() for k,val in draws.items()})
        folder=MODELS/name
        folder.mkdir(exist_ok=True)
        bundle={'model':model,'calibrator':cal,'columns':columns,'threshold':threshold}
        joblib.dump(bundle,folder/'bundle.joblib')
        reloaded=joblib.load(folder/'bundle.joblib')
        np.testing.assert_allclose(reloaded['model'].predict_proba(v[columns].iloc[:128])[:,1],s[:128],atol=1e-12)
        pd.DataFrame({'label':z,'score':s,'probability':prob,'flagged':flags}).to_csv(folder/'validation_predictions.csv',index=False)
        write_json(folder/'result.json',result)
        f,p=calibration_curve(z,prob,n_bins=10,strategy='quantile')
        ax.plot(p,f,marker='o',label=name)
        print(result,flush=True)
    ax.legend(); ax.set(xlabel='Calibrated probability',ylabel='Observed fraction',title='Validation calibration')
    fig.tight_layout(); fig.savefig(OUT/'calibration.png',dpi=150)
    pd.DataFrame(rows).to_csv(OUT/'comparison.csv',index=False)
    pd.DataFrame(states).to_csv(OUT/'by_state.csv',index=False)
    assert manifest['old_test_sha256']==sha256(ROOT/'reports/binary_v1/test_results.json')
    write_json(OUT/'verification.json',{'train_validation_jurisdictions_disjoint':True,
               'oof_complete':True,'reloaded_models_checked':len(rows),'original_test_hash_verified':True})


if __name__=='__main__':
    main()
