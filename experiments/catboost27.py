"""Train CatBoost on the audited 27 fields, with geographic train OOF scores."""
from experiments.compare_models import ROOT, load_data
from experiments.expand_features import EXTRA, SETS
from experiments.benchmark_80_40 import frontier, totals, summarize, log_odds
from experiments.train_binary import write_json, sha256
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.calibration import calibration_curve
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import json

OUT = ROOT/'reports/catboost27'
MODELS = ROOT/'models/catboost27'
COLS = SETS['history27']
NUMERIC = ['_AGE80','BMI','GENHLTH','SLEPTIM1','PHYSHLTH','MENTHLTH','_FRUTSU1','_VEGESU1']
CATEGORICAL = [c for c in COLS if c not in NUMERIC]


def data():
    x, v = load_data()
    raw = pd.read_csv(ROOT/'outputs/dataset_view_20261105/brfss_2025_full.csv',usecols=['_STATE','DIABETE4']+EXTRA)
    raw = raw.loc[raw.DIABETE4.isin([1,3,4])].reset_index(drop=True)
    splits=pd.read_csv(ROOT/'data/processed/brfss_2025_binary.csv',usecols=['split','diabetes_reported'])
    np.testing.assert_array_equal(raw.DIABETE4.eq(1), splits.diabetes_reported)
    for name in ['_SMOKER3','_RFDRHV9','EMPLOY1','MARITAL']:
        raw[name]=raw[name].mask(raw[name].eq(9))
    raw.INCOME3=raw.INCOME3.mask(raw.INCOME3.isin([77,99]))
    for name in ['CHCKDNY2','CHECKUP1','MEDCOST1','BPMEDS1']:
        raw[name]=raw[name].mask(raw[name].isin([7,9]))
    raw[['_FRUTSU1','_VEGESU1']]/=100
    for frame,name in [(x,'train'),(v,'validation')]:
        frame[EXTRA]=raw.loc[splits.split.eq(name),EXTRA].reset_index(drop=True)
    gt=raw.loc[splits.split.eq('train'),'_STATE'].to_numpy()
    gv=raw.loc[splits.split.eq('validation'),'_STATE'].to_numpy()
    assert not set(gt)&set(gv)
    return x,v,gt,gv


def prepare(x):
    x=x[COLS].copy()
    for c in CATEGORICAL:
        x[c]=x[c].map(lambda value:'missing' if pd.isna(value) else str(int(value)))
    return x


def fit(x,y,w):
    model=CatBoostClassifier(iterations=500,depth=6,learning_rate=.05,random_seed=2025,
             thread_count=4,auto_class_weights='Balanced',cat_features=CATEGORICAL,
             allow_writing_files=False,verbose=False)
    return model.fit(x,y,sample_weight=w)


def main():
    OUT.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
    inputs=[ROOT/'data/processed/train.csv',ROOT/'data/processed/validation.csv',
            ROOT/'outputs/dataset_view_20261105/brfss_2025_full.csv']
    manifest={'code_sha256':sha256(Path(__file__)),'input_hashes':{p.name:sha256(p) for p in inputs},
              'old_test_sha256':sha256(ROOT/'reports/binary_v1/test_results.json'),
              'features':COLS,'folds':5,'iterations':500,'depth':6,'learning_rate':.05,'seed':2025,'young_weight':1.5}
    if (MODELS/'manifest.json').exists():
        assert json.loads((MODELS/'manifest.json').read_text())==manifest
    write_json(MODELS/'manifest.json',manifest)
    x,v,gt,gv=data()
    y=x.diabetes_reported.to_numpy(); z=v.diabetes_reported.to_numpy()
    weights=np.where((y==1)&x._AGE80.le(44),1.5,1.)
    xt=prepare(x); xv=prepare(v)
    oof=np.full(len(y),np.nan)
    for number,(train,hold) in enumerate(GroupKFold(5).split(x,y,gt)):
        assert not set(gt[train])&set(gt[hold])
        path=MODELS/f'fold_{number}.npz'
        if path.exists():
            with np.load(path) as loaded:
                np.testing.assert_array_equal(hold,loaded['index'])
                oof[hold]=loaded['score']
        else:
            print('TRAIN fold',number,flush=True)
            m=fit(xt.iloc[train],y[train],weights[train])
            oof[hold]=m.predict_proba(xt.iloc[hold])[:,1]
            np.savez(path,index=hold,score=oof[hold])
    assert np.isfinite(oof).all()
    threshold=frontier(y,oof)['threshold']
    cal=LogisticRegression(C=1000).fit(log_odds(oof),y)
    assert cal.coef_[0,0]>0
    model_path=MODELS/'model.cbm'
    if model_path.exists():
        model=CatBoostClassifier(); model.load_model(str(model_path))
    else:
        print('TRAIN full',flush=True)
        model=fit(xt,y,weights); model.save_model(str(model_path))
    s=model.predict_proba(xv)[:,1]
    prob=cal.predict_proba(log_odds(s))[:,1]
    flags=s>=threshold; young=v._AGE80.le(44).to_numpy()
    result={**summarize(np.array(totals(z,prob,flags,young,y.mean()))),
            'locked_threshold':threshold,'diagnostic_frontier':frontier(z,s)}
    counts=[]; rows=[]
    for state in np.unique(gv):
        mask=gv==state
        a=np.array(totals(z[mask],prob[mask],flags[mask],young[mask],y.mean()))
        counts.append(a); rows.append(dict(state=state,**summarize(a)))
    a=np.array(counts); idx=np.random.default_rng(2025).integers(0,len(a),(5000,len(a)))
    intervals={k:np.quantile(values,[.025,.975]).tolist() for k,values in summarize(a[idx].sum(axis=1)).items()}
    write_json(OUT/'result.json',result); write_json(OUT/'intervals.json',intervals)
    pd.DataFrame(rows).to_csv(OUT/'by_state.csv',index=False)
    pd.DataFrame({'label':z,'score':s,'probability':prob,'flagged':flags}).to_csv(OUT/'predictions.csv',index=False)
    joblib.dump(cal,MODELS/'calibrator.joblib')
    reload=CatBoostClassifier(); reload.load_model(str(model_path))
    np.testing.assert_allclose(reload.predict_proba(xv.iloc[:128])[:,1],s[:128],atol=1e-12)
    np.testing.assert_allclose(joblib.load(MODELS/'calibrator.joblib').predict_proba(log_odds(s[:128]))[:,1],prob[:128])
    assert manifest['old_test_sha256']==sha256(ROOT/'reports/binary_v1/test_results.json')
    f,p=calibration_curve(z,prob,n_bins=10,strategy='quantile')
    fig,ax=plt.subplots(); ax.plot([0,1],[0,1],'--'); ax.plot(p,f,'o-')
    ax.set(xlabel='Mean predicted probability',ylabel='Observed fraction',title='CatBoost 27 | validation calibration')
    fig.tight_layout(); fig.savefig(OUT/'calibration.png',dpi=150)
    write_json(OUT/'verification.json',{'geographic_folds_disjoint':True,'oof_complete':True,
                                      'model_calibrator_roundtrip':True,'original_test_hash_matches':True})
    print(result,flush=True)


if __name__=='__main__':
    main()
