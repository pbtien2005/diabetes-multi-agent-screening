"""Temporal benchmark on NHANES, with a disclosed questionnaire/HbA1c target."""
from experiments.train_binary import ROOT, write_json, sha256
from experiments.benchmark_80_40 import log_odds, totals, summarize
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.metrics import precision_recall_curve, average_precision_score, roc_auc_score
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt

OUT=ROOT/'reports/nhanes_benchmark'
MODEL=ROOT/'models/nhanes_benchmark'
BASE=['RIDAGEYR','RIAGENDR','BMXBMI','BMXWAIST','SBP','DBP','LBXTC','LBDHDD']


def cohort(path):
    d=pd.read_csv(path)
    valid=(d.RIDAGEYR.ge(18)&d.RIDEXPRG.ne(1)&d.LBXGH.notna()&d.LBXGLU.notna()
           &d.WTSAF2YR.gt(0)&d.DIQ010.isin([1,2,3]))
    d=d.loc[valid].copy().reset_index(drop=True)
    d['target']=(d.DIQ010.eq(1)|d.LBXGH.ge(6.5)).astype(int)
    d['SBP']=d[['BPXOSY1','BPXOSY2','BPXOSY3']].mean(axis=1)
    d['DBP']=d[['BPXODI1','BPXODI2','BPXODI3']].mean(axis=1)
    d['group']=d.SDMVSTRA.astype(int).astype(str)+'_'+d.SDMVPSU.astype(int).astype(str)
    return d


def threshold85(y,s):
    p,r,t=precision_recall_curve(y,s)
    i=max(np.flatnonzero(r[:-1]>=.85),key=lambda j:(p[j],r[j]))
    return t[i]


def estimator(kind):
    if kind=='lr':
        return make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),
                             LogisticRegression(max_iter=1000,C=1.))
    return HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,learning_rate=.05,
                                         early_stopping=False,random_state=2025)


def score(y,s,t,prob,young,prior):
    return {**summarize(np.array(totals(y,prob,s>=t,young,prior))),
            'ap':average_precision_score(y,s),'roc_auc':roc_auc_score(y,s)}


def main():
    OUT.mkdir(exist_ok=True); MODEL.mkdir(exist_ok=True)
    older=cohort(ROOT/'data/raw/nhanes_2017_2020/joined_for_audit.csv')
    newer=cohort(ROOT/'data/raw/nhanes_2021_2023/joined_for_audit.csv')
    assert not set(older.SEQN)&set(newer.SEQN)
    ti,vi=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=2025).split(older,groups=older.group))
    train=older.iloc[ti].reset_index(drop=True); val=older.iloc[vi].reset_index(drop=True)
    assert not set(train.group)&set(val.group)
    y=train.target.to_numpy(); z=val.target.to_numpy()
    write_json(OUT/'protocol.json',{'target':'DIQ010=1 OR LBXGH>=6.5, among adults with both assays and valid DIQ010',
        'excluded_inputs':['LBXGH','DIQ010','DIQ050','DIQ070','SEQN','survey weights'],
        'training_threshold_recall':.85,'threshold_reason':'fixed safety margin before validation/test results',
        'development_cycle':'2017-March2020','temporal_test_cycle':'2021-2023',
        'seed':2025,'train_rows':len(train),'validation_rows':len(val),'temporal_test_rows':len(newer),
        'pregnancy':'Exclude reported pregnancy; missing pregnancy retained',
        'sampling':'fasting-weight-positive participants, unweighted predictive metrics',
        'new_target_and_inputs':'Different cohort and assay-supported target from BRFSS benchmark'})
    results=[]
    for kind,glucose in [('hgb',False),('hgb',True),('lr',True)]:
        name=kind+('_glucose' if glucose else '_no_glucose')
        print('TRAIN',name,flush=True)
        columns=BASE+(['LBXGLU'] if glucose else [])
        oof=np.full(len(y),np.nan)
        for fit,hold in GroupKFold(5).split(train,y,train.group):
            assert not set(train.group.iloc[fit])&set(train.group.iloc[hold])
            m=estimator(kind).fit(train.iloc[fit][columns],y[fit])
            oof[hold]=m.predict_proba(train.iloc[hold][columns])[:,1]
        assert np.isfinite(oof).all()
        t=threshold85(y,oof)
        cal=LogisticRegression(C=1000).fit(log_odds(oof),y)
        assert cal.coef_[0,0]>0
        m=estimator(kind).fit(train[columns],y)
        s=m.predict_proba(val[columns])[:,1]; prob=cal.predict_proba(log_odds(s))[:,1]
        result=dict(name=name,threshold=t,columns=columns,
                    **score(z,s,t,prob,val.RIDAGEYR.le(44).to_numpy(),y.mean()))
        folder=MODEL/name; folder.mkdir(exist_ok=True)
        joblib.dump(dict(model=m,calibrator=cal,columns=columns,threshold=t),folder/'bundle.joblib')
        write_json(folder/'validation.json',result)
        results.append(result); print(result,flush=True)
    # Freeze selection using older-cycle validation only.
    feasible=[r for r in results if r['recall']>=.8]
    winner=max(feasible or results,key=lambda r:(r['precision'],r['ap']))
    write_json(MODEL/'selected.json',winner)
    write_json(OUT/'validation.json',results)
    bundle=joblib.load(MODEL/winner['name']/'bundle.joblib')
    s=bundle['model'].predict_proba(newer[bundle['columns']])[:,1]
    prob=bundle['calibrator'].predict_proba(log_odds(s))[:,1]
    yt=newer.target.to_numpy(); young=newer.RIDAGEYR.le(44).to_numpy()
    final=dict(model=winner['name'],rows=len(newer),positive=int(yt.sum()),
               threshold=bundle['threshold'],**score(yt,s,bundle['threshold'],prob,young,y.mean()))
    pd.DataFrame({'SEQN':newer.SEQN,'label':yt,'probability':prob,'score':s}).to_csv(OUT/'temporal_predictions.csv',index=False)
    a=[]; rows=[]
    for group in newer.group.unique():
        mask=newer.group.eq(group).to_numpy()
        counts=np.array(totals(yt[mask],prob[mask],s[mask]>=bundle['threshold'],young[mask],y.mean()))
        a.append(counts)
    a=np.array(a); idx=np.random.default_rng(2025).integers(0,len(a),(5000,len(a)))
    draws=summarize(a[idx].sum(axis=1))
    write_json(OUT/'temporal_intervals.json',{k:np.quantile(v,[.025,.975]).tolist() for k,v in draws.items()})
    final['joint_80_40_passed']=bool(final['recall']>=.8 and final['precision']>=.4)
    write_json(OUT/'temporal_test.json',final)
    f,p=calibration_curve(yt,prob,n_bins=10,strategy='quantile')
    fig,ax=plt.subplots(); ax.plot([0,1],[0,1],'--'); ax.plot(p,f,'o-')
    ax.set(xlabel='Predicted probability',ylabel='Observed fraction',title='NHANES 2021-2023 temporal test')
    fig.tight_layout(); fig.savefig(OUT/'temporal_calibration.png',dpi=150)
    print('TEMPORAL TEST',final,flush=True)


if __name__=='__main__':
    main()
