"""Feature importance and retraining ablations on harmonized three-year BRFSS.

Run from the project root: python -m experiments.select_brfss_features
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('LOKY_MAX_CPU_COUNT','4')

import json
from pathlib import Path
import zipfile

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

from experiments.train_binary import ROOT, write_json, sha256
from experiments.audit_brfss_features import valid_mask
from experiments.benchmark_80_40 import frontier, totals, summarize

DATA=ROOT/'data/processed/brfss_multiyear'
OUT=ROOT/'reports/brfss_feature_selection'
MODELS=ROOT/'models/brfss_feature_selection'
SCHEMA=ROOT/'reports/brfss_feature_audit/common_schema.json'
REPEATS=5
GROUPS={'smoking':['SMOKE100','_SMOKER3'],
        'cardiovascular':['CVDINFR4','CVDCRHD4','CVDSTRK3'],
        'social':['EDUCA','INCOME3','EMPLOY1','MARITAL']}


def prepare_data(raw_columns, jurisdictions):
    DATA.mkdir(exist_ok=True)
    frames=[]
    for year in [2021,2023,2025]:
        cached=DATA/f'year_{year}.csv'
        if cached.exists():
            frames.append(pd.read_csv(cached))
            continue
        chunks=[]; offset=0
        path=next((ROOT/'data/raw').rglob(f'LLCP{year}XPT.zip'))
        with zipfile.ZipFile(path) as z:
            member=next(n for n in z.namelist() if n.strip().upper().endswith('.XPT'))
            with z.open(member) as source:
                with pd.read_sas(source,format='xport',chunksize=25000) as reader:
                    for chunk in reader:
                        chunk=chunk.copy()
                        chunk['source_row']=np.arange(offset+1,offset+len(chunk)+1)
                        offset+=len(chunk)
                        good=chunk.DIABETE4.isin([1,3,4])
                        if year!=2025:
                            good &= chunk._STATE.isin(jurisdictions['train'])
                        part=chunk.loc[good,raw_columns+['_STATE','source_row']].copy()
                        for col in raw_columns:
                            part[col]=part[col].where(valid_mask(part[col],col))
                        part['_BMI5']/=100
                        part=part.rename(columns={'_BMI5':'BMI'})
                        for col in ['PHYSHLTH','MENTHLTH']:
                            part[col]=part[col].replace(88,0)
                        part['target']=chunk.loc[good,'DIABETE4'].eq(1).astype(int)
                        part['survey_year']=year
                        part['split']='train'
                        if year==2025:
                            for name in ['validation','test']:
                                part.loc[part._STATE.isin(jurisdictions[name]),'split']=name
                        chunks.append(part)
        frame=pd.concat(chunks,ignore_index=True)
        frame.to_csv(cached,index=False)
        frames.append(frame)
        print('PREPARED',year,len(frame),flush=True)
    merged=pd.concat(frames,ignore_index=True)
    assert not merged.duplicated(['survey_year','source_row']).any()
    assert merged.groupby('_STATE').split.nunique().eq(1).all()
    sizes=merged.groupby(['survey_year','split']).target.agg(['count','sum'])
    sizes.to_csv(OUT/'data_counts.csv')
    for name in ['train','validation','test']:
        subset=merged.loc[merged.split.eq(name)].reset_index(drop=True)
        subset.to_csv(DATA/f'{name}.csv',index=False)
        if name!='train':
            assert subset.survey_year.eq(2025).all()
            original=pd.read_csv(ROOT/f'data/processed/{name}.csv')
            for col in original.columns.drop('diabetes_reported'):
                np.testing.assert_allclose(subset[col],original[col],equal_nan=True)
            np.testing.assert_array_equal(subset.target,original.diabetes_reported)
    return merged.loc[merged.split.eq('train')].reset_index(drop=True),merged.loc[merged.split.eq('validation')].reset_index(drop=True)


def fit(train, columns):
    continuous=['_AGE80','BMI','GENHLTH','PHYSHLTH','MENTHLTH']
    model=HistGradientBoostingClassifier(max_iter=200,max_leaf_nodes=63,learning_rate=.05,
             class_weight='balanced',early_stopping=False,random_state=2025,
             categorical_features=[c not in continuous for c in columns])
    weights=np.where(train._AGE80.le(44)&train.target.eq(1),1.5,1.)
    return model.fit(train[columns],train.target,sample_weight=weights)


def operating_metrics(val, score, threshold, prob, prior):
    return summarize(np.array(totals(val.target.to_numpy(),prob,score>=threshold,
                          val._AGE80.le(44).to_numpy(),prior)))


def train_candidate(name, columns, train, val):
    folder=MODELS/name; folder.mkdir(exist_ok=True)
    if (folder/'result.json').exists():
        return json.loads((folder/'result.json').read_text())
    print('FIT',name,len(columns),flush=True)
    oof=np.full(len(train),np.nan)
    for n,(fit_idx,hold) in enumerate(GroupKFold(3).split(train,groups=train._STATE)):
        assert not set(train._STATE.iloc[fit_idx])&set(train._STATE.iloc[hold])
        checkpoint=folder/f'oof_{n}.npz'
        if checkpoint.exists():
            with np.load(checkpoint) as z:
                np.testing.assert_array_equal(z['index'],hold)
                oof[hold]=z['score']
        else:
            model=fit(train.iloc[fit_idx],columns)
            oof[hold]=model.predict_proba(train.iloc[hold][columns])[:,1]
            np.savez(checkpoint,index=hold,score=oof[hold])
    assert np.isfinite(oof).all()
    y=train.target.to_numpy()
    threshold=frontier(y,oof)['threshold']
    calibrator=LogisticRegression(C=1000).fit(logit(np.clip(oof,1e-8,1-1e-8)).reshape(-1,1),y)
    assert calibrator.coef_[0,0]>0
    model=fit(train,columns)
    score=model.predict_proba(val[columns])[:,1]
    prob=calibrator.predict_proba(logit(np.clip(score,1e-8,1-1e-8)).reshape(-1,1))[:,1]
    result=dict(name=name,columns=columns,ap=average_precision_score(val.target,score),threshold=threshold,
                **operating_metrics(val,score,threshold,prob,y.mean()))
    pd.DataFrame({'label':val.target,'score':score,'probability':prob}).to_csv(folder/'validation_predictions.csv',index=False)
    bundle=dict(model=model,calibrator=calibrator,columns=columns,threshold=threshold)
    joblib.dump(bundle,folder/'bundle.joblib')
    np.testing.assert_allclose(joblib.load(folder/'bundle.joblib')['model'].predict_proba(val[columns].iloc[:128])[:,1],score[:128],atol=1e-12)
    write_json(folder/'result.json',result)
    print('DONE',name,'AP',result['ap'],'precision',result['precision'],'recall',result['recall'],flush=True)
    return result


def permutation(val, columns):
    model=joblib.load(MODELS/'full22/bundle.joblib')['model']
    y=val.target.to_numpy(); young=val._AGE80.le(44).to_numpy()
    scores=model.predict_proba(val[columns])[:,1]
    base=average_precision_score(y,scores)
    base_young=average_precision_score(y[young],scores[young])
    states=val._STATE.unique()
    indices=[np.flatnonzero(val._STATE.to_numpy()==state) for state in states]
    rows=[]
    targets={c:[c] for c in columns}; targets.update({'group_'+k:v for k,v in GROUPS.items()})
    for number,(name,cols) in enumerate(targets.items()):
        rng=np.random.default_rng(2025+number)
        print('PERMUTE',name,flush=True)
        for repeat in range(REPEATS):
            corrupted=val[columns].copy()
            for idx in indices:
                perm=rng.permutation(idx)
                corrupted.loc[idx,cols]=val.loc[perm,cols].to_numpy()
            shuffled=model.predict_proba(corrupted)[:,1]
            rows.append(dict(feature=name,repeat=repeat,scope='all',state=0,
                             ap_drop=base-average_precision_score(y,shuffled)))
            rows.append(dict(feature=name,repeat=repeat,scope='age18_44',state=0,
                             ap_drop=base_young-average_precision_score(y[young],shuffled[young])))
            for state,idx in zip(states,indices):
                rows.append(dict(feature=name,repeat=repeat,scope='state',state=int(state),
                     ap_drop=average_precision_score(y[idx],scores[idx])-average_precision_score(y[idx],shuffled[idx])))
    result=pd.DataFrame(rows)
    result.to_csv(OUT/'permutation_repeats.csv',index=False)
    summary=result.groupby(['feature','scope','state']).ap_drop.agg(['mean','std','min','max']).reset_index()
    summary.to_csv(OUT/'permutation_summary.csv',index=False)
    return summary


def main():
    OUT.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
    schema=json.loads(SCHEMA.read_text())
    raw_columns=schema['raw_features_common22']
    columns=['BMI' if c=='_BMI5' else c for c in raw_columns]
    original=json.loads((ROOT/'reports/brfss_2025_binary.json').read_text())
    manifest={'code_sha256':sha256(Path(__file__)),'schema_sha256':sha256(SCHEMA),
              'raw_hashes':{str(y):sha256(next((ROOT/'data/raw').rglob(f'LLCP{y}XPT.zip'))) for y in [2021,2023,2025]},
              'states':original['jurisdictions_by_split'],'permutation_repeats':REPEATS,
              'threshold_train_oof_recall':.8,'folds':3,'young_positive_weight':1.5,
              'selection_rule':'smallest subset with AP loss <=0.005, precision loss <=0.005, youth recall loss <=0.02 and recall>=0.8 on pooled validation and all-state minimum AP loss >=-0.01; otherwise full22',
              'test_role':'2025 previously examined benchmark; final metrics only after selection'}
    path=MODELS/'manifest.json'
    if path.exists():
        assert json.loads(path.read_text())==manifest,'Changed code/data; use a new versioned run'
    write_json(path,manifest)
    train,val=prepare_data(raw_columns,original['jurisdictions_by_split'])
    results=[train_candidate('full22',columns,train,val)]
    if (OUT/'permutation_summary.csv').exists():
        importance=pd.read_csv(OUT/'permutation_summary.csv')
    else:
        importance=permutation(val,columns)
    ranking=importance.loc[importance.scope.eq('all')&importance.feature.isin(columns)].sort_values('mean',ascending=False)
    ranking.to_csv(OUT/'ranking.csv',index=False)
    candidates={'drop_'+name:[c for c in columns if c not in members] for name,members in GROUPS.items()}
    for k in [10,15,20]:
        candidates[f'top{k}']=ranking.feature.iloc[:k].tolist()
    for name,subset in candidates.items():
        results.append(train_candidate(name,subset,train,val))
    baseline=results[0]
    state_results=[]
    for r in results:
        saved=pd.read_csv(MODELS/r['name']/'validation_predictions.csv')
        for state in val._STATE.unique():
            mask=val._STATE.eq(state).to_numpy()
            state_results.append(dict(name=r['name'],state=state,ap=average_precision_score(val.target[mask],saved.score[mask])))
    st=pd.DataFrame(state_results)
    passing=[]
    for r in results[1:]:
        own=st.loc[st.name.eq(r['name'])].set_index('state').ap
        ref=st.loc[st.name.eq('full22')].set_index('state').ap
        if (r['ap']>=baseline['ap']-.005 and r['precision']>=baseline['precision']-.005
            and r['young_recall']>=baseline['young_recall']-.02 and r['recall']>=.8
            and (own-ref).min()>=-.01):
            passing.append(r)
    selected=min(passing,key=lambda r:(len(r['columns']),-r['ap'])) if passing else baseline
    write_json(OUT/'ablation_results.json',results)
    st.to_csv(OUT/'ablation_by_state.csv',index=False)
    write_json(MODELS/'selected.json',selected)
    print('SELECTED',selected['name'],selected['columns'],flush=True)


if __name__=='__main__':
    main()
