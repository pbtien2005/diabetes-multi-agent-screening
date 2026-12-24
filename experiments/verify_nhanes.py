"""Verify the frozen NHANES model and export reproducible model input splits."""
from experiments.nhanes_benchmark import ROOT, OUT, MODEL, BASE, cohort
from experiments.benchmark_80_40 import log_odds, totals, summarize
from experiments.train_binary import sha256, write_json
from sklearn.model_selection import GroupShuffleSplit
import joblib
import numpy as np
import pandas as pd
import json


def main():
    selected=json.loads((MODEL/'selected.json').read_text())
    b=joblib.load(MODEL/selected['name']/'bundle.joblib')
    assert b['columns']==BASE+['LBXGLU']
    assert not set(b['columns'])&{'LBXGH','DIQ010','DIQ050','DIQ070','SEQN'}
    old=cohort(ROOT/'data/raw/nhanes_2017_2020/joined_for_audit.csv')
    new=cohort(ROOT/'data/raw/nhanes_2021_2023/joined_for_audit.csv')
    ti,vi=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=2025).split(old,groups=old.group))
    frames={'train':old.iloc[ti],'validation':old.iloc[vi],'test':new}
    assert not set(frames['train'].group)&set(frames['validation'].group)
    assert not set(old.SEQN)&set(new.SEQN)
    out=ROOT/'data/processed/nhanes'
    out.mkdir(exist_ok=True)
    for name,d in frames.items():
        cols=b['columns']+['target']
        d[cols].to_csv(out/f'{name}.csv',index=False)
        pd.testing.assert_frame_equal(pd.read_csv(out/f'{name}.csv'),d[cols].reset_index(drop=True),check_dtype=False)
    y=new.target.to_numpy()
    np.testing.assert_array_equal(y,(new.DIQ010.eq(1)|new.LBXGH.ge(6.5)).astype(int))
    scores=b['model'].predict_proba(new[b['columns']])[:,1]
    probs=b['calibrator'].predict_proba(log_odds(scores))[:,1]
    saved=pd.read_csv(OUT/'temporal_predictions.csv',float_precision='round_trip')
    np.testing.assert_array_equal(saved.SEQN,new.SEQN)
    np.testing.assert_allclose(scores,saved.score,atol=1e-12)
    np.testing.assert_allclose(probs,saved.probability,atol=1e-12)
    cutoff=b['calibrator'].predict_proba(log_odds([b['threshold']]))[0,1]
    np.testing.assert_array_equal(scores>=b['threshold'],probs>=cutoff)
    write_json(OUT/'example_profile.json',json.loads(new[b['columns']].iloc[0].to_json()))
    result=json.loads((OUT/'temporal_test.json').read_text())
    calc=summarize(np.array(totals(y,probs,scores>=b['threshold'],new.RIDAGEYR.le(44).to_numpy(),frames['train'].target.mean())))
    np.testing.assert_allclose([calc[k] for k in calc],[result[k] for k in calc],atol=1e-12)
    write_json(MODEL/'metadata.json',{'target':'DIQ010=1 or HbA1c>=6.5, assay-supported survey target',
            'required_inputs':b['columns'],'units':{'LBXGLU':'mg/dL fasting','LBXTC':'mg/dL','LBDHDD':'mg/dL',
            'SBP':'mmHg','DBP':'mmHg','BMXBMI':'kg/m²','BMXWAIST':'cm'},
            'raw_threshold':b['threshold'],'calibrated_threshold':cutoff,'model':selected['name'],
            'cohort':'Adults with positive fasting sampling weight, both assays, valid DIQ010; reported pregnancy excluded',
            'bundle_sha256':sha256(MODEL/selected['name']/'bundle.joblib')})
    write_json(OUT/'verification.json',{'target_mapping_verified':True,'temporal_person_ids_disjoint':True,
            'development_psu_disjoint':True,'saved_prediction_roundtrip':True,'processed_csv_roundtrip':True,
            'test_young_positive':int(new.loc[new.RIDAGEYR.le(44),'target'].sum()),
            'temporal_psu_count':int(new.group.nunique()),
            'bundle_sha256':sha256(MODEL/selected['name']/'bundle.joblib')})
    print(result)


if __name__=='__main__':
    main()
