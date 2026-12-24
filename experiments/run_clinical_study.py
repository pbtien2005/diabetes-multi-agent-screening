"""Fixed nested5x3 clinical12 study. Selection never reads validation or test.

Results/artifacts are versioned separately from the currently deployed HGB12.
Run subsequent descriptive holdout analysis only after selection is frozen.
"""
import os
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ.setdefault(name,'4')

from datetime import datetime, timezone
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import re
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import logit

from src.data.profile import CLINICAL12, CLINICAL12_VERSION as SCHEMA_VERSION, FEATURE_SCHEMA
from src.prediction.registry import ClinicalPredictor, file_hash
from src.prediction.study import NestedClinicalStudy, write_json

ROOT=Path(__file__).resolve().parents[1]
MODEL_DIR=ROOT/'models/clinical12/nested_v1'
REPORT_DIR=ROOT/'reports/clinical12_nested_v1'


def export_bundle(role,bundle,source_signature,data):
    directory=MODEL_DIR/role
    directory.mkdir(parents=True,exist_ok=True)
    contents={key:bundle[key] for key in ['model','calibrator','columns','threshold']}
    temporary=directory/'bundle.tmp'
    joblib.dump(contents,temporary)
    temporary.replace(directory/'bundle.joblib')
    model_id='clinical12_'+MODEL_DIR.name+'_'+role
    config=bundle['config']
    manifest={'schema_version':SCHEMA_VERSION,'model_id':model_id,'model_version':MODEL_DIR.name,
              'family':config['family'],'features':list(CLINICAL12),'threshold':bundle['threshold'],
              'bundle_sha256':file_hash(directory/'bundle.joblib'),
              'target':'self_reported_diabetes_diagnosis','status':'research_only',
              'negative_label_includes_prediabetes':True,'calibration':'sigmoid_train_oof2025',
              'feature_schema':FEATURE_SCHEMA,'candidate':config,'source_signature':source_signature,
              'selection':'full-train inner geographic3fold OOF2025; precision@recall>=0.8/AP/simplicity',
              'intended_use':'BRFSS research demonstration; not externally validated in Vietnam.'}
    extras={}
    if config['family']=='mlp':
        torch.save(bundle['model'].model.state_dict(),directory/'weights.pt')
        joblib.dump(bundle['model'].preprocessor,directory/'preprocessor.joblib')
        write_json(directory/'training_history.json',bundle['model'].training_history)
        extras={name:file_hash(directory/name) for name in
                ['weights.pt','preprocessor.joblib','training_history.json']}
        manifest['input_dimension']=bundle['model'].model[0].in_features
    manifest['additional_artifact_hashes']=extras
    write_json(directory/'manifest.json',manifest)
    predictor=ClinicalPredictor(directory)
    ready=data._AGE80.notna()&data.BMI.notna()&data[list(CLINICAL12)].notna().sum(axis=1).ge(10)
    sample=data.loc[ready,list(CLINICAL12)].head(32)
    expected=bundle['model'].predict_proba(sample)[:,1]
    probabilities=bundle['calibrator'].predict_proba(logit(np.clip(expected,1e-8,1-1e-8)).reshape(-1,1))[:,1]
    for i,(_,row) in enumerate(sample.iterrows()):
        profile=row.astype(object).where(row.notna(),None).to_dict()
        actual=predictor.predict(profile)
        tolerance=1e-6 if config['family']=='mlp' else 1e-12
        np.testing.assert_allclose(actual.model_score,expected[i],atol=tolerance,rtol=tolerance)
        np.testing.assert_allclose(actual.calibrated_score,probabilities[i],atol=tolerance,rtol=tolerance)
    write_json(directory/'verification.json',{'roundtrip_profiles':len(sample),
        'features':list(CLINICAL12),'source_signature':source_signature,'status':'passed'})
    return {'model_id':model_id,'artifact_directory':role,'candidate':config,
            'threshold':bundle['threshold'],'bundle_sha256':manifest['bundle_sha256']}


def main():
    global MODEL_DIR,REPORT_DIR
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-id',default='nested_v1',help='new versioned ID when data/code/environment changes')
    args=parser.parse_args()
    if not re.fullmatch(r'nested_v[1-9][0-9]*',args.run_id):
        parser.error('run-id must have the form nested_v1, nested_v2, ...')
    MODEL_DIR=ROOT/'models/clinical12'/args.run_id
    REPORT_DIR=ROOT/'reports'/('clinical12_'+args.run_id)
    start=perf_counter()
    MODEL_DIR.mkdir(parents=True,exist_ok=True)
    REPORT_DIR.mkdir(parents=True,exist_ok=True)
    sources=[Path(__file__),*[ROOT/path for path in ['src/data/profile.py','src/data/protocol.py',
        'src/prediction/training.py','src/prediction/candidates.py','src/prediction/study.py']]]
    source_signature={'code_hashes':{str(p.relative_to(ROOT)):file_hash(p) for p in sources},
        'run_id':args.run_id,'train_sha256':file_hash(ROOT/'data/processed/brfss_multiyear/train.csv'),
        'python':platform.python_version(),'versions':{name:importlib.metadata.version(name) for name in
          ['numpy','pandas','scikit-learn','torch','catboost','joblib']},
        'external_holdouts_read':False}
    signature_path=MODEL_DIR/'source_signature.json'
    if signature_path.exists() and json.loads(signature_path.read_text(encoding='utf-8'))!=source_signature:
        raise RuntimeError('versioned study source/data changed; do not overwrite completed folds')
    write_json(signature_path,source_signature)
    status_path=REPORT_DIR/'status.json'
    if status_path.exists() and json.loads(status_path.read_text(encoding='utf-8')).get('status')=='selection_complete':
        ClinicalPredictor(MODEL_DIR/'selected')
        ClinicalPredictor(MODEL_DIR/'deep_learning')
        print('ALREADY_COMPLETE: nested selection artifacts verified; external holdouts remain separate.',flush=True)
        return
    write_json(status_path,{'status':'running','phase':'nested_outer','started_at':datetime.now(timezone.utc).isoformat(),
                            'external_holdouts_read':False})
    data=pd.read_csv(ROOT/'data/processed/brfss_multiyear/train.csv')
    assert data.split.eq('train').all()
    study=NestedClinicalStudy(MODEL_DIR,source_signature)
    outer=study.run_outer(data)
    target=REPORT_DIR/'outer_predictions.csv'
    temporary=REPORT_DIR/'outer_predictions.tmp'
    outer['predictions'].to_csv(temporary,index=False)
    temporary.replace(target)
    write_json(REPORT_DIR/'outer_folds.json',outer['folds'])
    write_json(status_path,{'status':'running','phase':'full_train_selection',
                            'outer_predictions_sha256':file_hash(target),'external_holdouts_read':False})
    final=study.fit_final(data)
    selection={role:export_bundle(role,final[role],source_signature,data)
               for role in ['selected','deep_learning']}
    write_json(MODEL_DIR/'registry.json',{'schema_version':1,
        'model_id':selection['selected']['model_id'],'artifact_directory':'selected'})
    write_json(REPORT_DIR/'final_selection.json',{'artifacts':selection,
        'calibration_rows':final['calibration_rows'],'calibration_years':final['calibration_years'],
        'inner_selection':final['inner_selection'],'external_holdouts_read':False,
        'deployment_registry_updated':False})
    write_json(status_path,{'status':'selection_complete','seconds_this_invocation':perf_counter()-start,
        'finished_at':datetime.now(timezone.utc).isoformat(),
        'outer_predictions_sha256':file_hash(target),'source_signature':source_signature,
        'external_holdouts_read':False,'deployment_registry_updated':False})
    print('NESTED_SELECTION_COMPLETE',json.dumps(selection),flush=True)


if __name__=='__main__':main()
