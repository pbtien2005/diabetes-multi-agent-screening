import joblib
import numpy as np
import pandas as pd
import pytest

from src.data.profile import CLINICAL12
from src.prediction.candidates import CANDIDATES, fit_candidate


def frame(seed=42,n=256):
    rng=np.random.default_rng(seed)
    data=pd.DataFrame({
        '_AGE80':rng.integers(18,81,n),'BMI':rng.uniform(18,42,n),
        'SEXVAR':rng.integers(1,3,n),'GENHLTH':rng.integers(1,6,n),
        'BPHIGH6':rng.integers(1,5,n),'TOLDHI3':rng.integers(1,3,n),
        'CHCKDNY2':rng.integers(1,3,n),'CHECKUP1':rng.integers(1,5,n),
        'EXERANY2':rng.integers(1,3,n),'CVDINFR4':rng.integers(1,3,n),
        'DIFFWALK':rng.integers(1,3,n),'MENTHLTH':rng.integers(0,31,n),
        'survey_year':2025,'_STATE':1})
    data['target']=data.BMI.gt(30).astype(int)
    data.loc[0,'TOLDHI3']=np.nan
    data.loc[1,'MENTHLTH']=np.nan
    return data


def test_search_space_is_the_eight_approved_health_only_candidates():
    assert len(CANDIDATES)==8
    assert {c['family'] for c in CANDIDATES}=={'lr','hgb','catboost','mlp'}
    assert len({c['id'] for c in CANDIDATES})==8


@pytest.mark.parametrize('config',CANDIDATES,ids=lambda c:c['id'])
def test_each_family_learns_a_signal_ignores_metadata_and_roundtrips(config,tmp_path):
    train=frame();held=frame(seed=43,n=128)
    model=fit_candidate(config,train)
    probabilities=model.predict_proba(held)
    assert probabilities.shape==(128,2) and np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1),1)
    assert probabilities[held.target.eq(1),1].mean()>probabilities[held.target.eq(0),1].mean()
    altered=held.copy()
    altered['target']=1-altered.target;altered['_STATE']=99;altered['INCOME3']=altered.target
    np.testing.assert_array_equal(model.predict_proba(altered),probabilities)
    path=tmp_path/'candidate.joblib';joblib.dump(model,path)
    np.testing.assert_allclose(joblib.load(path).predict_proba(held),probabilities,atol=1e-7)
    assert tuple(model.columns)==CLINICAL12
    profile={name:held.iloc[0][name] for name in CLINICAL12}
    profile['TOLDHI3']=None;profile['CHCKDNY2']=None
    json_input=pd.DataFrame([profile])
    np.testing.assert_allclose(model.predict_proba(json_input),model.predict_proba(json_input.astype(float)))
    if config['family']=='mlp':
        assert len(model.training_history)==50
        assert model.training_history[-1]['loss']<model.training_history[0]['loss']


def test_mlp_seed_is_reproducible_and_training_does_not_mutate_input():
    config=next(c for c in CANDIDATES if c['family']=='mlp')
    data=frame();before=data.copy(deep=True)
    first=fit_candidate(config,data,max_epochs=3)
    second=fit_candidate(config,data,max_epochs=3)
    pd.testing.assert_frame_equal(data,before)
    np.testing.assert_array_equal(first.predict_proba(data),second.predict_proba(data))


def test_invalid_codes_or_unknown_model_are_rejected():
    data=frame();data.loc[0,'MENTHLTH']=88
    with pytest.raises(ValueError):fit_candidate(CANDIDATES[0],data)
    with pytest.raises(ValueError):fit_candidate({'id':'unknown','family':'arbitrary'},frame())


def test_release_gate_checks_independent_mlp_weights_against_prediction_bundle(tmp_path,monkeypatch):
    import json
    import torch

    from experiments import run_clinical_study
    from experiments.activate_clinical_model import REQUIRED_FAMILIES, verify_selected_release
    from src.prediction.registry import file_hash
    from sklearn.linear_model import LogisticRegression
    from src.prediction.study import write_json

    run_id='nested_v1'
    models=tmp_path/'models/clinical12'/run_id
    reports=tmp_path/'reports'/f'clinical12_{run_id}'
    reports.mkdir(parents=True)
    monkeypatch.setattr(run_clinical_study,'MODEL_DIR',models)
    data=frame()
    signature={'data':'synthetic fixture'}
    artifacts={}
    for role,config in [('selected',CANDIDATES[0]),('deep_learning',CANDIDATES[6])]:
        model=fit_candidate(config,data,max_epochs=3)
        calibrator=LogisticRegression().fit(np.array([[-2.],[-.2],[.2],[2.]]),[0,1,0,1])
        bundle={'model':model,'calibrator':calibrator,
                'columns':list(CLINICAL12),'threshold':.5,'config':config}
        artifacts[role]=run_clinical_study.export_bundle(role,bundle,signature,data)
    write_json(models/'registry.json',{'model_id':artifacts['selected']['model_id'],
                                       'artifact_directory':'selected'})
    selection=reports/'final_selection.json'
    write_json(selection,{'artifacts':artifacts,'external_holdouts_read':False,'calibration_years':[2025],
        'inner_selection':[{'config':config,'precision':1.-i*.01,'ap':.6}
                           for i,config in enumerate(CANDIDATES)]})
    write_json(reports/'evaluation.json',{'run_id':run_id,'selection_sha256':file_hash(selection),
        'selected_artifacts':artifacts,'outer':dict.fromkeys(REQUIRED_FAMILIES,{}),
        'reused_benchmarks':{'validation':{},'test':{}}})
    write_json(reports/'outer_folds.json',[{'outer_fold':i,'held_states':[i+1],
        'fit_states':[7],'calibration_years':[2025]} for i in range(5)])
    predictions=reports/'outer_predictions.csv'
    predictions.write_text('synthetic fixture\n',encoding='utf-8')
    write_json(reports/'status.json',{'status':'selection_complete','external_holdouts_read':False,
        'source_signature':signature,'outer_predictions_sha256':file_hash(predictions)})

    assert verify_selected_release(tmp_path,run_id)['artifact_directory']=='nested_v1/selected'

    deep=models/'deep_learning'
    weights_path=deep/'weights.pt'
    weights=torch.load(weights_path,weights_only=True)
    first=next(iter(weights))
    weights[first]=weights[first]+1
    torch.save(weights,weights_path)
    manifest_path=deep/'manifest.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest['additional_artifact_hashes']['weights.pt']=file_hash(weights_path)
    write_json(manifest_path,manifest)
    with pytest.raises(ValueError,match='weights differ'):
        verify_selected_release(tmp_path,run_id)
