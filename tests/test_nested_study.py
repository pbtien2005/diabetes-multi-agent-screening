from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.profile import CLINICAL12
from src.data.protocol import geographic_folds
from src.prediction.candidates import CANDIDATES
from src.prediction.study import NestedClinicalStudy, select_winner


def dataset():
    rows=[]
    for state in range(1,13):
        for year in [2021,2023,2025]:
            for person in range(12):
                bmi=20+person*1.5
                rows.append({'_STATE':state,'survey_year':year,'source_row':len(rows),
                    '_AGE80':30+person*3,'BMI':bmi,'SEXVAR':1,'GENHLTH':3,'BPHIGH6':3,
                    'TOLDHI3':2,'CHCKDNY2':2,'CHECKUP1':1,'EXERANY2':1,'CVDINFR4':2,
                    'DIFFWALK':2,'MENTHLTH':0,'target':int(bmi>28),'split':'train'})
    return pd.DataFrame(rows)


class Model:
    training_history=[]
    def predict_proba(self,frame):
        assert tuple(frame.columns)==CLINICAL12,'held labels or geographic metadata reached inference'
        score=np.clip((frame.BMI.to_numpy()-18)/25,.01,.99)
        return np.column_stack([1-score,score])


def test_outer_states_are_excluded_from_all_fit_years_and_calibration_uses_2025(tmp_path):
    data=dataset();outer=list(geographic_folds(data,n_splits=5));calls=[]
    def trainer(config,fit,seed):
        context=fit.attrs['study_context']
        fold=int(context.split('_')[0].replace('outer',''))
        held_states=set(data.iloc[outer[fold][1]]._STATE)
        assert not set(fit._STATE)&held_states
        calls.append(context)
        return Model()
    study=NestedClinicalStudy(tmp_path,source_signature='unit_stub_only',fit_fn=trainer)
    result=study.run_outer(data)
    predictions=result['predictions']
    assert len(predictions)==int(data.survey_year.eq(2025).sum())*5 # four families + selection procedure
    assert predictions.survey_year.eq(2025).all()
    assert set(predictions.family)=={'lr','hgb','catboost','mlp','selection_procedure'}
    assert predictions.groupby(['dataset_row','family']).size().eq(1).all()
    assert predictions.probability.between(0,1).all()
    assert (predictions.flagged==(predictions.raw_score>=predictions.threshold)).all()
    assert len(calls)==5*(3*8+4)
    assert all(fold['calibration_years']==[2025] for fold in result['folds'])
    assert all(not set(fold['fit_states'])&set(fold['held_states']) for fold in result['folds'])


def test_resume_checks_hashes_and_never_refits_completed_fold_scores(tmp_path):
    data=dataset();calls=[]
    def trainer(config,fit,seed):calls.append(config['id']);return Model()
    study=NestedClinicalStudy(tmp_path,source_signature='unit_stub_only',fit_fn=trainer)
    first=study.run_outer(data)
    count=len(calls)
    second=study.run_outer(data)
    assert len(calls)==count
    pd.testing.assert_frame_equal(first['predictions'],second['predictions'])
    # The same path must not silently reuse scores after labels or code change.
    altered=data.copy();altered.loc[0,'target']=1-altered.loc[0,'target']
    with pytest.raises(RuntimeError):study.run_outer(altered)
    changed=NestedClinicalStudy(tmp_path,source_signature='changed_code',fit_fn=trainer)
    with pytest.raises(RuntimeError):changed.run_outer(data)


def test_final_fit_returns_selected_model_and_required_mlp_without_external_holdouts(tmp_path):
    data=dataset();calls=[]
    def trainer(config,fit,seed):
        assert fit.split.eq('train').all()
        calls.append((config['id'],len(fit)))
        return Model()
    study=NestedClinicalStudy(tmp_path,source_signature='unit_stub_only',fit_fn=trainer)
    result=study.fit_final(data)
    assert result['selected']['config']['family']=='lr' # all stub scores tied, simplicity wins
    assert result['deep_learning']['config']['family']=='mlp'
    assert len([count for _,count in calls if count==len(data)])==2
    assert result['calibration_rows']==int(data.survey_year.eq(2025).sum())
    assert result['calibration_years']==[2025]


def test_winner_order_is_precision_then_ap_then_preregistered_simplicity():
    def row(config,precision,ap):return {'config':config,'precision':precision,'ap':ap}
    assert select_winner([row(CANDIDATES[0],.4,.5),row(CANDIDATES[-1],.41,.2)])['config']==CANDIDATES[-1]
    assert select_winner([row(CANDIDATES[0],.4,.5),row(CANDIDATES[-1],.4,.6)])['config']==CANDIDATES[-1]
    assert select_winner([row(CANDIDATES[-1],.4,.5),row(CANDIDATES[0],.4,.5)])['config']==CANDIDATES[0]


def test_mlp_champion_is_fitted_once_and_still_delivered_in_both_roles(tmp_path):
    data=dataset();full_fits=[]
    class Inverse(Model):
        def predict_proba(self,frame):return super().predict_proba(frame)[:,::-1]
    def trainer(config,fit,seed):
        if len(fit)==len(data):full_fits.append(config['id'])
        return Model() if config['family']=='mlp' else Inverse()
    result=NestedClinicalStudy(tmp_path,'unit_stub_only',fit_fn=trainer).fit_final(data)
    assert result['selected']['config']==result['deep_learning']['config']
    assert len(full_fits)==1


def test_corrupt_checkpoint_and_external_holdouts_are_rejected(tmp_path):
    study=NestedClinicalStudy(tmp_path,'unit_stub_only',fit_fn=lambda config,fit,seed:Model())
    data=dataset();study.run_outer(data)
    path=next((tmp_path/'folds').rglob('scores.npz'))
    path.write_bytes(b'corrupted')
    with pytest.raises(RuntimeError):study.run_outer(data)
    data['split']='validation'
    with pytest.raises(ValueError):study.fit_final(data)
