"""Nested geographic model selection; this module never opens external holdouts."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from src.data.profile import CLINICAL12
from src.data.protocol import geographic_folds, select_threshold
from src.prediction.candidates import CANDIDATES, fit_candidate
from src.prediction.registry import file_hash
from src.prediction.training import validate_training_frame


def write_json(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def select_winner(results):
    if not results:raise ValueError('no model-selection results')
    return max(results,key=lambda row:(row['precision'],row['ap'],-CANDIDATES.index(row['config'])))


def operating_summary(config,labels,scores):
    threshold=select_threshold(labels,scores,min_recall=.8)
    flagged=scores>=threshold
    return {'config':deepcopy(config),'threshold':threshold,
            'precision':float(labels[flagged].mean()),'recall':float(flagged[labels==1].mean()),
            'ap':float(average_precision_score(labels,scores))}


def calibrate(labels,scores):
    return LogisticRegression(C=1000,max_iter=300,random_state=2025).fit(
        logit(np.clip(scores,1e-8,1-1e-8)).reshape(-1,1),labels)


class NestedClinicalStudy:
    def __init__(self,output_dir,source_signature,fit_fn=fit_candidate,seed=2025):
        self.output_dir=Path(output_dir)
        self.source_signature=source_signature
        self.fit_fn=fit_fn
        self.seed=seed
        self.recipe_hash=None

    def prepare(self,data):
        validate_training_frame(data)
        if not {'_STATE','survey_year','source_row','split'}<=set(data.columns):
            raise ValueError('study requires geographic/year/source/split metadata')
        if not data.split.eq('train').all():
            raise ValueError('external holdouts cannot enter model selection')
        if data[['survey_year','source_row']].duplicated().any():
            raise ValueError('duplicate source rows')
        columns=[*CLINICAL12,'target','_STATE','survey_year','source_row','split']
        fingerprint=hashlib.sha256(pd.util.hash_pandas_object(data[columns],index=False).to_numpy().tobytes()).hexdigest()
        manifest={'source_signature':self.source_signature,'dataframe_sha256':fingerprint,
                  'seed':self.seed,'candidates':CANDIDATES,'features':list(CLINICAL12),
                  'outer_folds':5,'inner_folds':3,'calibration_year':2025,
                  'selection':'precision at recall>=0.8; AP; fixed simplicity order',
                  'positive_young_weight':1.5,'mlp_epochs':50,'holdout_access':'train_only'}
        path=self.output_dir/'study_manifest.json'
        if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=manifest:
            raise RuntimeError('study inputs/code changed; use a new versioned output directory')
        write_json(path,manifest)
        self.recipe_hash=digest(manifest)
        frame=data.reset_index(drop=True).copy()
        frame['_dataset_row']=np.arange(len(frame))
        return frame

    def score(self,config,fit,hold,context):
        folder=self.output_dir/'folds'/context/config['id']
        metadata={'recipe_sha256':self.recipe_hash,'config':config,
                  'fit_rows_sha256':hashlib.sha256(fit._dataset_row.to_numpy().tobytes()).hexdigest(),
                  'hold_rows_sha256':hashlib.sha256(hold._dataset_row.to_numpy().tobytes()).hexdigest()}
        score_path=folder/'scores.npz'
        meta_path=folder/'completed.json'
        if meta_path.exists():
            saved=json.loads(meta_path.read_text(encoding='utf-8'))
            if saved['inputs']!=metadata or not score_path.exists() or file_hash(score_path)!=saved['scores_sha256']:
                raise RuntimeError('fold checkpoint mismatch')
            with np.load(score_path,allow_pickle=False) as archive:
                if not np.array_equal(archive['row_id'],hold._dataset_row.to_numpy()):
                    raise RuntimeError('fold row ordering changed')
                scores=archive['score']
        else:
            folder.mkdir(parents=True,exist_ok=True)
            print('FIT',context,config['id'],'rows',len(fit),'hold2025',len(hold),flush=True)
            tick=perf_counter()
            train=fit.copy(deep=False)
            train.attrs['study_context']=context
            model=self.fit_fn(config,train,seed=self.seed)
            probabilities=np.asarray(model.predict_proba(hold[list(CLINICAL12)]))
            if probabilities.shape!=(len(hold),2) or not np.allclose(probabilities.sum(axis=1),1,atol=1e-5):
                raise ValueError('candidate returned invalid probability dimensions')
            scores=probabilities[:,1]
            temporary=score_path.with_suffix('.tmp')
            with temporary.open('wb') as output:
                np.savez_compressed(output,row_id=hold._dataset_row.to_numpy(),score=scores)
            temporary.replace(score_path)
            write_json(meta_path,{'inputs':metadata,'scores_sha256':file_hash(score_path),
                                 'seconds':perf_counter()-tick,'train_rows':len(fit),'hold_rows':len(hold),
                                 'history':getattr(model,'training_history',[])})
            print('DONE',context,config['id'],'seconds',round(perf_counter()-tick,2),flush=True)
        if scores.shape!=(len(hold),) or not np.isfinite(scores).all() or not ((scores>=0)&(scores<=1)).all():
            raise ValueError('candidate scores are invalid')
        return scores

    def oof(self,frame,context):
        outputs={config['id']:np.full(len(frame),np.nan) for config in CANDIDATES}
        for fold,(fit_idx,hold_idx) in enumerate(geographic_folds(frame,n_splits=3)):
            fit,hold=frame.iloc[fit_idx],frame.iloc[hold_idx]
            assert not set(fit._STATE)&set(hold._STATE)
            assert hold.survey_year.eq(2025).all()
            for config in CANDIDATES:
                outputs[config['id']][hold_idx]=self.score(config,fit,hold,f'{context}_inner{fold}')
        current=frame.survey_year.eq(2025).to_numpy()
        for scores in outputs.values():
            if not np.isfinite(scores[current]).all() or not np.isnan(scores[~current]).all():
                raise ValueError('OOF coverage must be exactly the 2025 training rows')
        labels=frame.target.to_numpy()[current]
        summaries=[operating_summary(config,labels,outputs[config['id']][current]) for config in CANDIDATES]
        return outputs,summaries,current

    def run_outer(self,data):
        frame=self.prepare(data)
        predictions=[]
        audits=[]
        for outer,(fit_idx,hold_idx) in enumerate(geographic_folds(frame,n_splits=5)):
            fit=frame.iloc[fit_idx].reset_index(drop=True)
            hold=frame.iloc[hold_idx].reset_index(drop=True)
            outputs,summaries,current=self.oof(fit,f'outer{outer}')
            winner=select_winner(summaries)
            labels=fit.target.to_numpy()[current]
            family_predictions={}
            chosen={}
            for family in ['lr','hgb','catboost','mlp']:
                best=select_winner([s for s in summaries if s['config']['family']==family])
                config=best['config']
                chosen[family]=config['id']
                calibration=calibrate(labels,outputs[config['id']][current])
                scores=self.score(config,fit,hold,f'outer{outer}_final_{family}')
                probability=calibration.predict_proba(logit(np.clip(scores,1e-8,1-1e-8)).reshape(-1,1))[:,1]
                rows=pd.DataFrame({'dataset_row':hold._dataset_row,'source_row':hold.source_row,
                    'survey_year':hold.survey_year,'state':hold._STATE,'age':hold._AGE80,
                    'demo_supported':hold._AGE80.notna()&hold.BMI.notna()&hold[list(CLINICAL12)].notna().sum(axis=1).ge(10),
                    'label':hold.target,'raw_score':scores,'probability':probability,
                    'threshold':best['threshold'],'flagged':scores>=best['threshold'],
                    'constant_probability':float(labels.mean()),'outer_fold':outer,'family':family,
                    'config_id':config['id']})
                predictions.append(rows)
                family_predictions[family]=rows
            selected=family_predictions[winner['config']['family']].copy()
            assert selected.config_id.eq(winner['config']['id']).all()
            selected['family']='selection_procedure'
            predictions.append(selected)
            audit={'outer_fold':outer,'fit_states':sorted(fit._STATE.astype(int).unique().tolist()),
                   'held_states':sorted(hold._STATE.astype(int).unique().tolist()),
                   'fit_rows':len(fit),'held2025_rows':len(hold),'calibration_rows':int(current.sum()),
                   'calibration_years':sorted(fit.loc[current,'survey_year'].unique().astype(int).tolist()),
                   'winner':winner,'best_per_family':chosen,'inner_selection':summaries}
            assert not set(audit['fit_states'])&set(audit['held_states'])
            audits.append(audit)
            write_json(self.output_dir/f'outer{outer}_audit.json',audit)
            print('OUTER_COMPLETE',outer,'selected',winner['config']['id'],flush=True)
        result=pd.concat(predictions,ignore_index=True)
        return {'predictions':result,'folds':audits}

    def fit_final(self,data):
        frame=self.prepare(data)
        outputs,summaries,current=self.oof(frame,'final')
        winner=select_winner(summaries)
        deep=select_winner([s for s in summaries if s['config']['family']=='mlp'])
        labels=frame.target.to_numpy()[current]
        bundles={}
        for role,best in [('selected',winner),('deep_learning',deep)]:
            config=best['config']
            if role=='deep_learning' and config==winner['config']:
                bundles[role]={**bundles['selected'],'seconds':0.,'reused_final_fit':True}
                continue
            tick=perf_counter()
            print('FIT_FINAL',role,config['id'],'rows',len(frame),flush=True)
            fit=frame.copy(deep=False)
            fit.attrs['study_context']='final_'+role
            model=self.fit_fn(config,fit,seed=self.seed)
            bundles[role]={'config':config,'model':model,'threshold':best['threshold'],
                           'calibrator':calibrate(labels,outputs[config['id']][current]),
                           'columns':list(CLINICAL12),'seconds':perf_counter()-tick,
                           'oof_score':outputs[config['id']][current]}
        return {**bundles,'calibration_rows':int(current.sum()),'calibration_years':[2025],
                'inner_selection':summaries,'oof_row_ids':frame.loc[current,'_dataset_row'].to_numpy()}
