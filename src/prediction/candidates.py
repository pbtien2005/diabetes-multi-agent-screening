"""The fixed clinical12 ML/DL search space, without any split or holdout access."""
from copy import deepcopy

from catboost import CatBoostClassifier
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
import torch
from torch import nn

from src.data.profile import CLINICAL12, CONTINUOUS, FEATURE_SCHEMA
from src.prediction.training import fit_hgb, validate_training_frame

CANDIDATES = [
    {"id":"lr_c0.1","family":"lr","C":.1},
    {"id":"lr_c1","family":"lr","C":1.},
    {"id":"hgb_l31","family":"hgb","leaves":31},
    {"id":"hgb_l63","family":"hgb","leaves":63},
    {"id":"catboost_d4","family":"catboost","depth":4},
    {"id":"catboost_d6","family":"catboost","depth":6},
    {"id":"mlp_64_32","family":"mlp","hidden":[64,32]},
    {"id":"mlp_128_64","family":"mlp","hidden":[128,64]},
]
NUMERIC = ["_AGE80","BMI","MENTHLTH"]
ENCODED = [name for name in CLINICAL12 if name not in NUMERIC]
CATBOOST_CATEGORICAL = [name for name in CLINICAL12 if name not in CONTINUOUS]


def preprocessor():
    numerical=Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),
                        ('scale',StandardScaler())])
    categorical=Pipeline([('impute',SimpleImputer(strategy='constant',fill_value=-1,keep_empty_features=True)),
        ('encode',OneHotEncoder(categories=[[-1,*FEATURE_SCHEMA[name]['choices']] for name in ENCODED],
                                handle_unknown='ignore',sparse_output=False))])
    return ColumnTransformer([('numeric',numerical,NUMERIC),('category',categorical,ENCODED)])


def catboost_frame(frame):
    result=frame[list(CLINICAL12)].copy()
    for name in CATBOOST_CATEGORICAL:
        result[name]=result[name].map(lambda value:'missing' if np.isnan(value) else str(int(value)))
    return result


class CandidateModel:
    """Portable inference interface accepted by the existing artifact registry."""
    def __init__(self,config,model,processor=None,history=None):
        self.config=deepcopy(config)
        self.columns=CLINICAL12
        self.model=model
        self.preprocessor=processor
        self.training_history=history or []

    def predict_proba(self,frame):
        data=frame[list(self.columns)].astype(float)
        if self.config['family']=='catboost':
            return self.model.predict_proba(catboost_frame(data))
        if self.config['family']!='mlp':
            return self.model.predict_proba(data)
        values=self.preprocessor.transform(data).astype(np.float32)
        self.model.eval()
        with torch.inference_mode():
            scores=np.concatenate([torch.sigmoid(self.model(batch)).flatten().numpy()
                                   for batch in torch.from_numpy(values).split(8192)])
        return np.column_stack([1-scores,scores])


def fit_candidate(config,frame,seed=2025,max_epochs=None):
    if config not in CANDIDATES:
        raise ValueError('candidate is outside the fixed search space')
    validate_training_frame(frame)
    data=frame[list(CLINICAL12)]
    labels=frame.target.to_numpy(dtype=np.int64)
    weights=compute_sample_weight('balanced',labels)*np.where(frame._AGE80.le(44)&frame.target.eq(1),1.5,1.)
    family=config['family']
    if family=='hgb':
        model=fit_hgb(frame,max_leaf_nodes=config['leaves'],seed=seed)
    elif family=='lr':
        model=Pipeline([('preprocess',preprocessor()),
                        ('classifier',LogisticRegression(C=config['C'],max_iter=500,random_state=seed))])
        model.fit(data,labels,classifier__sample_weight=weights)
    elif family=='catboost':
        model=CatBoostClassifier(iterations=400,depth=config['depth'],learning_rate=.05,loss_function='Logloss',
            random_seed=seed,thread_count=4,cat_features=CATBOOST_CATEGORICAL,
            allow_writing_files=False,verbose=False)
        model.fit(catboost_frame(data),labels,sample_weight=weights)
    else:
        epochs=50 if max_epochs is None else max_epochs
        if not isinstance(epochs,int) or not 1<=epochs<=50:
            raise ValueError('MLP epoch budget must be between 1 and 50')
        torch.set_num_threads(4)
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True)
        processor=preprocessor()
        values=processor.fit_transform(data).astype(np.float32)
        inputs=torch.from_numpy(values)
        targets=torch.from_numpy(labels.astype(np.float32))
        sample_weights=torch.from_numpy(np.asarray(weights,dtype=np.float32))
        hidden=config['hidden']
        network=nn.Sequential(nn.Linear(values.shape[1],hidden[0]),nn.ReLU(),nn.Dropout(.2),
                              nn.Linear(hidden[0],hidden[1]),nn.ReLU(),nn.Dropout(.2),nn.Linear(hidden[1],1))
        optimizer=torch.optim.AdamW(network.parameters(),lr=.001,weight_decay=1e-4)
        criterion=nn.BCEWithLogitsLoss(reduction='none')
        rng=np.random.default_rng(seed)
        history=[]
        # Fixed 50 epochs are part of the preregistered recipe. Neither the
        # inner evaluation fold nor outer labels select an early-stopping epoch.
        for epoch in range(epochs):
            network.train()
            total=0.
            for start in range(0,len(inputs),4096):
                # A single permutation per epoch keeps each row used once.
                if start==0:order=rng.permutation(len(inputs))
                indices=torch.from_numpy(order[start:start+4096])
                optimizer.zero_grad(set_to_none=True)
                loss=(criterion(network(inputs[indices]).flatten(),targets[indices])*sample_weights[indices]).mean()
                if not torch.isfinite(loss):raise RuntimeError('nonfinite MLP loss')
                loss.backward()
                nn.utils.clip_grad_norm_(network.parameters(),5.)
                optimizer.step()
                total+=float(loss.detach())*len(indices)
            history.append({'epoch':epoch+1,'loss':total/len(inputs)})
        network.eval()
        return CandidateModel(config,network,processor,history)
    return CandidateModel(config,model)
