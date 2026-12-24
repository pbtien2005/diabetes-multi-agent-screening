"""Predict the assay-supported NHANES survey label with the frozen model."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('LOKY_MAX_CPU_COUNT','4')
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.special import logit


def predict(profile):
    folder=Path(__file__).resolve().parents[2]/'models/nhanes_benchmark'
    metadata=json.loads((folder/'metadata.json').read_text())
    if set(profile)!=set(metadata['required_inputs']):
        raise ValueError(f"Required fields: {metadata['required_inputs']}")
    x=pd.DataFrame([profile])[metadata['required_inputs']].apply(pd.to_numeric,errors='raise').astype(float)
    if x.LBXGLU.isna().any() or x.LBXGLU.le(0).any():
        raise ValueError('Measured fasting glucose in mg/dL is required for this model')
    if not x.RIDAGEYR.between(18,80).all() or not x.RIAGENDR.isin([1,2]).all():
        raise ValueError('Use adult age capped at 80, RIAGENDR 1 or 2')
    values=x.to_numpy()
    if np.isinf(values).any() or (values[np.isfinite(values)]<=0).any():
        raise ValueError('Measured values must be positive or null')
    b=joblib.load(folder/metadata['model']/'bundle.joblib')
    s=float(b['model'].predict_proba(x)[0,1])
    p=float(b['calibrator'].predict_proba([[logit(np.clip(s,1e-8,1-1e-8))]])[0,1])
    return dict(probability=p,threshold=metadata['calibrated_threshold'],flagged=s>=metadata['raw_threshold'],
                target=metadata['target'],model=metadata['model'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--input',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(predict(json.loads(args.input.read_text())),indent=2))
