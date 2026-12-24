"""Train the initial 12-field demo model; this is not the nested-CV result.

Calibration and threshold use geographically out-of-fold 2025 training scores.
Only training jurisdictions from all three years are used for fitting. Existing
validation is a development reference; no test is read by this command.
"""
import os

for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ.setdefault(key, "4")

import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score

from src.data.profile import CLINICAL12, CLINICAL12_VERSION as SCHEMA_VERSION, FEATURE_SCHEMA
from src.data.protocol import geographic_folds, select_threshold
from src.prediction.registry import ClinicalPredictor, file_hash
from src.prediction.training import fit_hgb, validate_training_frame

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/brfss_multiyear"
MODELS = ROOT / "models/clinical12"
ARTIFACT = MODELS / "hgb_v1"
OUT = ROOT / "reports/clinical12_bootstrap"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def measure(y, raw, probability, threshold, prior):
    tn, fp, fn, tp = confusion_matrix(y, raw >= threshold, labels=[0, 1]).ravel()
    return {
        "rows": len(y), "positive": int(np.sum(y)),
        "ap": float(average_precision_score(y, raw)), "roc_auc": float(roc_auc_score(y, raw)),
        "recall": float(tp / (tp + fn)), "precision": float(tp / (tp + fp)) if tp + fp else 0.,
        "brier": float(brier_score_loss(y, probability)),
        "constant_brier": float(np.mean((y-prior)**2)),
        "confusion": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def main():
    ARTIFACT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), ROOT/"src/data/profile.py", ROOT/"src/data/protocol.py",
               ROOT/"src/prediction/training.py"]
    run = {
        "schema_version": SCHEMA_VERSION, "features": list(CLINICAL12), "seed": 2025,
        "code_hashes": {str(p.relative_to(ROOT)): file_hash(p) for p in sources},
        "data_hashes": {name:file_hash(DATA/f"{name}.csv") for name in ["train","validation"]},
        "versions": {name:importlib.metadata.version(name) for name in ["numpy","pandas","scikit-learn","joblib"]},
        "python":platform.python_version(), "folds":3, "calibration_year":2025,
        "min_oof_recall":.8, "positive_young_weight":1.5,
        "role":"Provisional vertical-slice model; nested model-family selection is pending.",
    }
    run_path = ARTIFACT / "training_manifest.json"
    if run_path.exists() and json.loads(run_path.read_text(encoding="utf-8")) != run:
        raise RuntimeError("Existing run has changed inputs or code. Use a new versioned artifact directory.")
    write_json(run_path, run)
    if (ARTIFACT/"manifest.json").exists():
        loaded = ClinicalPredictor(ARTIFACT)
        print("ALREADY_TRAINED",loaded.manifest.model_id,flush=True)
        return
    start=time.monotonic()
    train=pd.read_csv(DATA/"train.csv")
    val=pd.read_csv(DATA/"validation.csv")
    validate_training_frame(train); validate_training_frame(val)
    assert not set(train._STATE).intersection(val._STATE)
    assert train.split.eq("train").all() and val.split.eq("validation").all()
    current=train.survey_year.eq(2025).to_numpy()
    oof=np.full(len(train),np.nan)
    fold_audit=[]
    for i,(fit_idx,hold_idx) in enumerate(geographic_folds(train,n_splits=3)):
        checkpoint=ARTIFACT/f"oof_{i}.npz"
        assert not set(train._STATE.iloc[fit_idx]).intersection(train._STATE.iloc[hold_idx])
        if checkpoint.exists():
            with np.load(checkpoint) as saved:
                np.testing.assert_array_equal(saved["index"],hold_idx)
                oof[hold_idx]=saved["score"]
        else:
            print("FIT_OOF",i,"train",len(fit_idx),"2025_holdout",len(hold_idx),flush=True)
            model=fit_hgb(train.iloc[fit_idx])
            oof[hold_idx]=model.predict_proba(train.iloc[hold_idx][list(CLINICAL12)])[:,1]
            np.savez(checkpoint,index=hold_idx,score=oof[hold_idx])
        fold_audit.append({"fold":i,"train_rows":len(fit_idx),"holdout_rows":len(hold_idx),
                           "train_states":sorted(train._STATE.iloc[fit_idx].astype(int).unique().tolist()),
                           "holdout_states":sorted(train._STATE.iloc[hold_idx].astype(int).unique().tolist()),
                           "holdout_years":sorted(train.survey_year.iloc[hold_idx].astype(int).unique().tolist())})
    assert np.isfinite(oof[current]).all() and np.isnan(oof[~current]).all()
    labels=train.target.to_numpy()[current]
    threshold=select_threshold(labels,oof[current])
    calibrator=LogisticRegression(C=1000,max_iter=300,random_state=2025).fit(
        logit(np.clip(oof[current],1e-8,1-1e-8)).reshape(-1,1),labels)
    assert calibrator.coef_[0,0] > 0
    print("FIT_FULL",len(train),"threshold",threshold,flush=True)
    model=fit_hgb(train)
    bundle={"model":model,"calibrator":calibrator,"columns":list(CLINICAL12),"threshold":threshold}
    joblib.dump(bundle,ARTIFACT/"bundle.joblib")
    scores=model.predict_proba(val[list(CLINICAL12)])[:,1]
    probabilities=calibrator.predict_proba(logit(np.clip(scores,1e-8,1-1e-8)).reshape(-1,1))[:,1]
    target=val.target.to_numpy()
    ready=val._AGE80.notna() & val.BMI.notna() & val[list(CLINICAL12)].notna().sum(axis=1).ge(10)
    young=val._AGE80.le(44).to_numpy()
    prior=float(labels.mean())
    report={"role":"Known development validation; model and threshold were learned from train only.",
            "all_records":measure(target,scores,probabilities,threshold,prior),
            "demo_supported_records":measure(target[ready],scores[ready],probabilities[ready],threshold,prior),
            "demo_coverage":float(ready.mean()),
            "age18_44":measure(target[young],scores[young],probabilities[young],threshold,prior),
            "threshold":threshold,"train_rows":len(train),"oof2025_rows":int(current.sum()),
            "folds":fold_audit,"seconds":time.monotonic()-start}
    pd.DataFrame({"label":target,"score":scores,"probability":probabilities,
                  "flagged":scores>=threshold,"demo_supported":ready,"state":val._STATE,
                  "age18_44":young}).to_csv(OUT/"validation_predictions.csv",index=False)
    write_json(OUT/"validation.json",report)
    manifest={"schema_version":SCHEMA_VERSION,"model_id":"clinical12_hgb_v1","model_version":"1",
              "family":"hgb","features":list(CLINICAL12),"threshold":threshold,
              "bundle_sha256":file_hash(ARTIFACT/"bundle.joblib"),
              "target":"self_reported_diabetes_diagnosis","status":"provisional",
              "negative_label_includes_prediabetes":True,"calibration":"sigmoid_train_oof2025",
              "feature_schema":FEATURE_SCHEMA,"validation":report["all_records"],
              "intended_use":"Vietnamese-language BRFSS research demonstration; not externally validated in Vietnam."}
    write_json(ARTIFACT/"manifest.json",manifest)
    predictor=ClinicalPredictor(ARTIFACT)
    indices=np.flatnonzero(ready.to_numpy())[:32]
    for index in indices:
        profile=val.iloc[index][list(CLINICAL12)].astype(object).where(val.iloc[index][list(CLINICAL12)].notna(),None).to_dict()
        result=predictor.predict(profile)
        np.testing.assert_allclose(result.model_score,scores[index],atol=1e-12)
        np.testing.assert_allclose(result.calibrated_score,probabilities[index],atol=1e-12)
    write_json(MODELS/"registry.json",{"schema_version":1,"model_id":manifest["model_id"],"artifact_directory":"hgb_v1"})
    write_json(OUT/"verification.json",{"roundtrip_profiles":len(indices),"clinical_features":12,
               "bundle_sha256":manifest["bundle_sha256"],"calibration_uses_2025_train_only":True,
               "test_read":False,"fold_states_disjoint":True,"status":"provisional"})
    print("CLINICAL12_READY",json.dumps(report["all_records"]),"coverage",report["demo_coverage"],flush=True)


if __name__=="__main__":
    main()
