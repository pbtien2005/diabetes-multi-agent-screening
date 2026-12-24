"""Development-only BRFSS diagnostics; never fit or select using the old test.

Run with: python -m experiments.diagnose_brfss_pipeline
All size comparisons share the existing development validation jurisdictions.
Validation-optimized thresholds are diagnostics, not deployment thresholds.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit

from experiments.select_brfss_features import fit
from experiments.train_binary import sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/brfss_multiyear"
OUT = ROOT / "reports/brfss_pipeline_diagnostic"
MODELS = ROOT / "models/brfss_feature_selection"
SEED = 2025


def ranking_metrics(y, score):
    p, r, t = precision_recall_curve(y, score)
    i = max(np.flatnonzero(r[:-1] >= .8), key=lambda j: (p[j], r[j]))
    return {
        "ap": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "diagnostic_precision_at_recall80": float(p[i]),
        "diagnostic_recall": float(r[i]),
        "diagnostic_threshold": float(t[i]),
    }


def fixed_metrics(y, score, threshold, reference_prevalence=.15):
    tn, fp, fn, tp = confusion_matrix(y, score >= threshold, labels=[0, 1]).ravel()
    tpr = tp / (tp + fn)
    fpr = fp / (fp + tn)
    q = reference_prevalence
    return {
        "precision": float(tp / (tp + fp)),
        "recall": float(tpr),
        "fpr": float(fpr),
        "precision_standardized_to_15pct_prevalence": float(q * tpr / (q * tpr + (1-q) * fpr)),
        "confusion": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def sample_stratified(frame, n):
    # Keep year/state/label representation for each training-size comparison.
    # The strata have enough observations for these n.
    strata = frame[["survey_year", "_STATE", "target"]].astype(int).astype(str).agg("_".join, axis=1)
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=n, random_state=SEED)
    indices, _ = next(splitter.split(np.zeros(len(frame)), strata))
    return frame.iloc[indices].reset_index(drop=True)


def main():
    OUT.mkdir(exist_ok=True)
    train = pd.read_csv(DATA / "train.csv")
    val = pd.read_csv(DATA / "validation.csv")
    test_meta = pd.read_csv(DATA / "test.csv", usecols=["_STATE", "survey_year", "source_row", "target", "split", "_AGE80", "BMI"])
    frames = {"train": train, "validation": val, "known_test_metadata": test_meta}
    full_bundle = joblib.load(MODELS / "full22/bundle.joblib")
    cols = full_bundle["columns"]
    selected = joblib.load(MODELS / "top15/bundle.joblib")
    expected_manifest = json.loads((MODELS / "manifest.json").read_text())
    data_hashes = {name:sha256(DATA / f"{name}.csv") for name in ["train","validation","test"]}
    model_hashes = {name:sha256(MODELS / name / "bundle.joblib") for name in ["full22","top15"]}
    run_manifest = {
        "script_sha256":sha256(Path(__file__)), "data_hashes":data_hashes,
        "model_hashes":model_hashes, "seed":SEED,
        "control_method":"Fixed full22 HGB settings; stratified year/state/label subsampling; development validation only.",
    }
    manifest_path = OUT / "run_manifest.json"
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == run_manifest, "Inputs or diagnostic changed; use a new versioned output directory."
    elif (OUT / "verification.json").exists():
        # Verify inputs when adopting results from the initial diagnostic run.
        assert json.loads((OUT / "verification.json").read_text())["data_hashes"] == data_hashes
    write_json(manifest_path,run_manifest)
    states = {k: set(v._STATE) for k, v in frames.items()}
    metadata_names = {"target", "split", "source_row", "survey_year", "_STATE", "DIABETE4", "PREDIAB2"}
    assert not metadata_names.intersection(cols)
    assert all(set(frame.target.unique()) <= {0, 1} for frame in frames.values())
    assert all(not states[a].intersection(states[b]) for a,b in [("train","validation"),("train","known_test_metadata"),("validation","known_test_metadata")])
    assert len(train) == 818419 and len(val) == 49950 and len(test_meta) == 50387
    assert not pd.concat([f[["survey_year", "source_row"]] for f in frames.values()]).duplicated().any()
    for name in ["train", "validation"]:
        frame = frames[name]
        assert frame.split.eq(name).all()
        assert np.isfinite(frame[cols].to_numpy()[~frame[cols].isna().to_numpy()]).all()
    assert val.survey_year.eq(2025).all() and test_meta.survey_year.eq(2025).all()

    summary = []
    for name, frame in frames.items():
        summary.append({"split":name, "rows":len(frame), "positive":int(frame.target.sum()),
                        "prevalence":float(frame.target.mean()), "states":len(states[name]),
                        "young_rows":int(frame._AGE80.le(44).sum()),
                        "young_positive":int(frame.loc[frame._AGE80.le(44),"target"].sum()),
                        "mean_age":float(frame._AGE80.mean()), "mean_bmi":float(frame.BMI.mean())})
    pd.DataFrame(summary).to_csv(OUT / "split_summary.csv", index=False)
    pd.concat([frame.assign(audit_split=name) for name,frame in frames.items()]).groupby(
        ["audit_split","survey_year","_STATE"]).target.agg(["count","sum","mean"]).to_csv(OUT / "state_year_counts.csv")
    pd.concat([frame[cols].isna().mean().rename(name) for name,frame in [("train",train),("validation",val)]],axis=1).to_csv(OUT / "missingness.csv")

    gaps = []
    for name,bundle in [("full22",full_bundle),("top15",selected)]:
        for split,frame in [("train",train),("validation",val)]:
            score=bundle["model"].predict_proba(frame[bundle["columns"]])[:,1]
            gaps.append({"model":name,"split":split,"rows":len(frame),
                         **ranking_metrics(frame.target,score),
                         **fixed_metrics(frame.target,score,bundle["threshold"])})
            print("GAP", name, split, gaps[-1]["ap"], gaps[-1]["precision"], gaps[-1]["recall"], flush=True)
    write_json(OUT / "train_validation_metrics.json", gaps)

    # Reproduce metrics at the already selected threshold from saved test scores.
    # No alternative test model, threshold, or feature set is evaluated here.
    saved_test=pd.read_csv(ROOT / "reports/brfss_feature_selection/selected_test_predictions.csv")
    print("SAVED_TEST_COLUMNS",saved_test.columns.tolist(),flush=True)
    saved_val=pd.read_csv(MODELS / "top15/validation_predictions.csv")
    label_col = "label" if "label" in saved_test else "target"
    if "score" in saved_test and label_col in saved_test:
        np.testing.assert_array_equal(saved_test[label_col], test_meta.target)
        write_json(OUT / "known_test_prevalence_diagnostic.json", {
            "validation":fixed_metrics(saved_val.label,saved_val.score,selected["threshold"]),
            "known_test":fixed_metrics(saved_test[label_col],saved_test.score,selected["threshold"]),
            "role":"Describes existing selected test results only; no test tuning."})

    one=train.loc[train.survey_year.eq(2025)].reset_index(drop=True)
    runs=[("2025_50k",one,50000),("2025_125k",one,125000),
          ("2025_all",one,len(one)),("mixed_same_size_as_2025",train,len(one)),
          ("mixed_all",train,len(train))]
    controls=[]
    for name,source,n in runs:
        path=OUT / f"control_{name}.json"
        if path.exists():
            cached = json.loads(path.read_text())
            assert cached["name"] == name and cached["rows"] == n and cached["features"] == len(cols) and cached["seed"] == SEED
            controls.append(cached)
            continue
        sample=source if n==len(source) else sample_stratified(source,n)
        started=time.monotonic()
        print("FIT_CONTROL",name,n,flush=True)
        model=full_bundle["model"] if name=="mixed_all" else fit(sample,cols)
        train_score=model.predict_proba(sample[cols])[:,1]
        val_score=model.predict_proba(val[cols])[:,1]
        row={"name":name,"rows":n,"features":len(cols),"seed":SEED,
             "train_prevalence":float(sample.target.mean()),
             "years":{str(int(k)):int(v) for k,v in sample.survey_year.value_counts().items()},
             "train":ranking_metrics(sample.target,train_score),
             "validation":ranking_metrics(val.target,val_score),
             "seconds":time.monotonic()-started}
        write_json(path,row)
        controls.append(row)
        print("CONTROL_DONE",name,json.dumps(row["validation"]),flush=True)
    write_json(OUT / "controls.json",controls)
    pd.DataFrame([{"name":r["name"],"rows":r["rows"],"train_ap":r["train"]["ap"],
                   "validation_ap":r["validation"]["ap"],
                   "validation_roc_auc":r["validation"]["roc_auc"],
                   "diagnostic_precision_at_recall80":r["validation"]["diagnostic_precision_at_recall80"]}
                  for r in controls]).to_csv(OUT / "control_comparison.csv",index=False)
    assert model_hashes == {name:sha256(MODELS / name / "bundle.joblib") for name in model_hashes}
    write_json(OUT / "verification.json", {
        "source_script_sha256":sha256(Path(__file__)),
        "data_hashes":data_hashes,
        "existing_model_hashes":model_hashes,
        "source_manifest":expected_manifest,
        "metadata_excluded_from_features":True,
        "source_keys_unique":True,"split_states_disjoint":True,
        "validation_role":"Repeatedly used development validation; not an independent confirmation.",
        "test_role":"Known test metadata and existing selected-model predictions only; no test selection.",
        "control_limits":"One seed, one held-out geographic validation; no inference of a population-level ceiling.",
        "controls_complete":len(controls),"existing_model_files_modified":False,
    })
    print("DIAGNOSTIC_COMPLETE",OUT,flush=True)


if __name__ == "__main__":
    main()
