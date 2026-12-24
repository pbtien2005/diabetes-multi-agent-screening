"""Pilot on BRFSS 2025: out-of-state classification of reported diagnosis."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")

from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "outputs/dataset_view_20261105/brfss_2025_full.csv"
FEATURES = ["_AGE80", "_BMI5", "SEXVAR", "GENHLTH", "BPHIGH6", "TOLDHI3",
            "EXERANY2", "SMOKE100", "CVDINFR4", "CVDCRHD4", "CVDSTRK3"]
df = pd.read_csv(CSV, usecols=FEATURES + ["DIABETE4", "PREDIAB2", "_STATE"])
d, p = df.DIABETE4, df.PREDIAB2
# Exclude jurisdictions where the optional question was rarely administered.
asked = df.loc[d.eq(3)].groupby("_STATE").PREDIAB2.apply(lambda col: col.notna().mean())
labels = pd.Series(np.select([d.eq(3) & p.eq(3), d.eq(4) | (d.eq(3) & p.eq(1)), d.eq(1)],
                             [0, 1, 2], default=-1), index=df.index)
eligible = df._STATE.isin(asked[asked >= 0.90].index) & labels.ge(0)
y = labels[eligible].to_numpy()
groups = df.loc[eligible, "_STATE"].to_numpy()
x = df.loc[eligible, FEATURES].copy()
x["_BMI5"] /= 100
for name in FEATURES[2:]:
    x[name] = x[name].mask(x[name].isin([7, 9]))

result = {"rows": len(y), "class_counts": np.bincount(y).tolist(),
          "jurisdictions": np.unique(groups).astype(int).tolist(), "features": FEATURES,
          "coverage_threshold": 0.90, "survey_weighted": False, "folds": []}
predictions = {name: np.empty_like(y) for name in ["majority", "plain", "balanced"]}
for train, test in GroupKFold(n_splits=5).split(x, y, groups):
    assert not set(groups[train]) & set(groups[test])
    result["folds"].append(np.unique(groups[test]).astype(int).tolist())
    predictions["majority"][test] = np.bincount(y[train]).argmax()
    for name in ["plain", "balanced"]:
        model = HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=15, learning_rate=0.08, early_stopping=False,
            categorical_features=[f in FEATURES[2:] and f != "GENHLTH" for f in FEATURES],
            class_weight="balanced" if name == "balanced" else None, random_state=2025)
        model.fit(x.iloc[train], y[train])
        predictions[name][test] = model.predict(x.iloc[test])
for name, pred in predictions.items():
    result[name] = {"accuracy": accuracy_score(y, pred),
                    "report": classification_report(y, pred, output_dict=True, zero_division=0),
                    "confusion": confusion_matrix(y, pred).tolist()}
path = ROOT / "reports/pilot_three_classes.json"
path.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result))
