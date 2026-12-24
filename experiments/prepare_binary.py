"""Prepare binary BRFSS records and compare matched pilot folds.

Run: python experiments/prepare_binary.py (pandas, numpy, scikit-learn).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "outputs/dataset_view_20261105/brfss_2025_full.csv"
OUTPUT = ROOT / "data/processed/brfss_2025_binary.csv"
REPORT = ROOT / "reports/brfss_2025_binary.json"
PILOT = ROOT / "reports/pilot_three_classes.json"


def compare(x, y, states, folds, previous):
    """Predict only in jurisdictions excluded from each fold's training."""
    results = {}
    for mode in ["plain", "balanced"]:
        prob = np.full(len(y), np.nan)
        for held_out in folds:
            test = states.isin(held_out)
            model = HistGradientBoostingClassifier(
                max_iter=100, max_leaf_nodes=15, learning_rate=0.08,
                early_stopping=False, random_state=2025,
                categorical_features=[c not in ["_AGE80", "BMI", "GENHLTH"] for c in x],
                class_weight="balanced" if mode == "balanced" else None)
            model.fit(x.loc[~test], y.loc[~test])
            prob[test.to_numpy()] = model.predict_proba(x.loc[test])[:, 1]
        assert np.isfinite(prob).all()
        pred = prob >= 0.5
        cm = confusion_matrix(y, pred)
        old = np.array(previous[mode]["confusion"])
        folded = np.array([[old[:2, :2].sum(), old[:2, 2].sum()],
                           [old[2, :2].sum(), old[2, 2]]])
        results[mode] = {
            "accuracy": float(np.trace(cm) / cm.sum()), "recall": recall_score(y, pred),
            "precision": precision_score(y, pred), "roc_auc": roc_auc_score(y, prob),
            "average_precision": average_precision_score(y, prob),
            "confusion": cm.tolist(), "three_class_collapsed_confusion": folded.tolist(),
            "three_class_collapsed_accuracy": float(np.trace(folded) / folded.sum()),
            "three_class_diabetes_recall": float(folded[1, 1] / folded[1].sum()),
        }
    return results


def export_splits(frame):
    names = ("train", "validation", "test")
    if not frame["split"].isin(names).all():
        raise ValueError("Every record must have a valid split.")
    for name in names:
        subset = frame.loc[frame["split"].eq(name)].drop(columns="split").reset_index(drop=True)
        if subset.empty:
            raise ValueError(f"Empty split: {name}")
        path = OUTPUT.with_name(f"{name}.csv")
        subset.to_csv(path, index=False)
        pd.testing.assert_frame_equal(pd.read_csv(path), subset, check_dtype=False)


def main():
    prior = json.loads(PILOT.read_text(encoding="utf-8"))
    features = prior["features"]
    df = pd.read_csv(RAW, usecols=features + ["DIABETE4", "PREDIAB2", "_STATE"])
    d, p = df.DIABETE4, df.PREDIAB2
    eligible = d.isin([1, 3, 4])
    x = df.loc[eligible, features].copy().rename(columns={"_BMI5": "BMI"})
    x["BMI"] /= 100
    for name in features[2:]:
        x[name] = x[name].mask(x[name].isin([7, 9]))
    y = d.loc[eligible].eq(1).astype("int8")
    states = df.loc[eligible, "_STATE"].astype(int)
    cohort = (states.isin(prior["jurisdictions"]) &
              (d.isin([1, 4]) | (d.eq(3) & p.isin([1, 3]))).loc[eligible])
    assert [cohort.sum(), y[cohort].sum()] == [prior["rows"], prior["class_counts"][2]]
    pilot = compare(x.loc[cohort], y[cohort], states[cohort], prior["folds"], prior)

    # Future validation/test jurisdictions were never used for the three-class pilot.
    fresh = states[~states.isin(prior["jurisdictions"])]
    split = pd.Series("train", index=x.index)
    for name, (_, holdout) in zip(["test", "validation"],
                                   GroupKFold(5).split(fresh, groups=fresh)):
        split.loc[fresh.index[holdout]] = name
    assert split.groupby(states).nunique().eq(1).all()
    frame = x.assign(diabetes_reported=y, split=split)
    frame.to_csv(OUTPUT, index=False)
    export_splits(frame)
    counts = pd.crosstab(split, y)
    verified = pd.read_csv(OUTPUT, usecols=["diabetes_reported", "split"],
                           dtype={"diabetes_reported": "int8"})
    pd.testing.assert_frame_equal(pd.crosstab(verified.split, verified.diabetes_reported),
                                  counts, check_names=False)
    report = {
        "input": RAW.name, "input_rows": len(df), "retained": len(frame),
        "excluded": int((~eligible).sum()), "target_counts": y.value_counts().to_dict(),
        "target_definition": {"1": "DIABETE4=1", "0": "DIABETE4 in [3,4]"},
        "features": x.columns.tolist(), "missing_per_feature": x.isna().sum().to_dict(),
        "counts_by_split_and_target": counts.to_dict(orient="index"),
        "jurisdictions_by_split": {k: sorted(states[split.eq(k)].unique().tolist())
                                   for k in split.unique()},
        "matched_pilot_rows": int(cohort.sum()), "matched_pilot_positive": int(y[cohort].sum()),
        "pilot_threshold": 0.5, "survey_weighted": False, "matched_pilot": pilot}
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(REPORT, counts, pilot, sep="\n")


if __name__ == "__main__":
    main()
