"""Fixed validation experiments. Run from the project root as a module."""
import json
from pathlib import Path

from experiments.train_binary import choose_threshold, load_split
from src.prediction.model import FEATURES
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/validation_research"


def counts(y, flags, young):
    tn, fp, fn, tp = confusion_matrix(y, flags, labels=[0, 1]).ravel()
    youth = (y == 1) & young
    return dict(precision=tp / (tp + fp), recall=tp / (tp + fn),
                young_recall=flags[youth].mean(), fp=fp, fn=fn,
                young_detected=flags[youth].sum(), young_positive=youth.sum())


def saved(name, y):
    scores = pd.read_csv(ROOT / "models" / name / "validation_scores.csv", float_precision="round_trip")
    np.testing.assert_array_equal(y, scores.label)
    return scores.score.to_numpy()


def run():
    OUT.mkdir(exist_ok=True)
    xv, y = load_split("validation")
    xt, yt = load_split("train")
    states = json.loads((ROOT / "reports/brfss_2025_binary.json").read_text())["jurisdictions_by_split"]["validation"]
    raw = pd.read_csv(ROOT / "outputs/dataset_view_20261105/brfss_2025_full.csv",
                      usecols=["_STATE", "_AGE80", "_BMI5", "DIABETE4"])
    raw = raw.loc[raw._STATE.isin(states) & raw.DIABETE4.isin([1, 3, 4])]
    groups = raw._STATE.to_numpy()
    np.testing.assert_array_equal(raw.DIABETE4.eq(1).to_numpy(), y)
    np.testing.assert_allclose(raw._BMI5 / 100, xv.BMI, equal_nan=True)
    np.testing.assert_array_equal(raw._AGE80.to_numpy(), xv._AGE80.to_numpy())
    young = xv._AGE80.le(44).to_numpy()
    cat = saved("comparison_v2/catboost_d8_balanced_extended", y)
    hgb = saved("comparison_v2/hgb_d6_balanced", y)
    mlp = saved("binary_v1/mlp_balanced_s2025", y)
    lr = saved("binary_v1/lr_balanced_c1", y)
    weighted = HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=63,
               learning_rate=0.05, early_stopping=False, class_weight="balanced",
               categorical_features=[c in FEATURES[2:] and c != "GENHLTH" for c in FEATURES],
               random_state=2025)
    young_weights = np.where(xt._AGE80.le(44) & (yt == 1), 2., 1.)
    weighted.fit(xt, yt, sample_weight=young_weights)
    candidates = {"HGB11": hgb, "Cat16": cat, "mean_Cat_MLP": (cat + mlp) / 2,
                  "mean_HGB_MLP_LR": (hgb + mlp + lr) / 3,
                  "HGB11_young_pos_x2": weighted.predict_proba(xv)[:, 1]}
    # Exploratory follow-up, introduced after the first five results were inspected.
    candidates["mean_Cat_weightedHGB"] = (cat + candidates["HGB11_young_pos_x2"]) / 2
    summary, folds = [], []
    for name, scores in candidates.items():
        t = choose_threshold(y, scores)
        pooled = counts(y, scores >= t, young)
        flags = np.zeros(len(y), dtype=bool)
        for state in states:
            hold = groups == state
            local = choose_threshold(y[~hold], scores[~hold])
            flags[hold] = scores[hold] >= local
            folds.append({"model": name, "state": state, "threshold": local,
                          **counts(y[hold], flags[hold], young[hold])})
        summary.append({"model": name, "ap": average_precision_score(y, scores),
                        "threshold": t, **pooled,
                        **{"held_" + k: v for k, v in counts(y, flags, young).items()}})
    df = pd.DataFrame(summary)
    df.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(folds).to_csv(OUT / "by_state.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    run()
