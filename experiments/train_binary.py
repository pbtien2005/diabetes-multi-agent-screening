"""Train and select on validation, then explicitly freeze before test evaluation.

From the project root: python -m experiments.train_binary train
                      python -m experiments.train_binary evaluate
Completed candidates are resumed only when the input manifest matches.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import argparse
import copy
import hashlib
import json
import platform
import shutil
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, precision_recall_curve, roc_auc_score)
from sklearn.pipeline import Pipeline
from torch import nn

from src.prediction.model import (FEATURES, Predictor, clean_features, make_network,
                                  make_preprocessor, neural_scores)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
MODELS = ROOT / "models/binary_v1"
REPORTS = ROOT / "reports/binary_v1"
TARGET = "diabetes_reported"
MIN_RECALL = 0.75
torch.set_num_threads(4)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_split(name):
    frame = pd.read_csv(DATA / f"{name}.csv")
    if set(frame) != set(FEATURES + [TARGET]) or not frame[TARGET].isin([0, 1]).all():
        raise ValueError(f"Invalid schema or target: {name}")
    if frame[TARGET].nunique() != 2:
        raise ValueError(f"Both classes are required in {name}")
    return clean_features(frame.drop(columns=TARGET)), frame[TARGET].to_numpy()


def metrics(y, scores, threshold):
    tn, fp, fn, tp = confusion_matrix(y, scores >= threshold, labels=[0, 1]).ravel()
    return {"ap": float(average_precision_score(y, scores)),
            "roc_auc": float(roc_auc_score(y, scores)),
            "brier": float(brier_score_loss(y, scores)),
            "accuracy": float((tn + tp) / len(y)), "recall": float(tp / (tp + fn)),
            "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
            "specificity": float(tn / (tn + fp)), "flag_rate": float((tp + fp) / len(y)),
            "false_alarms_per_100": float(100 * fp / len(y)),
            "confusion": [[int(tn), int(fp)], [int(fn), int(tp)]]}


def choose_threshold(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    candidates = np.flatnonzero(recall[:-1] >= MIN_RECALL)
    best = max(candidates, key=lambda i: (precision[i], recall[i], thresholds[i]))
    return float(thresholds[best])


def fit_mlp(preprocessor, x_train, y_train, x_val, y_val, balanced, seed, path):
    torch.manual_seed(seed)
    np.random.seed(seed)
    train = torch.from_numpy(preprocessor.transform(x_train).astype(np.float32))
    val = preprocessor.transform(x_val).astype(np.float32)
    target = torch.from_numpy(y_train.astype(np.float32)).reshape(-1, 1)
    model = make_network(train.shape[1])
    weight = (y_train == 0).sum() / (y_train == 1).sum() if balanced else 1.0
    loss_function = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(weight)))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    generator = torch.Generator().manual_seed(seed)
    history, best_ap, stale, best_epoch = [], -1.0, 0, 0
    best_state = None
    for epoch in range(1, 51):
        model.train()
        total_loss = 0.0
        for index in torch.randperm(len(train), generator=generator).split(512):
            optimizer.zero_grad()
            loss = loss_function(model(train[index]), target[index])
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(index)
        scores = neural_scores(model, val)
        ap = float(average_precision_score(y_val, scores))
        history.append({"epoch": epoch, "loss": total_loss / len(train), "validation_ap": ap})
        if ap > best_ap + 0.00001:
            best_ap, stale, best_epoch = ap, 0, epoch
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if epoch % 5 == 0:
            print(f"  epoch={epoch} AP={ap:.5f} best_epoch={best_epoch}", flush=True)
        if stale >= 5:
            break
    model.load_state_dict(best_state)
    torch.save(best_state, path / "weights.pt")
    joblib.dump(preprocessor, path / "preprocessor.joblib")
    write_json(path / "history.json", history)
    return neural_scores(model, val), {"input_dim": train.shape[1], "best_epoch": best_epoch,
                                      "epochs_run": epoch, "positive_weight": float(weight)}


def configurations():
    for balanced in [False, True]:
        mode = "balanced" if balanced else "plain"
        for regularization in [0.1, 1.0, 10.0]:
            yield {"id": f"lr_{mode}_c{regularization:g}", "family": "lr", "balanced": balanced,
                   "C": regularization, "seed": 2025}
        yield {"id": f"hgb_{mode}", "family": "hgb", "balanced": balanced, "seed": 2025}
        for seed in [2025, 2026, 2027]:
            yield {"id": f"mlp_{mode}_s{seed}", "family": "mlp", "balanced": balanced, "seed": seed}


def train():
    if (MODELS / "selected/metadata.json").exists():
        print("Selection already frozen. Use evaluate to inspect the locked model.")
        return
    x_train, y_train = load_split("train")
    x_val, y_val = load_split("validation")
    MODELS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    manifest = {"train_sha256": sha256(DATA / "train.csv"),
                "validation_sha256": sha256(DATA / "validation.csv"),
                "training_code_sha256": sha256(Path(__file__)),
                "model_code_sha256": sha256(ROOT / "src/prediction/model.py"),
                "versions": {"python": platform.python_version(), "torch": torch.__version__,
                             "scikit_learn": sklearn.__version__, "numpy": np.__version__,
                             "pandas": pd.__version__, "joblib": joblib.__version__},
                "train_rows": len(y_train), "validation_rows": len(y_val),
                "minimum_validation_recall": MIN_RECALL, "features": FEATURES,
                "primary_seed": 2025, "replicate_seeds": [2026, 2027],
                "score_type": "uncalibrated_model_score"}
    previous = MODELS / "training_manifest.json"
    if previous.exists() and json.loads(previous.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Existing run has different data/code/environment. Use a new run directory.")
    write_json(previous, manifest)
    preprocessor = make_preprocessor().fit(x_train)
    results = []
    for config in configurations():
        path = MODELS / config["id"]
        path.mkdir(exist_ok=True)
        result_path = path / "result.json"
        if result_path.exists():
            results.append(json.loads(result_path.read_text(encoding="utf-8")))
            print(f"RESUME {config['id']}", flush=True)
            continue
        print(f"TRAIN {config['id']}", flush=True)
        start = time.perf_counter()
        extra = {}
        if config["family"] == "mlp":
            scores, extra = fit_mlp(preprocessor, x_train, y_train, x_val, y_val,
                                    config["balanced"], config["seed"], path)
        else:
            weight = "balanced" if config["balanced"] else None
            if config["family"] == "lr":
                estimator = LogisticRegression(C=config["C"], class_weight=weight, max_iter=1000,
                                               random_state=2025)
                model = Pipeline([("preprocess", copy.deepcopy(preprocessor)), ("model", estimator)])
            else:
                model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15,
                            learning_rate=0.08, early_stopping=False, class_weight=weight,
                            categorical_features=[c in FEATURES[2:] and c != "GENHLTH" for c in FEATURES],
                            random_state=2025)
            model.fit(x_train, y_train)
            scores = model.predict_proba(x_val)[:, 1]
            joblib.dump(model, path / "pipeline.joblib")
        threshold = choose_threshold(y_val, scores)
        result = {"model_id": config["id"], "family": config["family"], "config": config,
                  "selection_eligible": config["seed"] == 2025,
                  "threshold": threshold, "seconds": time.perf_counter() - start,
                  "validation": metrics(y_val, scores, threshold), **extra}
        pd.DataFrame({"label": y_val, "score": scores}).to_csv(path / "validation_scores.csv", index=False)
        precision, recall, thresholds = precision_recall_curve(y_val, scores)
        pd.DataFrame({"threshold": thresholds, "precision": precision[:-1], "recall": recall[:-1]}).to_csv(
            path / "validation_thresholds.csv", index=False)
        write_json(path / "metadata.json", result)
        # Checkpoint is complete only after model, scores and metadata have been saved.
        write_json(result_path, result)
        results.append(result)
        print(f"DONE {config['id']} AP={result['validation']['ap']:.4f} "
              f"precision={result['validation']['precision']:.4f} seconds={result['seconds']:.1f}", flush=True)
    write_json(REPORTS / "validation_results.json", results)
    summary = [{"model": r["model_id"], "eligible": r["selection_eligible"],
                "threshold": r["threshold"], "seconds": r["seconds"],
                **{k: v for k, v in r["validation"].items() if k != "confusion"}} for r in results]
    pd.DataFrame(summary).sort_values("ap", ascending=False).to_csv(REPORTS / "validation_comparison.csv", index=False)
    eligible = [r for r in results if r["selection_eligible"]]
    complexity = {"lr": 0, "hgb": 1, "mlp": 2}
    best = max(eligible, key=lambda r: (r["validation"]["precision"], r["validation"]["ap"],
                                      -complexity[r["family"]]))
    selected = MODELS / "selected"
    selected.mkdir(exist_ok=True)
    source = MODELS / best["model_id"]
    for file in source.iterdir():
        if file.suffix in [".pt", ".joblib"]:
            shutil.copy2(file, selected / file.name)
    best["features"] = FEATURES
    best["target_definition"] = {"1": "DIABETE4=1", "0": "DIABETE4 in [3,4]"}
    best["score_type"] = "uncalibrated_model_score"
    write_json(selected / "metadata.json", best)
    write_json(selected / "training_manifest.json", manifest)
    print(f"FROZEN {best['model_id']} threshold={best['threshold']:.8f}", flush=True)


def subgroup_metrics(x, y, scores, threshold):
    groups = {"age_18_44": x._AGE80.between(18, 44), "age_45_64": x._AGE80.between(45, 64),
              "age_65_plus": x._AGE80.ge(65), "male": x.SEXVAR.eq(1), "female": x.SEXVAR.eq(2)}
    rows = []
    for name, mask in groups.items():
        selected_y = y[mask]
        positive = int(selected_y.sum())
        found = int(((scores[mask] >= threshold) & (selected_y == 1)).sum())
        rows.append({"group": name, "rows": int(mask.sum()), "positive": positive,
                     "true_positive": found, "recall": found / positive if positive else None})
    return rows


def evaluate():
    final_path = REPORTS / "test_results.json"
    if final_path.exists():
        print(final_path.read_text(encoding="utf-8"))
        return
    predictor = Predictor(MODELS / "selected")
    x_test, y_test = load_split("test")
    scores = predictor.scores(x_test)
    threshold = predictor.metadata["threshold"]
    final = {"model_id": predictor.metadata["model_id"], "threshold": threshold,
             "test_rows": len(y_test), "positive": int(y_test.sum()),
             "metrics": metrics(y_test, scores, threshold),
             "subgroups": subgroup_metrics(x_test, y_test, scores, threshold),
             "test_sha256": sha256(DATA / "test.csv"),
             "selected_file_hashes": {p.name: sha256(p) for p in (MODELS / "selected").iterdir() if p.is_file()},
             "score_type": "uncalibrated_model_score", "survey_weighted": False}
    train_prior = pd.read_csv(DATA / "train.csv", usecols=[TARGET])[TARGET].mean()
    final["constant_baseline"] = metrics(y_test, np.full(len(y_test), train_prior), 0.5)
    pd.DataFrame({"label": y_test, "score": scores, "flagged": scores >= threshold}).to_csv(
        REPORTS / "test_predictions.csv", index=False)
    fraction, mean = calibration_curve(y_test, scores, n_bins=10, strategy="quantile")
    pd.DataFrame({"mean_score": mean, "observed_fraction": fraction}).to_csv(
        REPORTS / "test_calibration.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    precision, recall, _ = precision_recall_curve(y_test, scores)
    axes[0].plot(recall, precision)
    axes[0].axhline(y_test.mean(), color="gray", linestyle="--")
    axes[0].set(xlabel="Recall", ylabel="Precision", title="Test precision-recall")
    axes[1].plot(mean, fraction, marker="o")
    axes[1].plot([0, 1], [0, 1], "--", color="gray")
    axes[1].set(xlabel="Mean model score", ylabel="Observed positive fraction", title="Calibration diagnostic")
    cm = np.array(final["metrics"]["confusion"])
    axes[2].imshow(cm, cmap="Blues")
    for (i, j), value in np.ndenumerate(cm):
        axes[2].text(j, i, str(value), ha="center", va="center", color="black")
    axes[2].set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted", ylabel="Reported label", title="Test confusion matrix")
    fig.tight_layout()
    fig.savefig(REPORTS / "test_evaluation.png", dpi=150)
    plt.close(fig)
    write_json(final_path, final)
    print(json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train", "evaluate"])
    stage = parser.parse_args().stage
    train() if stage == "train" else evaluate()
