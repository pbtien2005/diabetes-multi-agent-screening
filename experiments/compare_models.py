"""Controlled CatBoost/HGB comparison, followed by a fixed-parameter feature ablation.

Run from the project root: python -m experiments.compare_models
Optional prediction: python -m experiments.compare_models --profile path.json
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".ml_deps"))
import catboost
from catboost import CatBoostClassifier
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.train_binary import choose_threshold, metrics, sha256, write_json
from src.prediction.model import FEATURES, clean_features

RUN = ROOT / "models/comparison_v2"
REPORT = ROOT / "reports/comparison_v2"
ADDITIONS = ["SLEPTIM1", "PHYSHLTH", "MENTHLTH", "DIFFWALK", "EDUCA"]


def prepare(frame, columns, family):
    data = frame[columns].copy()
    categorical = [c for c in columns if c not in ["_AGE80", "BMI", "GENHLTH", *ADDITIONS[:3]]]
    if family == "catboost":
        for name in categorical:
            data[name] = data[name].map(lambda value: "missing" if pd.isna(value) else str(int(value)))
    return data, categorical


def load_data():
    base = pd.read_csv(ROOT / "data/processed/brfss_2025_binary.csv")
    raw = pd.read_csv(ROOT / "outputs/dataset_view_20261105/brfss_2025_full.csv",
                      usecols=["DIABETE4"] + ADDITIONS)
    extra = raw.loc[raw.DIABETE4.isin([1, 3, 4])].reset_index(drop=True)
    assert len(extra) == len(base)
    np.testing.assert_array_equal(extra.DIABETE4.eq(1).astype(int), base.diabetes_reported)
    extra.SLEPTIM1 = extra.SLEPTIM1.mask(extra.SLEPTIM1.isin([77, 99]))
    for name in ["PHYSHLTH", "MENTHLTH"]:
        extra[name] = extra[name].replace(88, 0).mask(extra[name].isin([77, 99]))
    extra.DIFFWALK = extra.DIFFWALK.mask(extra.DIFFWALK.isin([7, 9]))
    extra.EDUCA = extra.EDUCA.mask(extra.EDUCA.eq(9))
    for name, low, high in [("SLEPTIM1", 1, 24), ("PHYSHLTH", 0, 30),
                             ("MENTHLTH", 0, 30), ("DIFFWALK", 1, 2), ("EDUCA", 1, 6)]:
        assert extra[name].dropna().between(low, high).all()
    base[FEATURES] = clean_features(base[FEATURES])
    base[ADDITIONS] = extra[ADDITIONS]
    train = base.loc[base.split.eq("train")].reset_index(drop=True)
    val = base.loc[base.split.eq("validation")].reset_index(drop=True)
    for name, subset in [("train", train), ("validation", val)]:
        original = pd.read_csv(ROOT / f"data/processed/{name}.csv")
        pd.testing.assert_frame_equal(original, subset[FEATURES + ["diabetes_reported"]])
    return train, val


def fit_candidate(config, train, val):
    folder = RUN / config["id"]
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "result.json").exists():
        return json.loads((folder / "result.json").read_text(encoding="utf-8"))
    print("TRAIN " + config["id"], flush=True)
    columns = FEATURES + (ADDITIONS if config["extended"] else [])
    x_train, categorical = prepare(train, columns, config["family"])
    x_val, _ = prepare(val, columns, config["family"])
    y_train, y_val = train.diabetes_reported.to_numpy(), val.diabetes_reported.to_numpy()
    start = time.perf_counter()
    if config["family"] == "catboost":
        model = CatBoostClassifier(iterations=400, depth=config["depth"], learning_rate=0.05,
                                    loss_function="Logloss", random_seed=2025, thread_count=4,
                                    auto_class_weights="Balanced" if config["balanced"] else None,
                                    cat_features=categorical, allow_writing_files=False, verbose=False)
        model.fit(x_train, y_train)
        model.save_model(str(folder / "model.cbm"))
        write_json(folder / "parameters.json", model.get_all_params())
    else:
        model = HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=2**config["depth"]-1,
                   learning_rate=0.05, categorical_features=[c in categorical for c in columns],
                   class_weight="balanced" if config["balanced"] else None,
                   early_stopping=False, random_state=2025)
        model.fit(x_train, y_train)
        joblib.dump(model, folder / "model.joblib")
        write_json(folder / "parameters.json", model.get_params())
    scores = model.predict_proba(x_val)[:, 1]
    threshold = choose_threshold(y_val, scores)
    young = val._AGE80.le(44).to_numpy() & (y_val == 1)
    result = {**config, "features": columns, "threshold": threshold,
              "seconds": time.perf_counter() - start, "validation": metrics(y_val, scores, threshold),
              "young_positive": int(young.sum()),
              "young_recall": float((scores[young] >= threshold).mean())}
    pd.DataFrame({"label": y_val, "score": scores}).to_csv(folder / "validation_scores.csv", index=False)
    write_json(folder / "result.json", result)
    print(f"DONE {config['id']} precision={result['validation']['precision']:.4f} "
          f"AP={result['validation']['ap']:.4f} young_recall={result['young_recall']:.4f}", flush=True)
    return result


def key(result):
    return result["validation"]["precision"], result["validation"]["ap"]


def load_model(result):
    folder = RUN / result["id"]
    if result["family"] == "catboost":
        model = CatBoostClassifier()
        model.load_model(str(folder / "model.cbm"))
        return model
    return joblib.load(folder / "model.joblib")


def verify(results, val):
    for result in results:
        model = load_model(result)
        x, _ = prepare(val, result["features"], result["family"])
        saved = pd.read_csv(RUN / result["id"] / "validation_scores.csv", float_precision="round_trip")
        np.testing.assert_allclose(model.predict_proba(x.iloc[:128])[:, 1], saved.score.iloc[:128], atol=1e-12)
        assert choose_threshold(saved.label, saved.score) == result["threshold"]
        assert result["validation"]["recall"] >= 0.75
    write_json(REPORT / "verification.json", {"candidate_count": len(results),
               "saved_scores_match_reloaded_models": True, "thresholds_verified": True,
               "original_split_rows_verified": True, "test_model_evaluations": 0})


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    manifest = {"catboost_version": catboost.__version__, "script_sha256": sha256(Path(__file__)),
                "data": {name: sha256(ROOT / f"data/processed/{name}.csv") for name in ["train", "validation"]},
                "raw_sha256": sha256(ROOT / "outputs/dataset_view_20261105/brfss_2025_full.csv"),
                "old_test_report_sha256": sha256(ROOT / "reports/binary_v1/test_results.json"),
                "configs_per_family": 6, "seed": 2025, "minimum_recall": 0.75,
                "expanded_trigger": "best base precision <= 0.33",
                "expanded_features": ADDITIONS}
    path = RUN / "manifest.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == manifest, "Run manifest changed"
    write_json(path, manifest)
    train, val = load_data()
    results = []
    for family in ["hgb", "catboost"]:
        for depth in [4, 6, 8]:
            for balanced in [False, True]:
                config = {"id": f"{family}_d{depth}_{'balanced' if balanced else 'plain'}",
                          "family": family, "depth": depth, "balanced": balanced, "extended": False}
                results.append(fit_candidate(config, train, val))
    best_base = max(results, key=key)
    if best_base["validation"]["precision"] <= 0.33:
        for family in ["hgb", "catboost"]:
            winner = max([r for r in results if r["family"] == family and not r["extended"]], key=key)
            config = {k: winner[k] for k in ["id", "family", "depth", "balanced", "extended"]}
            config.update(id=config["id"] + "_extended", extended=True)
            results.append(fit_candidate(config, train, val))
    verify(results, val)
    best = max(results, key=key)
    write_json(REPORT / "results.json", results)
    write_json(RUN / "selected.json", best)
    pd.DataFrame([{**{k: r[k] for k in ["id", "family", "extended", "threshold", "seconds", "young_recall"]},
                   **{k: v for k, v in r["validation"].items() if k != "confusion"}} for r in results]).to_csv(
                       REPORT / "comparison.csv", index=False)
    chosen_scores = pd.read_csv(RUN / best["id"] / "validation_scores.csv")
    young_positive = val._AGE80.le(44) & val.diabetes_reported.eq(1)
    caught = chosen_scores.score.ge(best["threshold"])
    diagnostics = {}
    for name, mask in [("missed", young_positive & ~caught), ("detected", young_positive & caught)]:
        diagnostics[name] = {"rows": int(mask.sum()), "medians": val.loc[mask, ["_AGE80", "BMI"] + ADDITIONS[:3]].median().to_dict()}
    write_json(REPORT / "young_error_analysis.json", diagnostics)
    assert manifest["old_test_report_sha256"] == sha256(ROOT / "reports/binary_v1/test_results.json")
    print("SELECTED " + best["id"], flush=True)


def predict(profile_path):
    result = json.loads((RUN / "selected.json").read_text(encoding="utf-8"))
    profile = json.loads(Path(profile_path).read_text(encoding="utf-8"))
    if set(profile) != set(result["features"]):
        raise ValueError(f"Required profile keys: {result['features']}")
    frame = pd.DataFrame([profile])
    frame[FEATURES] = clean_features(frame[FEATURES])
    bounds = {"SLEPTIM1": (1,24), "PHYSHLTH": (0,30), "MENTHLTH": (0,30), "DIFFWALK": (1,2), "EDUCA": (1,6)}
    for name in ADDITIONS:
        if name in frame and not frame[name].dropna().between(*bounds[name]).all():
            raise ValueError(f"Invalid {name}")
    x, _ = prepare(frame, result["features"], result["family"])
    score = float(load_model(result).predict_proba(x)[0,1])
    print(json.dumps({"model": result["id"], "model_score": score, "threshold": result["threshold"],
                      "flagged": score >= result["threshold"], "score_type": "uncalibrated_model_score"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile")
    args = parser.parse_args()
    predict(args.profile) if args.profile else main()
