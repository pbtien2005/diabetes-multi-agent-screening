"""Verify saved artifacts and agent inference against held-out validation scores."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from experiments.train_binary import choose_threshold, metrics, sha256
from src.agents.prediction_agent import PredictionAgent
from src.prediction.model import FEATURES, Predictor

ROOT = Path(__file__).resolve().parents[1]


def main():
    models = ROOT / "models/binary_v1"
    reports = ROOT / "reports/binary_v1"
    data = ROOT / "data/processed"
    manifest = json.loads((models / "training_manifest.json").read_text(encoding="utf-8"))
    assert manifest["train_sha256"] == sha256(data / "train.csv")
    assert manifest["validation_sha256"] == sha256(data / "validation.csv")
    split_meta = json.loads((ROOT / "reports/brfss_2025_binary.json").read_text(encoding="utf-8"))
    sets = [set(values) for values in split_meta["jurisdictions_by_split"].values()]
    assert all(not a & b for i, a in enumerate(sets) for b in sets[i + 1:])
    all_splits = pd.read_csv(data / "brfss_2025_binary.csv")
    raw = pd.read_csv(ROOT / "outputs/dataset_view_20261105/brfss_2025_full.csv",
                      usecols=["_STATE", "DIABETE4"])
    source = raw.loc[raw.DIABETE4.isin([1, 3, 4])].reset_index(drop=True)
    np.testing.assert_array_equal(source.DIABETE4.eq(1).astype(int), all_splits.diabetes_reported)
    assert all_splits.split.groupby(source._STATE).nunique().eq(1).all()
    for name in ["train", "validation", "test"]:
        expected = all_splits.loc[all_splits.split.eq(name)].drop(columns="split").reset_index(drop=True)
        actual = pd.read_csv(data / f"{name}.csv")
        pd.testing.assert_frame_equal(actual, expected)
    results = json.loads((reports / "validation_results.json").read_text(encoding="utf-8"))
    assert len(results) == 14
    val = pd.read_csv(data / "validation.csv")
    for result in results:
        directory = models / result["model_id"]
        predictor = Predictor(directory)
        score_type = np.float32 if result["family"] == "mlp" else np.float64
        stored = pd.read_csv(directory / "validation_scores.csv", dtype={"score": score_type},
                             float_precision="round_trip")
        index = val.index[:32]
        np.testing.assert_allclose(predictor.scores(val.loc[index, FEATURES]),
                                   stored.loc[index, "score"], atol=1e-6)
        assert (stored.score.between(0, 1)).all()
        assert abs(choose_threshold(stored.label, stored.score) - result["threshold"]) < 1e-12
        assert result["validation"]["recall"] >= 0.75
    # Independent exact-threshold check including tied scores.
    y = np.array([0, 1, 0, 1, 1, 0, 1, 0])
    scores = np.array([0.8, 0.8, 0.6, 0.6, 0.6, 0.2, 0.1, 0.1])
    p, r, thresholds = precision_recall_curve(y, scores)
    valid = np.flatnonzero(r[:-1] >= 0.75)
    best = max(valid, key=lambda i: (p[i], r[i], thresholds[i]))
    assert choose_threshold(y, scores) == thresholds[best]
    selected = Predictor(models / "selected")
    agent = PredictionAgent()
    record = val.loc[val.BMI.isna(), FEATURES].iloc[0]
    profile = json.loads(record.to_json())
    score = selected.scores(pd.DataFrame([profile]))[0]
    answer = agent.run(profile)
    np.testing.assert_allclose(answer["model_score"], score, atol=1e-6)
    assert "BMI" in answer["missing_features"]
    assert answer["flagged"] == (score >= selected.metadata["threshold"])
    for invalid in [dict(profile, BMI=4000), dict(profile, DIABETE4=1),
                    {k: v for k, v in profile.items() if k != "SEXVAR"}]:
        try:
            agent.run(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid profile accepted")
    path = ROOT / "experiments/example_profile.json"
    path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    check = {"models_reloaded": len(results), "split_files_match_combined": True,
             "original_label_mapping_verified": True, "jurisdictions_disjoint_in_source": True,
             "selected_model": selected.metadata["model_id"], "missing_value_agent_roundtrip": True,
             "invalid_profile_checks": 3, "example_result": answer}
    final_path = reports / "test_results.json"
    if final_path.exists():
        final = json.loads(final_path.read_text(encoding="utf-8"))
        assert final["test_sha256"] == sha256(data / "test.csv")
        for name, digest in final["selected_file_hashes"].items():
            assert sha256(models / "selected" / name) == digest
        predictions = pd.read_csv(reports / "test_predictions.csv", float_precision="round_trip")
        test_labels = pd.read_csv(data / "test.csv").diabetes_reported
        np.testing.assert_array_equal(test_labels, predictions.label)
        recomputed = metrics(predictions.label, predictions.score, final["threshold"])
        assert recomputed["confusion"] == final["metrics"]["confusion"]
        np.testing.assert_allclose([recomputed[k] for k in recomputed if k != "confusion"],
                                   [final["metrics"][k] for k in recomputed if k != "confusion"], atol=1e-12)
        check["test_metrics_and_frozen_model_hashes_verified"] = True
    (reports / "verification.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
    print(json.dumps(check, indent=2))


if __name__ == "__main__":
    main()
