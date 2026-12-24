"""Prediction for the LangGraph workflow and standalone command."""
from pathlib import Path
from time import perf_counter

from src.factors import comparisons


class PredictionAgent:
    def __init__(self, model_dir=None):
        from src.prediction.model import Predictor

        default = Path(__file__).resolve().parents[2] / "models/binary_v1/selected"
        self.predictor = Predictor(model_dir or default)

    def run(self, profile):
        return self.predictor.predict(profile)


def run_prediction(state, *, service):
    tick = perf_counter()
    result = None
    explanation = None
    status = "not_requested"
    if state["mode"] == "assessment":
        if service.predictor is None:
            status = "unavailable"
        else:
            try:
                result = service.predictor.predict(state["checked"].values)
                status = "ready"
            except Exception:
                status = "failed"
    factors = state.get("factor_ids")
    if result is not None and factors is not None and callable(getattr(service.predictor, "explain", None)):
        try:
            explanation = service.predictor.explain(state["checked"].values, result, comparisons(factors))
        except Exception:
            # The optional comparison cannot change a completed prediction.
            explanation = None
    return {"prediction": result, "model_explanation": explanation,
            "trace": [{"agent": "PredictionAgent", "status": status,
                                              "seconds": perf_counter()-tick}]}
