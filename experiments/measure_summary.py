"""Check the AI-written summary on synthetic people: does it appear, stay on their factors and pass the checks?

Uses the configured language model. Only factor names of made-up people are sent.
Writes reports/factor_explanation/summary.json; every text is kept there so that it can be read.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter
import json

from app.api import default_service
from src.factors import can_summarize, person_factors, summary_errors
from src.screening import ScreeningAnswers

ROOT = Path(__file__).resolve().parents[1]
HEALTHY = {"_AGE80": 38, "BMI": 21.5, "SEXVAR": 2, "GENHLTH": 2, "BPHIGH6": 3, "TOLDHI3": 2, "CHCKDNY2": 2, "CHECKUP1": 1,
           "EXERANY2": 1, "CVDINFR4": 2, "DIFFWALK": 2, "MENTHLTH": 0, "ALC_DAYS": 0, "BLIND": 2, "EMPLOY1": 1,
           "CHCCOPD3": 2, "HAVARTH": 2, "_SMOKER3": 4, "CVDCRHD4": 2}
CHANGES = {"bmi": {"BMI": 27.5}, "inactivity": {"EXERANY2": 2}, "smoking": {"_SMOKER3": 1}, "hypertension": {"BPHIGH6": 1},
           "cholesterol": {"TOLDHI3": 1}, "heart": {"CVDINFR4": 1}, "age": {"_AGE80": 58}, "kidney": {"CHCKDNY2": 1}}
ANSWERS = {"above_normal": {"glucose_test": "above_normal"}, "family": {"relative_diabetes": True},
           "gestational": {"gestational_diabetes": True}}
CASES = ("bmi inactivity", "bmi smoking", "bmi hypertension", "bmi cholesterol", "bmi family", "bmi gestational",
         "inactivity smoking", "inactivity age", "inactivity hypertension", "smoking cholesterol heart", "bmi age family",
         "smoking age kidney", "above_normal bmi", "above_normal inactivity family", "smoking hypertension age",
         "bmi inactivity gestational",
         "bmi inactivity cholesterol smoking", "bmi hypertension cholesterol age", "inactivity heart hypertension age kidney",
         "bmi inactivity smoking hypertension cholesterol age family")


def run(service, case):
    wanted = case.split()
    values = dict(HEALTHY)
    for key in wanted:
        values.update(CHANGES.get(key, {}))
    answers = ScreeningAnswers(**{name: value for key in wanted for name, value in ANSWERS.get(key, {}).items()})
    found = person_factors(values, answers)
    assert set(found) == set(wanted), (wanted, found)
    assert can_summarize(found)
    report = service.assess(values, answers=answers)
    started = perf_counter()
    summary = service.summarize(report["assessment_id"])
    texts = [claim["statement"] for claim in summary["claims"]]
    return {"factors": found, "status": summary["status"], "seconds": round(perf_counter() - started, 2), "claims": texts,
            "citations": [claim["citation_ids"] for claim in summary["claims"]],
            "errors": sorted({error for text in texts for error in summary_errors(text, found)}),
            "verification": summary.get("verification"), "usage": summary.get("llm_usage")}


def main():
    service = default_service()
    assert service.llm is not None, "Chưa cấu hình mô hình ngôn ngữ"
    with ThreadPoolExecutor(3) as pool:
        rows = list(pool.map(lambda case: run(service, case), CASES))
    times = [row["seconds"] for row in rows]
    result = {"cases": len(rows), "status": {name: sum(row["status"] == name for row in rows)
                                             for name in ("complete", "partial", "unavailable")},
              "shown_with_errors": sum(bool(row["errors"]) for row in rows),
              "median_seconds": median(times), "max_seconds": max(times), "rows": rows}
    path = ROOT / "reports/factor_explanation/summary.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, ensure_ascii=False))
    for row in rows:
        print(row["factors"], row["status"], row["seconds"], *row["claims"], sep="\n  ")


if __name__ == "__main__":
    main()
