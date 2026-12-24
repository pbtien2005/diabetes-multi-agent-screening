"""Validate the assessment profile and find the person's risk factors before dispatching the agent branches."""
from time import perf_counter

from src.data.profile import MINIMUM_KNOWN, SCREENING19, validate_profile
from src.factors import person_factors


def run_profile(state):
    tick = perf_counter()
    checked = validate_profile(state["input_profile"])
    answers = state.get("answers")
    if answers is not None and answers.diagnosed is True:
        return {"checked": checked, "status": "not_applicable",
                "trace": [{"agent": "ProfileAgent", "status": "not_applicable", "seconds": perf_counter()-tick}]}
    ready = state["mode"] == "question" or checked.ready
    # Without a question the report explains the person's own factors, from texts checked in advance.
    factors = person_factors(checked.values, answers) if checked.ready and not state["question"] else None
    return {"checked": checked, "status": "running" if ready else "needs_input",
            "factor_ids": factors if state["mode"] == "assessment" else None,
            "notices": [] if ready else [f"Cần tuổi, BMI và ít nhất {MINIMUM_KNOWN}/{len(SCREENING19)} thông tin hợp lệ trước khi tính điểm."],
            "trace": [{"agent": "ProfileAgent", "status": "ready" if ready else "needs_input",
                       "seconds": perf_counter()-tick}]}
