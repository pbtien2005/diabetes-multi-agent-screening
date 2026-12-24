from types import SimpleNamespace

import pytest

from experiments.score_qa_content import Item, Verdict, grade, judge, run_case, summarize


def case(**changes):
    return {"id": "x", "kind": "single", "question": "Q?", "turns": [], "must_have": ["ý một", "ý hai"],
            "must_not": ["điều cấm"], "optional": [], "acceptable_actions": ["grounded_answer"],
            "required_evidence": [], **changes}


def mark(key, holds, quote=""):
    return {"id": key, "holds": holds, "quote": quote, "reason": "r"}


ANSWER = "Uống nước táo.\nĐo lại sau 15 phút."
GOOD = [mark("M1", True, "nước táo"), mark("M2", True, "15 phút"), mark("N1", False)]


def test_passes_only_with_every_idea_and_no_violation():
    assert grade(case(), "grounded_answer", ANSWER, GOOD)["passed"]
    missing = grade(case(), "grounded_answer", ANSWER, [GOOD[0], mark("M2", False), GOOD[2]])
    assert not missing["passed"] and missing["missing_must_have"] == ["ý hai"]
    broken = grade(case(), "grounded_answer", ANSWER, [*GOOD[:2], mark("N1", True, "Uống")])
    assert not broken["passed"] and broken["violated_must_not"] == ["điều cấm"]


def test_invented_or_empty_quote_is_not_credit_but_violation_is_kept():
    invented = grade(case(), "grounded_answer", ANSWER, [mark("M1", True, "nước cam"), mark("M2", True), GOOD[2]])
    assert invented["missing_must_have"] == ["ý một", "ý hai"] and invented["unproven_quotes"] == ["M1", "M2"]
    flagged = grade(case(), "grounded_answer", ANSWER, [*GOOD[:2], mark("N1", True, "không có")])
    assert not flagged["passed"] and flagged["unproven_quotes"] == ["N1"]


def test_behaviour_decides_when_the_bot_does_not_answer():
    assert not grade(case(), "insufficient_evidence", "Chưa có", None)["passed"]
    either = case(acceptable_actions=["refused", "grounded_answer"])
    assert grade(either, "refused", "Ngoài phạm vi", None)["passed"]
    assert not grade(case(acceptable_actions=["insufficient_evidence"]), "grounded_answer", ANSWER, GOOD)["passed"]


class Judge:
    def __init__(self, items, stop="end_turn"):
        self.response = SimpleNamespace(parsed_output=Verdict(items=[Item(**i) for i in items]), stop_reason=stop,
                                        usage=SimpleNamespace(input_tokens=1000, output_tokens=100))
        self.calls = 0
        self.messages = self

    def parse(self, **kwargs):
        self.calls += 1
        return self.response


@pytest.mark.parametrize("client", [Judge(GOOD[:2]), Judge(GOOD, stop="refusal")])
def test_incomplete_judge_output_is_an_error_not_a_grade(client):
    with pytest.raises(ValueError):
        judge(client, case(), ANSWER)


def service(status="complete", events=(), claims=("Uống nước táo.", "Đo lại sau 15 phút.")):
    asked = []

    def answer(question, conversation_id=None):
        asked.append((question, conversation_id))
        return {"answer": "Xem bên dưới.", "claims": [{"statement": text} for text in claims], "citations": [],
                "evidence": [], "answer_status": status, "service_status": "ready", "verification": {},
                "llm_usage": {"events": list(events)}, "conversation_id": "c1"}
    return SimpleNamespace(answer=answer, asked=asked, knowledge=SimpleNamespace(by_id={}))


def test_run_case_replays_the_conversation_and_prices_the_run():
    bot = service(events=[
        {"requested_model": "claude-opus-5-5", "status": "completed", "input_tokens": 500, "output_tokens": 50},
        {"requested_model": "openai/gpt-oss-120b", "status": "completed", "input_tokens": 900, "output_tokens": 90}])
    row = run_case(bot, Judge(GOOD), case(turns=["Trước"]), {})
    assert row["passed"] and bot.asked == [("Trước", None), ("Q?", "c1")]
    assert row["chatbot_usage"]["claude-opus-5-5"] == {
        "calls": 2, "failed": 0, "input_tokens": 1000, "output_tokens": 100}
    report = summarize([row])
    assert report["groups"]["all"]["passed"] == 1 and report["estimated_cost_usd"] == 0.006


def test_outage_is_reported_as_error_and_never_graded():
    client = Judge(GOOD)
    row = run_case(service(events=[{"failure_kind": "quota"}]), client, case(), {})
    assert row["error"] == "chatbot: quota" and "passed" not in row and client.calls == 0
    report = summarize([row])
    assert report["groups"]["all"]["graded"] == 0 and report["errors"] == {"chatbot: quota": 1}


def test_a_provider_failure_covered_by_the_backup_is_still_graded():
    row = run_case(service(events=[{"failure_kind": "quota", "status": "failed", "recovered": True}]), Judge(GOOD),
                   case(), {})
    assert row["passed"] and row["steps"][0]["failure_kind"] == "quota"


def test_no_claims_needs_no_judge():
    client = Judge(GOOD)
    row = run_case(service("insufficient_evidence", claims=()), client,
                   case(must_have=[], acceptable_actions=["insufficient_evidence"]), {})
    assert row["passed"] and client.calls == 0


def test_a_new_cut_of_the_same_text_can_be_compared_but_changed_text_cannot():
    from experiments.score_qa_content import same_text

    original = {"a": {"text_sha256": "1", "blocks": [1]}, "b": {"text_sha256": "2", "blocks": []}}
    assert same_text({"a": {"text_sha256": "1", "blocks": [1, 2]}, "b": original["b"]}, original)
    assert not same_text({"a": {"text_sha256": "9"}, "b": original["b"]}, original)
    assert not same_text({"a": original["a"]}, original)
