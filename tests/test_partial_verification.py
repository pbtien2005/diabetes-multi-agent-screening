import pytest

from src.agents.contracts import RagNarrative, VerificationVerdicts
from src.llm.gemini import LLMUnavailable
from src.service import AssessmentService
from test_rag_v2_retrieval import make_index

FACTS = ["Risk factor evidence", "Complication evidence", "Diagnostic evidence"]


class Scripted:
    """Each draft lists (statement, chunk position); None makes that report call fail."""

    def __init__(self, drafts, rejected=(), broken_verdicts=False, failure="invalid_response"):
        self.drafts, self.rejected, self.broken, self.failure = list(drafts), set(rejected), broken_verdicts, failure
        self.roles, self.checked, self.reports = [], [], []

    def generate(self, schema, payload, role, budget):
        call = budget.reserve()
        self.roles.append(role)
        if schema is VerificationVerdicts:
            self.checked.append([claim["statement"] for claim in payload["claims"]])
            verdicts = [{"claim_id": claim["claim_id"], "supported": claim["statement"] not in self.rejected,
                         "reason": "test"} for claim in payload["claims"]]
            return VerificationVerdicts.model_validate({"verdicts": verdicts[:-1] if self.broken else verdicts})
        self.reports.append(payload)
        draft = self.drafts.pop(0)
        if draft is None:
            budget.record({"call": call, "role": role, "status": "failed", "failure_kind": self.failure})
            raise LLMUnavailable("test")
        return RagNarrative.model_validate({"abstain": not draft, "claims": [
            {"statement": text, "supports": [{"chunk_id": str(i), "quote": FACTS[i]}]} for text, i in draft]})


def ask(llm):
    answer = AssessmentService(knowledge=make_index(), llm=llm).answer("Tiểu đường là gì?")
    return answer, [claim["statement"] for claim in answer["claims"]]


GOOD, ALSO_GOOD, WRONG = ("Ý đúng", 0), ("Ý đúng khác", 1), ("Ý sai", 2)


def test_only_the_rejected_claim_is_dropped_after_the_repair():
    llm = Scripted([[GOOD, WRONG]] * 2, rejected={"Ý sai"})
    answer, statements = ask(llm)
    assert statements == ["Ý đúng"] and answer["answer_status"] == "partial"
    assert answer["claims"][0]["kind"] == "llm_grounded_claim"
    assert answer["verification"]["dropped_claims"] == 1
    assert "Ý sai" not in str(answer["claims"])
    assert llm.roles.count("ReportAgent") == 2


def test_a_claim_that_fails_the_code_check_never_reaches_the_reader_or_the_verifier():
    invented = ("Mốc là 99 giờ", 1)
    llm = Scripted([[GOOD, invented]] * 2)
    answer, statements = ask(llm)
    assert statements == ["Ý đúng"] and llm.checked == [["Ý đúng"]]
    assert answer["answer_status"] == "partial" and "unsupported_number" in answer["verification"]["errors"]


@pytest.mark.parametrize("failure", ["invalid_response", "quota"])
def test_first_draft_survives_a_failed_repair(failure):
    answer, statements = ask(Scripted([[GOOD, ALSO_GOOD, WRONG], None], rejected={"Ý sai"}, failure=failure))
    assert statements == ["Ý đúng", "Ý đúng khác"]
    assert answer["answer_status"] == "partial" and answer["verification"]["dropped_claims"] == 1


def test_first_draft_survives_when_the_repair_abstains():
    answer, statements = ask(Scripted([[GOOD, WRONG], []], rejected={"Ý sai"}))
    assert statements == ["Ý đúng"] and answer["answer_status"] == "partial"


def test_a_successful_repair_is_complete_and_drops_nothing():
    answer, statements = ask(Scripted([[GOOD, WRONG], [GOOD, ALSO_GOOD]], rejected={"Ý sai"}))
    assert statements == ["Ý đúng", "Ý đúng khác"] and answer["answer_status"] == "complete"
    assert answer["verification"]["dropped_claims"] == 0


def test_only_the_flagged_claim_is_rewritten_and_the_others_keep_their_place():
    llm = Scripted([[GOOD, ("Mốc là 99 giờ", 1), ALSO_GOOD], [("Mốc đã sửa", 1)]])
    answer, statements = ask(llm)
    assert statements == ["Ý đúng", "Mốc đã sửa", "Ý đúng khác"] and answer["answer_status"] == "complete"
    repair = llm.reports[1]
    assert [claim["statement"] for claim in repair["repair_claims"]] == ["Mốc là 99 giờ"]
    assert repair["repair_claims"][0]["missing_numbers"] == [{"number": "99", "found_in": []}]
    assert repair["accepted_claims"] == ["Ý đúng", "Ý đúng khác"]
    assert llm.checked == [["Ý đúng", "Mốc đã sửa", "Ý đúng khác"]]


def test_the_repair_is_told_why_the_verifier_refused_and_approved_claims_are_not_checked_twice():
    llm = Scripted([[GOOD, WRONG], [("Ý đã sửa", 2)]], rejected={"Ý sai"})
    _, statements = ask(llm)
    assert statements == ["Ý đúng", "Ý đã sửa"]
    assert llm.reports[1]["repair_claims"][0]["reviewer_reason"] == "test"
    assert llm.checked == [["Ý đúng", "Ý sai"], ["Ý đã sửa"]]


def test_unchecked_claims_survive_a_broken_repair_only_after_the_verifier_approves_them():
    llm = Scripted([[GOOD, WRONG, ("Mốc là 99 giờ", 1)], None], rejected={"Ý sai"})
    answer, statements = ask(llm)
    assert statements == ["Ý đúng"] and llm.checked == [["Ý đúng", "Ý sai"]]
    assert answer["answer_status"] == "partial" and answer["verification"]["dropped_claims"] == 2


@pytest.mark.parametrize("repair", [[WRONG], None, []])
def test_an_answer_the_verifier_refuses_entirely_is_reported_as_missing_evidence(repair):
    answer, statements = ask(Scripted([[WRONG], repair], rejected={"Ý sai"}))
    assert statements == [] and answer["answer_status"] == "insufficient_evidence"
    assert answer["answer"].startswith("Chưa có bằng chứng")


def test_an_outage_shows_excerpts_and_says_no_answer_was_written():
    answer, statements = ask(Scripted([[WRONG], None], rejected={"Ý sai"}, failure="quota"))
    assert statements and all(claim["kind"] == "verbatim_source_excerpt" for claim in answer["claims"])
    assert answer["answer"].startswith("Chưa tạo được câu trả lời")


def test_an_unusable_verifier_reply_approves_nothing():
    answer, _ = ask(Scripted([[GOOD, ALSO_GOOD]] * 2, broken_verdicts=True))
    assert all(claim["kind"] == "verbatim_source_excerpt" for claim in answer["claims"])
    assert answer["verification"]["claim_support"] == "verbatim_excerpt_only"


def test_dropping_a_claim_cannot_hide_the_opposing_source():
    index = make_index()
    first, second = index.relations[:2]
    first["conflict_ids"], second["conflict_ids"] = [second["id"]], [first["id"]]
    path = {"root": "diabetes", "relations": [first, second]}
    search = index.search
    index.search = lambda *args, **kwargs: [{**hit, "graph_paths": [path]} for hit in search(*args, **kwargs)]
    llm = Scripted([[GOOD, ("Ý trái chiều", 1)]] * 2, rejected={"Ý trái chiều"})
    answer = AssessmentService(knowledge=index, llm=llm).answer("Tiểu đường là gì?")
    assert not [claim for claim in answer["claims"] if claim["kind"] == "llm_grounded_claim"]


def test_interface_shows_the_kept_claim_and_says_one_was_dropped(monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    from src.ui.client import APIResponseError

    answer, _ = ask(Scripted([[GOOD, WRONG]] * 2, rejected={"Ý sai"}))

    class API:
        def health(self):
            return {"status": "ready", "components": {"model": "ready", "knowledge": "ready", "gemini": "ready"}}

        def model(self):
            return {"manifest": {"model_id": "test", "status": "provisional", "features": []}}

        def question(self, *args):
            return answer

        def knowledge_graph(self, query="", predicate=None):
            raise APIResponseError("unavailable")

    monkeypatch.setattr("src.ui.client.LocalAPIClient", lambda *args, **kwargs: API())
    app = AppTest.from_file("app/ui.py", default_timeout=20)
    app.session_state["chat"] = [{"question": "Câu hỏi", "answer": answer}]
    app.run()
    assert not app.exception
    shown = [item.value for item in [*app.text, *app.caption]]
    page = "\n".join(item.value for item in [*app.text, *app.caption, *app.markdown])
    assert "Ý đúng" in page and "Ý sai" not in page
    assert "Đã bỏ 1 nhận định không đạt kiểm chứng." in shown
