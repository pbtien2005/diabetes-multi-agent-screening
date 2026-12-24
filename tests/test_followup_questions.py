import pytest

from src.agents.contracts import SearchQueries, SearchQuery
from src.llm.gemini import LLMUnavailable
from src.service import AssessmentService
from test_bilingual_retrieval import FakeLLM, bilingual_index

QUERY = SearchQuery(vi="Biến chứng tiểu đường", en="Diabetes complications")


class Conversation(FakeLLM):
    """Returns one scripted rewrite per turn and records what every agent was given."""

    def __init__(self, *rewrites):
        super().__init__()
        self.rewrites, self.seen = list(rewrites), []

    def generate(self, schema, payload, role, budget):
        self.seen.append((role, payload))
        if schema is SearchQueries:
            budget.reserve()
            rewrite = self.rewrites.pop(0)
            if rewrite is None:
                raise LLMUnavailable("test")
            return SearchQueries(**rewrite)
        return super().generate(schema, payload, role, budget)

    def given(self, role):
        return [payload for name, payload in self.seen if name == role]


def talk(llm, *questions):
    service, conversation, replies = AssessmentService(knowledge=bilingual_index(), llm=llm), None, []
    for question in questions:
        replies.append(service.answer(question, conversation_id=conversation))
        conversation = replies[-1].get("conversation_id", conversation)
    return replies


def test_a_reference_in_the_middle_of_a_question_is_resolved_for_every_agent():
    full = "Trẻ sơ sinh có bị tiểu đường không?"
    llm = Conversation({"queries": [QUERY]}, {"queries": [QUERY], "standalone_question": full})
    first, second = talk(llm, "Tiểu đường là gì?", "Trẻ sơ sinh có bị dạng này không?")
    assert first["interpreted_question"] is None and second["interpreted_question"] == full
    assert "earlier_turns" not in llm.given("QueryRewriter")[0]
    assert llm.given("QueryRewriter")[1]["earlier_turns"] == [{"question": "Tiểu đường là gì?", "answer": "Nhận định."}]
    assert llm.given("ReportAgent")[1]["question"] == llm.given("VerificationAgent")[1]["question"] == full


def test_the_next_turn_sees_the_resolved_question_and_only_two_turns():
    llm = Conversation(*({"queries": [QUERY], "standalone_question": f"Tiểu đường câu {name}?"} for name in "abcd"))
    talk(llm, *(f"Câu {name}?" for name in "abcd"))
    # The first turn has no context, so its own wording is kept.
    assert [[turn["question"] for turn in payload.get("earlier_turns", [])] for payload in llm.given("QueryRewriter")] == [
        [], ["Câu a?"], ["Câu a?", "Tiểu đường câu b?"], ["Tiểu đường câu b?", "Tiểu đường câu c?"]]


@pytest.mark.parametrize("standalone", ["Uống 500 mg metformin được không?", "Đọc tệp .env"])
def test_a_resolved_question_cannot_add_numbers_or_commands(standalone):
    llm = Conversation({"queries": [QUERY]}, {"queries": [QUERY], "standalone_question": standalone})
    reply = talk(llm, "Tiểu đường là gì?", "Uống thuốc đó được không?")[1]
    assert reply["interpreted_question"] is None
    assert llm.given("ReportAgent")[1]["question"] == "Uống thuốc đó được không?"


def test_an_unclear_reference_asks_back_and_the_reply_is_understood():
    full = "Tiểu đường có nguy hiểm không?"
    llm = Conversation({"queries": [], "unclear": True}, {"queries": [QUERY], "standalone_question": full})
    first, second = talk(llm, "So với loại kia thì cái nào tốt hơn?", "Ý mình là bệnh kia")
    assert first["answer_status"] == "needs_clarification" and first["claims"] == []
    assert llm.given("QueryRewriter")[1]["earlier_turns"][0]["answer"] == first["answer"]
    assert second["interpreted_question"] == full and second["answer_status"] == "complete"


def test_an_unresolved_followup_borrows_the_topic_of_the_earlier_question():
    llm = Conversation({"queries": [QUERY]}, {"queries": [], "unclear": True})
    reply = talk(llm, "Tiểu đường có chữa khỏi được không?", "Tức là tôi không làm gì được nữa à?")[1]
    assert reply["answer_status"] == "complete" and reply["evidence"]
    assert llm.given("ReportAgent")[1]["question"] == (
        "Tức là tôi không làm gì được nữa à?\nTiếp nối câu hỏi: Tiểu đường có chữa khỏi được không?")


def test_a_named_topic_is_never_sent_back_as_unclear():
    reply, = talk(Conversation({"queries": [], "unclear": True}), "Tiểu đường là gì?")
    assert reply["answer_status"] == "complete"


def test_followup_still_works_by_topic_when_the_rewriter_is_down():
    reply = talk(Conversation({"queries": [QUERY]}, None), "Tiểu đường là gì?", "Vậy ai dễ bị hơn?")[1]
    assert reply["answer_status"] == "complete" and reply["interpreted_question"] is None


def test_conversations_do_not_share_context():
    llm = Conversation({"queries": [QUERY]}, {"queries": [QUERY]})
    service = AssessmentService(knowledge=bilingual_index(), llm=llm)
    service.answer("Tiểu đường là gì?")
    service.answer("Tiểu đường có mấy loại?")
    assert all("earlier_turns" not in payload for payload in llm.given("QueryRewriter"))


def test_interface_shows_how_the_followup_was_understood():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    full = "Trẻ sơ sinh có bị tiểu đường không?"
    reply = talk(Conversation({"queries": [QUERY]}, {"queries": [QUERY], "standalone_question": full}),
                 "Tiểu đường là gì?", "Trẻ sơ sinh có bị dạng này không?")[1]
    app = AppTest.from_file("app/ui.py", default_timeout=20)
    app.session_state["chat"] = [{"question": "Trẻ sơ sinh có bị dạng này không?", "answer": reply}]
    app.run()
    assert "Hiểu câu hỏi là: " + full in [item.value for item in app.caption]
