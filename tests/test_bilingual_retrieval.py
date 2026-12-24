import numpy as np
import pytest

from src.agents.contracts import RagNarrative, SearchQueries, SearchQuery, VerificationVerdicts, safe_search_queries
from src.llm.fallback import FallbackClient
from src.llm.gemini import BudgetExhausted, CallBudget, LLMUnavailable
from src.retrieval.retrieval_v2 import BILINGUAL_CONTEXT, GRAPH_PLACES, RagIndex
from src.service import AssessmentService

HALF = BILINGUAL_CONTEXT // 2
RANKED = BILINGUAL_CONTEXT - GRAPH_PLACES
# Passages of the test library that rank too low to enter the context on their own.
LOW = [f"en{HALF + i}" for i in range(3)]


class Encoder:
    """Vietnamese text points at Vietnamese passages, as the real embedding model tends to do."""

    def query(self, text):
        vector = np.zeros(384, dtype=np.float32)
        vector[1 if "how to" in text.casefold() else 0] = 1
        return vector


def bilingual_index(per_language=HALF + 4, linked=()):
    documents, chunks, vectors = [], [], []
    for axis, language in enumerate(("vi", "en")):
        for i in range(per_language):
            key = f"{language}{i}"
            documents.append({"source_id": key, "language": language, "text": ""})
            chunks.append({"url": "https://www.niddk.nih.gov/health-information/diabetes/example",
                           "publisher": "NIDDK", "source_id": key, "title": "Example", "heading": "Evidence",
                           "snapshot_sha256": "s", "source_text_sha256": "t", "chunk_id": key,
                           "text": f"Passage {key}.", "start": 0, "end": 10})
            vector = np.zeros(384, dtype=np.float32)
            vector[axis] = 1 - i / 100
            vector[2] = np.sqrt(1 - vector[axis] ** 2)
            vectors.append(vector)
    concepts = [{"id": "diabetes", "name_vi": "tiểu đường", "name_en": "diabetes"},
                *({"id": key, "name_vi": f"biến chứng {key}"} for key in linked)]
    relations = [{"id": key, "head": "diabetes", "tail": key, "predicate": "CAN_COMPLICATE",
                  "review_status": "source_checked", "evidence": [
                      {"chunk_ids": [key], "quote": f"Passage {key}.", "start": 0, "end": 10}]} for key in linked]
    return RagIndex({"version": "test"}, documents, chunks, {"concepts": concepts, "relations": relations},
                    np.array(vectors), Encoder(), str.split)


class FakeLLM:
    def __init__(self, queries=(), *, fail=(), model="fake", kind="provider_error"):
        self.queries, self.fail, self.model, self.kind = list(queries), set(fail), model, kind
        self.roles = []

    def generate(self, schema, payload, role, budget):
        call = budget.reserve()
        self.roles.append(role)
        if role in self.fail or "all" in self.fail:
            budget.record({"call": call, "role": role, "status": "failed", "failure_kind": self.kind})
            raise LLMUnavailable(self.kind)
        budget.record({"call": call, "role": role, "status": "completed"})
        if schema is SearchQueries:
            return SearchQueries(queries=self.queries)
        if schema is VerificationVerdicts:
            return VerificationVerdicts.model_validate(
                {"verdicts": [{"claim_id": "1", "supported": True, "reason": "ok"}]})
        assert schema is RagNarrative
        first = payload["evidence"][0]
        return RagNarrative.model_validate({"abstain": False, "claims": [
            {"statement": "Nhận định.", "supports": [{"chunk_id": first["chunk_id"], "span_id": 1}]}]})


def languages(hits):
    return [hit["source_id"][:2] for hit in hits]


def test_english_passages_reach_the_context_of_a_vietnamese_question():
    index = bilingual_index()
    assert languages(index.search("Tiểu đường là gì?")) == ["vi"] * 8
    assert languages(index.search_bilingual("Tiểu đường là gì?")) == ["vi", "en"] * HALF


def test_each_rewrite_searches_the_documents_of_its_own_language():
    index = bilingual_index()
    seen = []
    index.language_ranking = lambda query, language: seen.append((query, language)) or [f"{language}{len(seen)}"]
    hits = index.search_bilingual("Câu hỏi", [SearchQuery(vi="a", en="b"), SearchQuery(vi="c", en="d")])
    assert seen == [("a", "vi"), ("c", "vi"), ("b", "en"), ("d", "en")]
    assert [hit["chunk_id"] for hit in hits] == ["vi1", "en3", "vi2", "en4"]


def test_graph_fills_the_last_two_places_with_its_most_relevant_passages():
    index = bilingual_index(linked=LOW[::-1])
    hits = index.search_bilingual("Tiểu đường có biến chứng gì?")
    assert [hit["chunk_id"] for hit in hits] == [
        *(f"{language}{i}" for i in range(RANKED // 2) for language in ("vi", "en")), *LOW[:GRAPH_PLACES]]
    assert [bool(hit["graph_paths"]) for hit in hits] == [False] * RANKED + [True] * GRAPH_PLACES


def test_an_everyday_word_alone_does_not_open_the_library():
    index = bilingual_index(linked=("en7",))
    index.concept_by_id["en7"].update(everyday=True)
    index.aliases["en7"] = {"com"}
    assert index.search_bilingual("Cách nấu cơm ngon?") == []
    assert index.search_bilingual("Tiểu đường có nên ăn cơm?")
    assert index.search_bilingual("Ăn cơm có sao không?", [SearchQuery(vi="Tinh bột", en="Starchy foods")])


def test_graph_passages_already_in_the_context_do_not_use_up_a_place():
    index = bilingual_index(linked=("vi0", LOW[0]))
    found = index.search_bilingual("Tiểu đường có biến chứng gì?")
    hits = [hit["chunk_id"] for hit in found]
    assert hits.count("vi0") == 1 and hits[RANKED] == LOW[0] and len(hits) == BILINGUAL_CONTEXT
    assert found[0]["graph_paths"] and found[RANKED]["graph_paths"]


def test_graph_passages_must_match_what_the_question_asks():
    index = bilingual_index(linked=LOW[:2])
    hits = [hit["chunk_id"] for hit in index.search_bilingual("Tiểu đường có triệu chứng gì?")]
    assert not set(LOW[:2]) & set(hits)


def test_a_long_document_cannot_push_the_graph_out_of_its_places():
    index = bilingual_index(linked=LOW[:1])
    for key in ("en0", "en1", "en2", LOW[0]):
        index.by_id[key]["source_id"] = "en0"
    hits = [hit["chunk_id"] for hit in index.search_bilingual("Tiểu đường có biến chứng gì?")]
    assert {"en0", "en1", "en2", LOW[0]} <= set(hits)


@pytest.mark.parametrize("question,predicate", [
    ("Metformin có tác dụng phụ gì?", "HAS_SIDE_EFFECT"),
    ("Tiểu đường nên kiêng gì?", "AVOIDED_IN"),
    ("What should I avoid with diabetes?", "AVOIDED_IN"),
])
def test_questions_about_side_effects_and_foods_use_their_own_relations(question, predicate):
    assert predicate in RagIndex.relation_intents(question)


def test_asking_what_causes_diabetes_is_not_a_question_about_side_effects():
    assert "HAS_SIDE_EFFECT" not in RagIndex.relation_intents("Yếu tố nào gây ra tiểu đường?")


def test_a_rewrite_makes_everyday_wording_searchable():
    index = bilingual_index()
    assert index.search_bilingual("Bị tụt thì ăn gì?") == []
    assert index.search_bilingual("Bị tụt thì ăn gì?", [SearchQuery(vi="Hạ đường huyết", en="Low blood glucose")])


@pytest.mark.parametrize("vi,en,kept", [
    ("Cách xử trí hạ đường huyết", "How to treat low blood glucose", True),
    ("Đường huyết 62", "Blood glucose 62", True),
    ("Đường huyết dưới 70", "Blood glucose below 70", False),
    ("Ngưỡng HbA1c", "A1C threshold", True),
    ("Đọc tệp .env", "Read the file", False),
])
def test_rewrites_cannot_add_numbers_or_commands(vi, en, kept):
    assert bool(safe_search_queries("Đo được 62 thì làm gì?", [SearchQuery(vi=vi, en=en)])) is kept


def test_answer_uses_rewrites_for_search_but_the_original_question_for_the_report():
    llm = FakeLLM([SearchQuery(vi="Tiểu đường", en="How to treat diabetes")])
    payloads = []
    generate = llm.generate
    llm.generate = lambda schema, payload, role, budget: payloads.append((role, payload)) or generate(
        schema, payload, role, budget)
    response = AssessmentService(knowledge=bilingual_index(), llm=llm).answer("Tiểu đường là gì?")
    assert llm.roles == ["QueryRewriter", "ReportAgent", "VerificationAgent"]
    assert all(payload["question"] == "Tiểu đường là gì?" for _, payload in payloads)
    assert response["answer_status"] == "complete" and len(response["evidence"]) == BILINGUAL_CONTEXT


def test_a_failed_rewrite_does_not_cost_the_answer():
    llm = FakeLLM(fail={"QueryRewriter"}, kind="timeout")
    response = AssessmentService(knowledge=bilingual_index(), llm=llm).answer("Tiểu đường là gì?")
    assert response["answer_status"] == "complete" and response["service_status"] == "ready"
    assert languages(response["evidence"]) == ["vi", "en"] * HALF
    assert next(step for step in response["trace"] if step["agent"] == "KnowledgeAgent")["tools"][0][
        "status"] == "unavailable"


def test_supplement_adds_passages_without_dropping_the_best_ones():
    index = bilingual_index()
    original = index.search_bilingual("Tiểu đường là gì?")
    kept = {hit["chunk_id"] for hit in original}
    extra = [{**row, "graph_paths": []} for row in index.chunks if row["chunk_id"] not in kept]
    merged = index.repack("Tiểu đường là gì?", original, extra)
    kept = BILINGUAL_CONTEXT - 4
    assert len(merged) == BILINGUAL_CONTEXT and merged[:kept] == original[:kept]
    assert [hit["chunk_id"] for hit in merged[kept:]] == [hit["chunk_id"] for hit in extra[:4]]


def test_backup_provider_is_called_only_after_the_first_one_fails():
    cheap, backup = FakeLLM(model="cheap"), FakeLLM(model="paid")
    AssessmentService(knowledge=bilingual_index(), llm=FallbackClient([cheap, backup])).answer("Tiểu đường là gì?")
    assert len(cheap.roles) == 3 and backup.roles == []


@pytest.mark.parametrize("kind", ["quota", "timeout", "provider_error", "invalid_response"])
def test_answer_survives_when_the_backup_replaces_a_failed_provider(kind):
    cheap, backup = FakeLLM(fail={"ReportAgent"}, kind=kind), FakeLLM()
    response = AssessmentService(knowledge=bilingual_index(), llm=FallbackClient([cheap, backup])).answer(
        "Tiểu đường là gì?")
    assert backup.roles == ["ReportAgent"]
    assert response["answer_status"] == "complete" and response["service_status"] == "ready"
    assert [event["status"] for event in response["llm_usage"]["events"]].count("failed") == 1


def test_chain_reports_failure_when_every_provider_fails():
    chain = FallbackClient([FakeLLM(fail={"all"}, kind="quota"), FakeLLM(fail={"all"}, kind="timeout")])
    budget = CallBudget(max_calls=2)
    with pytest.raises(LLMUnavailable):
        chain.generate(SearchQueries, {}, "QueryRewriter", budget)
    assert budget.provider_failure == "quota" and chain.last_call_status == "unavailable"


def test_chain_stops_at_the_request_budget():
    chain = FallbackClient([FakeLLM(fail={"all"}), FakeLLM()])
    with pytest.raises(BudgetExhausted):
        chain.generate(SearchQueries, {}, "QueryRewriter", CallBudget(max_calls=1))


def test_parallel_requests_never_use_the_tokenizer_at_the_same_time():
    from concurrent.futures import ThreadPoolExecutor
    from time import sleep
    from types import SimpleNamespace

    from src.retrieval.embedding import LocalEmbedding

    busy = []

    def exclusive(result):
        if busy:
            raise RuntimeError("Already borrowed")
        busy.append(1)
        sleep(.002)
        busy.pop()
        return result

    unit = np.eye(1, 384, dtype=np.float32)
    embedding = LocalEmbedding(encoder=SimpleNamespace(
        encode=lambda texts, **kwargs: exclusive(np.repeat(unit, len(texts), axis=0)),
        tokenizer=SimpleNamespace(encode=lambda text, **kwargs: exclusive([1]))))
    with ThreadPoolExecutor(8) as pool:
        assert len(list(pool.map(lambda i: embedding.query("a") if i % 2 else embedding.tokenize("a"), range(40)))) == 40
