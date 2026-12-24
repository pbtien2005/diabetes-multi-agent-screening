import numpy as np
import pytest

from src.retrieval.retrieval_v2 import RagIndex
from src.service import AssessmentService, cited_graph_edges
from src.agents.contracts import GroundedNarrative, RagNarrative, VerificationVerdicts, validate_claims
from src.llm.gemini import LLMUnavailable


class Encoder:
    def query(self, text):
        vector = np.zeros(384, dtype=np.float32)
        vector[0] = 1
        return vector


def make_index():
    source = {"url": "https://www.niddk.nih.gov/health-information/diabetes/example",
              "publisher": "NIDDK", "source_id": "doc", "title": "Example", "heading": "Evidence",
              "snapshot_sha256": "snapshot", "source_text_sha256": "text"}
    chunks = [
        {**source, "chunk_id": str(i), "text": body, "start": i * 100, "end": i * 100 + len(body)}
        for i, body in enumerate(["Risk factor evidence", "Complication evidence", "Diagnostic evidence"])
    ]
    vectors = np.zeros((3, 384), dtype=np.float32)
    vectors[:, 0] = [.9, .8, .7]
    vectors[:, 1] = np.sqrt(1 - vectors[:, 0] ** 2)
    concepts = [{"id": key, "name_vi": name} for key, name in
                [("diabetes", "tiểu đường"), ("weight", "béo phì"), ("kidney", "bệnh thận"),
                 ("test", "xét nghiệm"), ("waist", "vòng eo")]]
    relations = [
        {"id": str(i), "head": head, "tail": tail, "predicate": predicate,
         "review_status": "source_checked",
         "evidence": [{"chunk_ids": [str(i)], "quote": chunks[i]["text"], "url": source["url"],
                       "start": chunks[i]["start"], "end": chunks[i]["end"]}]}
        for i, (head, tail, predicate) in enumerate([
            ("diabetes", "weight", "HAS_RISK_FACTOR"), ("diabetes", "kidney", "CAN_COMPLICATE"),
            ("diabetes", "test", "SUPPORTS_DIAGNOSTIC_ASSESSMENT")])
    ]
    return RagIndex({"version": "test"}, [], chunks, {"concepts": concepts, "relations": relations}, vectors,
                    Encoder(), str.split)


def test_multi_entity_route_has_two_sourced_steps_without_unrelated_edge():
    index = make_index()
    hits = index.search("Béo phì và bệnh thận liên quan thế nào?", mode="hybrid_kg")
    paths = [path for hit in hits for path in hit["graph_paths"]]
    assert paths
    assert all({r["id"] for r in path["relations"]} == {"0", "1"} for path in paths)
    assert all(relation["evidence"] for path in paths for relation in path["relations"])


def test_explicit_bridge_packs_both_edges_before_unrelated_vector_match():
    index = make_index()
    index.vectors[[0, 2]] = index.vectors[[2, 0]]
    hits = index.search("Béo phì và bệnh thận liên hệ thế nào qua tiểu đường?", k=2, mode="hybrid_kg")
    assert {hit["chunk_id"] for hit in hits} == {"0", "1"}


def test_context_never_inserts_graph_chunks_outside_the_candidate_budget():
    index = make_index()
    paths = index.graph_paths(["weight", "kidney"], set())
    hits = index._package(["2"], paths, 1, graph_first=True, backend="local")
    assert [hit["chunk_id"] for hit in hits] == ["2"]


@pytest.mark.parametrize("quote,shown", [("Unrelated passage.", False), ("Risk factor evidence", True)])
def test_answer_graph_requires_the_cited_quote_to_cover_the_edge_span(quote, shown):
    class Provider:
        def generate(self, schema, payload, role, budget):
            budget.reserve()
            if role == "VerificationAgent":
                return schema.model_validate({"verdicts": [{"claim_id": "1", "supported": True, "reason": "ok"}]})
            return schema.model_validate({"abstain": False, "claims": [{"statement": quote, "supports": [
                {"chunk_id": "0", "quote": quote},
            ]}]})

    index = make_index()
    body = "Risk factor evidence. Unrelated passage."
    index.by_id["0"].update(text=body, end=len(body))
    answer = AssessmentService(knowledge=index, llm=Provider()).answer("Tiểu đường có yếu tố nguy cơ nào?")
    assert answer["answer_status"] == "complete"
    assert [item["chunk_id"] for item in answer["citations"]] == ["0"]
    assert [edge["id"] for edge in answer["evidence_graph"]["relations"]] == (["0"] if shown else [])


def test_answer_graph_requires_all_cited_parts_of_a_span_crossing_chunk_boundaries():
    edge = {"id": "edge", "evidence": [{"chunk_ids": ["a", "b"], "start": 5, "end": 24,
                                       "quote": "Risk factor\nexample"}]}
    chunks = {"a": {"start": 5, "text": "Risk factor", "graph_paths": [{"relations": [edge]}]},
              "b": {"start": 17, "text": "example", "graph_paths": []}}
    left = {"chunk_id": "a", "quote": "Risk factor"}
    right = {"chunk_id": "b", "quote": "example"}
    assert not cited_graph_edges([{"supports": [left]}], chunks)
    assert cited_graph_edges([{"supports": [left, right]}], chunks) == [edge]


def test_graph_priority_does_not_displace_text_with_half_a_path():
    index = make_index()
    paths = index.graph_paths(["weight", "kidney"], set())
    hits = index._package(["2", "0", "1"], paths, 1, graph_first=True, backend="local")
    assert [hit["chunk_id"] for hit in hits] == ["2"]
    assert not hits[0]["graph_paths"]


def test_conflicting_edges_cite_both_sides_without_traversing_the_denial():
    original = make_index()
    affirmed = original.relations[0]
    negated = {**affirmed, "id": "opposite", "polarity": "negated", "evidence": original.relations[2]["evidence"]}
    differently_scoped = {**negated, "id": "other_scope", "population": "children"}
    index = RagIndex(original.manifest, [], original.chunks,
                     {"concepts": original.concepts, "relations": [affirmed, negated, differently_scoped]},
                     original.vectors, original.embedder, str.split)
    paths = index.graph_paths(["diabetes"], {"HAS_RISK_FACTOR"})
    assert [[edge["id"] for edge in path["relations"]] for path in paths] == [["0"]]
    assert index.relation_by_id["0"]["conflict_ids"] == ["opposite"]
    hits = index.search("Tiểu đường có yếu tố nguy cơ nào?", k=2, mode="graph")
    assert {item["chunk_id"] for item in hits} == {"0", "2"}
    assert {edge["id"] for hit in hits for path in hit["graph_paths"] for edge in path["relations"]} == {"0", "opposite"}
    supports = [{"chunk_id": hit["chunk_id"], "quote": hit["text"]} for hit in hits]
    claim = {"statement": "Sources describe the relationship differently.", "supports": supports}
    balanced = RagNarrative.model_validate({"claims": [claim], "abstain": False})
    one_side = RagNarrative.model_validate({"claims": [{**claim, "supports": supports[:1]}], "abstain": False})
    assert "conflict_citations_missing" in validate_claims(one_side, hits)
    assert "conflict_citations_missing" not in validate_claims(balanced, hits)


def test_vector_rerank_with_graph_keeps_cross_encoder_order_and_annotates_supported_paths():
    class Reranker:
        def predict(self, pairs, **kwargs):
            assert len(pairs) <= 40
            return np.array([3 if "Diagnostic" in passage else 1 for _, passage in pairs])

    index = make_index()
    index.reranker = Reranker()
    query = "Béo phì và bệnh thận liên hệ thế nào qua tiểu đường?"
    hits = index.search(query, k=3, mode="vector_rerank_kg")
    assert hits[0]["chunk_id"] == "2"
    assert any({edge["id"] for edge in path["relations"]} == {"0", "1"}
               for hit in hits for path in hit["graph_paths"])


def test_single_anchor_can_bridge_two_distinct_relation_intents():
    index = make_index()
    hits = index.search("Béo phì là yếu tố nguy cơ của bệnh nào rồi bệnh đó có biến chứng gì?", k=2)
    assert {hit["chunk_id"] for hit in hits} == {"0", "1"}
    assert any([edge["id"] for edge in path["relations"]] == ["0", "1"]
               for hit in hits for path in hit["graph_paths"])


def test_vector_baseline_does_not_annotate_graph_paths():
    hits = make_index().search("tiểu đường", mode="vector")
    assert hits[0]["chunk_id"] == "0"
    assert not any(hit["graph_paths"] for hit in hits)


def test_publisher_filter_does_not_promote_reference_sections_for_clinical_queries():
    index = make_index()
    index.by_id["0"]["heading"] = "Diabetes › References"
    assert index.search("Theo NIDDK, tiểu đường là gì?", k=1, mode="vector")[0]["chunk_id"] == "1"
    assert index.search("Tài liệu tham khảo về tiểu đường?", k=1, mode="vector")[0]["chunk_id"] == "0"


@pytest.mark.parametrize("context_size", [2, 3])
def test_named_publisher_keeps_its_best_passage_before_graph_reservation(context_size):
    index = make_index()
    index.by_id["2"].update(publisher="Bộ Y tế", source_id="kcb")
    index.publishers.add("bo y te")
    hits = index.search("Theo Bộ Y tế, béo phì và bệnh thận liên hệ thế nào qua tiểu đường?",
                        k=context_size)
    assert hits[0]["chunk_id"] == "2"
    two_step = [path for hit in hits for path in hit["graph_paths"] if len(path["relations"]) == 2]
    assert bool(two_step) == (context_size == 3)


def test_named_publisher_keeps_a_candidate_in_the_reranker_budget():
    class Reranker:
        def predict(self, pairs, **kwargs):
            assert [text.split("\n")[1] for _, text in pairs] == ["Risk factor evidence", "Diagnostic evidence"]
            return [1., 0.]

    index = make_index()
    index.by_id["2"].update(publisher="Bộ Y tế", source_id="kcb")
    index.publishers.add("bo y te")
    index.reranker = Reranker()
    index.rerank_limit = 2
    hits = index.search("Theo Bộ Y tế, tiểu đường là gì?", k=1, mode="vector_rerank")
    assert hits[0]["chunk_id"] == "2"


@pytest.mark.parametrize("failure_kind", ["quota", "timeout", "connection"])
def test_transport_failure_uses_source_fallback_without_spending_another_call(failure_kind):
    class UnavailableProvider:
        def generate(self, schema, payload, role, budget):
            call = budget.reserve()
            budget.record({"call": call, "role": role, "status": "failed", "failure_kind": failure_kind})
            raise LLMUnavailable(failure_kind)

    response = AssessmentService(knowledge=make_index(), llm=UnavailableProvider()).answer("Tiểu đường là gì?")
    assert response["llm_usage"]["calls"] == 1
    assert response["service_status"] == "degraded"
    assert response["claims"] and all(claim["kind"] == "verbatim_source_excerpt" for claim in response["claims"])


def test_health_distinguishes_optional_reranker_from_a_failed_requested_reranker():
    index = make_index()
    service = AssessmentService(knowledge=index)
    assert service.health()["components"]["reranker"] == "disabled"
    index.reranker_requested = True
    assert service.health()["components"]["reranker"] == "unavailable"


def test_trace_keeps_candidates_separate_from_packed_evidence():
    hits, candidates = make_index().search_with_trace("tiểu đường", k=1, mode="vector")
    assert [hit["chunk_id"] for hit in hits] == ["0"]
    assert candidates == ["0", "1", "2"]


def test_two_question_facets_get_context_slots_even_when_full_query_prefers_one():
    index = make_index()
    index.vectors[2, :2] = [0, 1]

    class FacetEncoder(Encoder):
        def query(self, text):
            vector = super().query(text)
            if "xét nghiệm" in text and "bệnh thận" not in text:
                vector[:2] = [0, 1]
            return vector

    index.embedder = FacetEncoder()
    hits, candidates = index.search_with_trace(
        "Tiểu đường liên quan gì đến bệnh thận rồi xét nghiệm tiểu đường cho biết điều gì?", k=2, mode="vector",
    )
    assert {item["chunk_id"] for item in hits} == {"0", "2"}
    assert len(candidates) <= 80


def test_sentence_facets_keep_compared_entities_in_the_same_clause():
    index = make_index()
    question = "Béo phì và vòng eo khác nhau thế nào? Xét nghiệm dùng để làm gì?"
    assert index.question_facets(question, index.linked_entities(question)) == [
        "Béo phì và vòng eo khác nhau thế nào", "Xét nghiệm dùng để làm gì",
    ]


def test_graph_uses_a_sourced_edge_for_each_explicit_clause():
    index = make_index()
    hits = index.search("Tiểu đường có biến chứng nào? Xét nghiệm tiểu đường dùng để làm gì?", k=2)
    assert {item["chunk_id"] for item in hits} == {"1", "2"}
    assert {edge["id"] for hit in hits for path in hit["graph_paths"] for edge in path["relations"]} == {"1", "2"}


def test_medical_aliases_link_fpg_without_misreading_nonmedical_type_numbers():
    index = make_index()
    concepts = [*index.concepts,
                {"id": "fpg", "name_en": "fasting plasma glucose", "kind": "Test"},
                {"id": "type2_diabetes", "name_vi": "Đái tháo đường type 2", "kind": "Disease"}]
    linked = RagIndex(index.manifest, [], index.chunks, {"concepts": concepts, "relations": []},
                      index.vectors, index.embedder, str.split)
    assert linked.linked_entities("FPG đo điều gì?") == ["fpg"]
    assert linked.linked_entities("Ai có nguy cơ mắc type 2?") == ["type2_diabetes"]
    assert not linked.linked_entities("Cài tay cầm game type 2 thế nào?")


def test_context_keeps_distinct_sources_when_one_document_dominates_ranking():
    index = make_index()
    for number in range(3, 8):
        index.by_id[str(number)] = {**index.by_id["0"], "chunk_id": str(number), "text": f"Passage {number}"}
    index.by_id["1"]["source_id"] = "second_document"
    ranked = ["0", "3", "4", "5", "6", "7", "1"]
    packed = index._package(ranked, [], 4, graph_first=False, backend="local")
    assert [item["source_id"] for item in packed] == ["doc", "doc", "doc", "second_document"]


def test_packing_keeps_the_continuation_of_a_top_passage_with_a_split_sentence():
    index = make_index()
    first = index.by_id["0"]
    continuation = index.by_id["2"]
    continuation["start"] = first["end"] + 1
    continuation["end"] = continuation["start"] + len(continuation["text"])
    first["parent_start"] = continuation["parent_start"] = 0
    first["parent_end"] = continuation["parent_end"] = continuation["end"]
    index.documents["doc"] = {"text": first["text"] + " " + continuation["text"]}
    packed = index._package(["0", "1", "2"], [], 2, graph_first=False, backend="local", strategy="vector")
    assert [item["chunk_id"] for item in packed] == ["0", "2"]


def test_risk_query_recognizes_short_type_two_reference():
    index = make_index()
    index.aliases["diabetes"].add("dai thao duong type 2")
    assert index.search("Những ai dễ mắc type 2 hơn?", mode="vector")
    assert not index.search("Cách chỉnh tay cầm game type 2?", mode="vector")


def test_diabetes_nutrition_queries_without_a_disease_name_are_retrievable():
    index = make_index()
    assert index.search("Phương pháp đĩa chia khẩu phần thế nào?", mode="vector")
    assert index.search("Cơ thể chuyển carbohydrate trong thức ăn thành chất gì?", mode="vector")
    assert not index.search("Cách đóng gói đĩa để chuyển nhà?", mode="vector")


@pytest.mark.parametrize("supplement", ["same", "abstain", "invalid_span", "more_missing", "complete"])
def test_supplement_uses_original_query_and_preserves_supported_answer(supplement):
    index = make_index()
    calls = []
    original = "Tiểu đường có yếu tố nguy cơ và biến chứng gì?"
    search = index.search

    def limited_search(query, k=8, mode="hybrid_kg"):
        calls.append(query)
        hits = search(query, k, mode)
        wanted = "0" if query == original else "1"
        return [hit for hit in hits if hit["chunk_id"] == wanted]

    index.search = limited_search

    class Provider:
        def __init__(self):
            self.roles = []

        def generate(self, schema, payload, role, budget):
            budget.reserve()
            self.roles.append(role)
            if schema is VerificationVerdicts:
                return schema.model_validate({"verdicts": [{"claim_id": "1", "supported": True, "reason": "ok"}]})
            assert schema is RagNarrative
            assert payload["question"] == original
            assert payload["evidence"][0]["chunk_id"] == "0"
            assert len(payload["evidence"]) == len(self.roles)
            result = {
                "abstain": False,
                "claims": [{"statement": "Risk factor evidence", "supports": [
                    {"chunk_id": "0", "quote": "Risk factor evidence"}]}],
                "missing_aspects": ["Chi tiết biến chứng"],
                "followup_query": "biến chứng tiểu đường",
            }
            if len(self.roles) == 2:
                if supplement == "abstain":
                    result.update(abstain=True, claims=[])
                elif supplement == "invalid_span":
                    result["claims"][0]["supports"] = [{"chunk_id": "1", "span_id": 99}]
                elif supplement == "more_missing":
                    result["missing_aspects"].append("Yếu tố nguy cơ")
                elif supplement == "complete":
                    result["missing_aspects"] = []
                    result["claims"][0]["supports"].append({"chunk_id": "1", "span_id": 1})
            return schema.model_validate(result)

    provider = Provider()
    result = AssessmentService(knowledge=index, llm=provider).answer(original)
    assert calls == [original, "biến chứng tiểu đường"]
    assert provider.roles == ["ReportAgent", "ReportAgent", "VerificationAgent"]
    assert result["answer_status"] == ("complete" if supplement == "complete" else "partial")
    assert result["missing_aspects"] == ([] if supplement == "complete" else ["Chi tiết biến chứng"])
    assert {item["chunk_id"] for item in result["evidence"]} == ({"0", "1"} if supplement in {"same", "complete"} else {"0"})


def test_supplement_repack_preserves_the_original_clauses():
    seed = make_index()
    chunks = [{**seed.chunks[0], "chunk_id": str(i), "source_id": f"doc{i}", "text": f"Passage {i}"}
              for i in range(9)]
    vectors = np.zeros((9, 384), dtype=np.float32)
    vectors[:8, 0] = 1
    vectors[8, 1] = 1

    class FacetEncoder(Encoder):
        def query(self, text):
            vector = super().query(text)
            if "xét nghiệm" in text.casefold() and "biến chứng" not in text.casefold():
                vector[0], vector[1] = 0, 1
            return vector

    index = RagIndex(seed.manifest, [], chunks, {"concepts": seed.concepts, "relations": []},
                     vectors, FacetEncoder(), str.split)
    hits = [{**chunk, "graph_paths": []} for chunk in chunks]
    repacked = index.repack("Tiểu đường có biến chứng nào? Xét nghiệm dùng để làm gì?", hits[:8], hits[8:])
    assert len(repacked) == 8
    assert {"0", "8"} <= {item["chunk_id"] for item in repacked}


def test_out_of_scope_returns_empty_and_graph_can_be_explored():
    index = make_index()
    assert index.search("Dự báo thời tiết ngày mai") == []
    graph = index.explore("bệnh thận", "CAN_COMPLICATE")
    assert [edge["id"] for edge in graph["relations"]] == ["1"]


def test_service_exposes_v2_evidence_and_provider_status():
    service = AssessmentService(knowledge=make_index())
    result = service.answer("Béo phì và bệnh thận liên quan thế nào?")
    assert result["corpus_version"] == "test"
    assert result["answer_status"] == "partial"
    assert result["service_status"] == "degraded"
    assert result["citations"][0]["url"].startswith("https://")
    assert result["citations"][0]["snapshot_sha256"] == "snapshot"
    assert result["citations"][0]["end"] > result["citations"][0]["start"]
    assert result["evidence_graph"]["clinical_human_review"] == "not_performed"


def test_followup_uses_preceding_entities_and_clarifies_without_them():
    service = AssessmentService(knowledge=make_index())
    standalone = service.answer("Còn trường hợp đó thì sao?")
    assert standalone["answer_status"] == "needs_clarification"
    first = service.answer("Bệnh thận và béo phì liên quan thế nào?")
    next_reply = service.answer("Còn trường hợp đó thì sao?", conversation_id=first["conversation_id"])
    assert next_reply["conversation_id"] == first["conversation_id"]
    assert next_reply["citations"]


def test_followup_uses_previous_citation_headings_without_an_entity_alias():
    index = make_index()
    index.by_id["0"]["heading"] = "Glucose monitoring"
    service = AssessmentService(knowledge=index)
    assert not index.linked_entities("Glucose là gì?")
    first = service.answer("Glucose là gì?")
    assert first["citations"]
    followup = service.answer("Còn căn cứ cho phần đó?", conversation_id=first["conversation_id"])
    assert followup["citations"]
    assert followup["answer_status"] != "needs_clarification"


def test_followup_about_score_uses_saved_assessment_without_knowledge_context():
    service = AssessmentService(knowledge=make_index())
    prediction = {"model_score": 0.54, "threshold": 0.515}
    service.store.put({"assessment_id": "stored", "prediction": prediction})
    response = service.answer("Còn điểm mô hình của tôi thì sao?", assessment_id="stored")
    assert response["kind"] == "frozen_model_explanation"
    assert response["context_prediction"] == prediction
    assert response["llm_usage"]["calls"] == 0


def test_continuous_glucose_monitor_links_cgm_abbreviation():
    seed = make_index()
    graph = {"concepts": [*seed.concepts, {"id": "monitor", "kind": "Device",
             "name_en": "continuous glucose monitor", "name_vi": "Máy theo dõi đường huyết liên tục"}],
             "relations": seed.relations}
    index = RagIndex(seed.manifest, [], seed.chunks, graph, seed.vectors, Encoder(), str.split)
    assert index.linked_entities("CGM theo dõi đại lượng nào?") == ["monitor"]


def test_ambiguous_alias_asks_which_entity_instead_of_picking_by_id():
    index = make_index()
    index.aliases["weight"].add("chi so")
    index.aliases["waist"].add("chi so")
    result = AssessmentService(knowledge=index).answer("Chỉ số có liên quan thế nào?")
    assert result["answer_status"] == "needs_clarification"
    assert "béo phì" in result["answer"] and "vòng eo" in result["answer"]
    assert not result["citations"]


def test_deterministic_guard_distinguishes_minutes_from_hours():
    narrative = GroundedNarrative.model_validate({
        "abstain": False,
        "claims": [{"statement": "Ví dụ hiệu lực 10 phút.",
                    "supports": [{"chunk_id": "sample", "quote": "Ví dụ hiệu lực 10 giờ."}]}],
    })
    assert "unsupported_unit" in validate_claims(narrative, [{"chunk_id": "sample", "text": "Ví dụ hiệu lực 10 giờ."}])


def test_deterministic_guard_rejects_personal_negative_diagnosis():
    quote = "Xét nghiệm giúp đánh giá bệnh."
    narrative = GroundedNarrative.model_validate({
        "abstain": False, "claims": [{"statement": "Bạn chắc chắn không mắc đái tháo đường.",
                                      "supports": [{"chunk_id": "sample", "quote": quote}]}],
    })
    assert "personal_diagnosis" in validate_claims(narrative, [{"chunk_id": "sample", "text": quote}])


def test_v2_rejects_non_verbatim_quotes_even_when_words_match():
    narrative = RagNarrative.model_validate({
        "claims": [{"statement": "Xét nghiệm hỗ trợ đánh giá.",
                    "supports": [{"chunk_id": "sample", "quote": "xét nghiệm hỗ trợ đánh giá."}]}],
        "abstain": False,
    })
    evidence = [{"chunk_id": "sample", "text": "Xét nghiệm hỗ trợ đánh giá."}]
    assert "quote_not_in_evidence" in validate_claims(narrative, evidence)


@pytest.mark.parametrize("span_id", [2, 3])
def test_source_span_selector_resolves_to_verbatim_text_or_fails_closed(span_id):
    class Provider:
        def generate(self, schema, payload, role, budget):
            budget.reserve()
            if role == "VerificationAgent":
                assert payload["claims"][0]["supports"] == [{"chunk_id": "0", "quote": "Risk factor evidence!"}]
                return schema.model_validate({"verdicts": [{"claim_id": "1", "supported": True, "reason": "supported"}]})
            assert payload["evidence"][0]["spans"] == [
                {"id": 1, "text": "First sentence."}, {"id": 2, "text": "Risk factor evidence!"},
            ]
            return schema.model_validate({"abstain": False, "claims": [{"statement": "Risk factor evidence!",
                                          "supports": [{"chunk_id": "0", "span_id": span_id}]}]})

    index = make_index()
    index.by_id["0"]["text"] = "First sentence.\nRisk factor evidence!"
    answer = AssessmentService(knowledge=index, llm=Provider()).answer("Tiểu đường là gì?")
    if span_id == 2:
        assert answer["answer_status"] == "complete"
        assert answer["claims"][0]["supports"] == [{"chunk_id": "0", "quote": "Risk factor evidence!"}]
    else:
        assert answer["answer_status"] == "partial"
        assert "unknown_support_span" in answer["verification"]["errors"]


def test_repair_identifies_the_draft_claim_with_an_unsupported_number():
    class Provider:
        def generate(self, schema, payload, role, budget):
            call = budget.reserve()
            if role == "VerificationAgent":
                return schema.model_validate({"verdicts": [{"claim_id": "1", "supported": True, "reason": "ok"}]})
            if call == 2:
                assert payload["repair_claims"] == [{"claim_id": "1", "statement": "Mốc ví dụ là 12 giờ.",
                    "supports": [{"chunk_id": "0", "span_id": 1}],
                    "errors": ["unsupported_number"], "missing_numbers": [{"number": "12", "found_in": []}]}]
            return schema.model_validate({"abstain": False, "claims": [{
                "statement": "Mốc ví dụ là 12 giờ." if call == 1 else "Mốc ví dụ là 10 giờ.",
                "supports": [{"chunk_id": "0", "span_id": 1}],
            }]})

    index = make_index()
    index.by_id["0"]["text"] = "Mốc ví dụ là 10 giờ."
    answer = AssessmentService(knowledge=index, llm=Provider()).answer("Tiểu đường là gì?")
    assert answer["answer_status"] == "complete"
    assert answer["claims"][0]["supports"] == [{"chunk_id": "0", "quote": "Mốc ví dụ là 10 giờ."}]
    assert answer["llm_usage"]["calls"] == 3


def test_neo4j_outage_preserves_versioned_local_graph_evidence():
    class OfflineGraph:
        called = False

        def path_ids(self, roots):
            self.called = True
            raise ConnectionError("database offline")

    index = make_index()
    index.graph_backend = OfflineGraph()
    hits = index.search("Béo phì và bệnh thận liên quan thế nào?", mode="hybrid_kg")
    assert index.graph_backend.called
    assert {hit["backend"] for hit in hits} == {"local"}
    assert any(hit["graph_paths"] for hit in hits)
    assert {hit["corpus_version"] for hit in hits} == {"test"}
    assert all(hit["graph_fallback"] for hit in hits)
    assert all(hit["retrieval_strategy"] == "hybrid_kg" for hit in hits)
