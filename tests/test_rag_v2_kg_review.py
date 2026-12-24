from copy import deepcopy

import pytest

from src.agents.contracts import VerificationVerdicts
from src.llm.gemini import LLMUnavailable
from src.retrieval.kg_v2 import (
    Proposals, RelationProposal, check_relation, merge_review, resume_review, review_chunk, statement,
)


CHUNK = {
    "chunk_id": "sample:0", "source_id": "sample", "start": 0, "end": 66,
    "heading": "Risk", "text": "In adults, measure waist circumference to estimate diabetes risk.",
    "url": "https://www.niddk.nih.gov/health-information/diabetes/example",
    "source_text_sha256": "source-hash", "snapshot_sha256": "snapshot-hash",
}
GRAPH = {
    "concepts": [{"id": "diabetes", "kind": "Disease", "name_en": "Diabetes"}],
    "relations": [], "rejected": [], "clinical_human_review": "not_performed",
}


class Gemini:
    def __init__(self, *, predicate="ESTIMATES_RISK", quote=None, supported=True, offline=False):
        self.predicate = predicate
        self.quote = quote or CHUNK["text"]
        self.supported = supported
        self.offline = offline
        self.calls = []

    def generate(self, schema, payload, role, budget):
        budget.reserve()
        self.calls.append(role)
        if schema == Proposals:
            return Proposals.model_validate({
                "concepts": [{"id": "waist_measure", "kind": "Measurement", "name_en": "waist circumference",
                              "name_vi": "Vòng eo"}],
                "relations": [{"head": "diabetes", "tail": "waist_measure", "predicate": self.predicate,
                               "quote": self.quote, "population": "adults"}],
            })
        if self.offline:
            raise LLMUnavailable("provider failure")
        return VerificationVerdicts.model_validate({
            "verdicts": [{"claim_id": claim["claim_id"], "supported": self.supported, "reason": "test"}
                         for claim in payload["claims"]],
        })


def test_only_independently_checked_edges_are_merged_with_exact_offsets():
    llm = Gemini()
    ledger = review_chunk(llm, CHUNK, GRAPH["concepts"])
    assert llm.calls == ["GraphExtractionAgent", "GraphVerificationAgent"]
    assert ledger["rows"][0]["review_status"] == "source_checked"
    result = merge_review(GRAPH, [CHUNK], [ledger])
    assert len(result["concepts"]) == 2
    edge, = result["relations"]
    assert edge["population"] == "adults"
    span, = edge["evidence"]
    assert span["quote"] == CHUNK["text"][span["start"]:span["end"]]
    assert edge["verification_method"] == "gemini_entailment_and_exact_source_span"
    assert len(merge_review(result, [CHUNK], [ledger])["relations"]) == 1
    assert GRAPH["relations"] == []


@pytest.mark.parametrize("llm,expected", [
    (Gemini(predicate="SUPPORTS_DIAGNOSTIC_ASSESSMENT"), "rejected"),
    (Gemini(quote="invented quote"), "rejected"),
    (Gemini(supported=False), "rejected"),
    (Gemini(offline=True), "proposed"),
])
def test_bad_or_unchecked_proposals_never_enter_serving_graph(llm, expected):
    ledger = review_chunk(llm, CHUNK, GRAPH["concepts"])
    assert ledger["rows"][0]["review_status"] == expected
    assert merge_review(GRAPH, [CHUNK], [ledger])["relations"] == []


def test_review_cannot_be_reused_after_source_changes():
    ledger = review_chunk(Gemini(), CHUNK, GRAPH["concepts"])
    changed = deepcopy(CHUNK)
    changed["text"] += " Additional text."
    with pytest.raises(ValueError, match="reviewed chunk"):
        merge_review(GRAPH, [changed], [ledger])


def test_retry_only_verifies_pending_edges_without_repeating_extraction():
    pending = review_chunk(Gemini(offline=True), CHUNK, GRAPH["concepts"])
    verifier = Gemini()
    checked = resume_review(verifier, CHUNK, GRAPH["concepts"], pending)
    assert verifier.calls == ["GraphVerificationAgent"]
    assert checked["rows"][0]["review_status"] == "source_checked"
    assert pending["rows"][0]["review_status"] == "proposed"


def test_redeclaring_existing_concept_does_not_overwrite_curated_label():
    class Provider(Gemini):
        def generate(self, schema, payload, role, budget):
            result = super().generate(schema, payload, role, budget)
            if schema is not Proposals:
                return result
            data = result.model_dump()
            data["concepts"].append({"id": "diabetes", "kind": "Disease", "name_en": "Alternate label",
                                     "name_vi": "Nhãn khác"})
            return Proposals.model_validate(data)

    ledger = review_chunk(Provider(), CHUNK, GRAPH["concepts"])
    assert ledger["rows"][0]["review_status"] == "source_checked"
    graph = merge_review(GRAPH, [CHUNK], [ledger])
    assert next(item for item in graph["concepts"] if item["id"] == "diabetes")["name_en"] == "Diabetes"


def test_risk_assertion_sent_to_verifier_states_the_direction_explicitly():
    relation = RelationProposal(head="type2", tail="gestational", predicate="HAS_RISK_FACTOR",
                                quote="A history of gestational diabetes raises the risk of type 2 diabetes.")
    concepts = {"type2": {"name_en": "type 2 diabetes"}, "gestational": {"name_en": "gestational diabetes"}}
    assert statement(relation, concepts).startswith("gestational diabetes is a risk factor for type 2 diabetes.")


def test_old_ambiguous_predicate_verdict_cannot_enter_a_new_release():
    ledger = review_chunk(Gemini(), CHUNK, GRAPH["concepts"])
    del ledger["predicate_contract_version"]
    with pytest.raises(ValueError, match="current predicate contract"):
        merge_review(GRAPH, [CHUNK], [ledger])


def test_normal_measurement_cannot_be_imported_as_a_complication_risk_factor():
    quote = "High blood glucose can damage the blood vessels in your kidneys."
    row = RelationProposal(head="glucose", tail="kidney", predicate="CAN_COMPLICATE", quote=quote)
    concepts = {"glucose": {"kind": "Measurement", "name_en": "blood glucose"},
                "kidney": {"kind": "Complication", "name_en": "kidney disease"}}
    assert check_relation(row, {**CHUNK, "text": quote}, concepts) == "invalid_relation_type"


def test_rechecking_uses_one_independent_verdict_and_retains_original_ledger():
    old = review_chunk(Gemini(), CHUNK, GRAPH["concepts"])
    verifier = Gemini(supported=False)
    new = resume_review(verifier, CHUNK, GRAPH["concepts"], old, recheck=True)
    assert verifier.calls == ["GraphVerificationAgent"]
    assert new["rows"][0]["review_status"] == "rejected"
    assert old["rows"][0]["review_status"] == "source_checked"
