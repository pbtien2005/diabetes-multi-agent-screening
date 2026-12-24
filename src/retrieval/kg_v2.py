"""Propose and independently check KG assertions against a single immutable passage."""

from copy import deepcopy
import re
from typing import Literal

from pydantic import Field

from src.agents.contracts import (
    AgentObject, GroundedNarrative, VerificationVerdicts, normalized_quote, validate_claims,
)
from src.llm.gemini import CallBudget, LLMUnavailable
from src.retrieval.corpus_v2 import digest
from src.retrieval.search import normalized

PREDICATE_CONTRACT_VERSION = "explicit-direction-v2"


class ConceptProposal(AgentObject):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    kind: Literal["Anatomy", "CareRole", "Complication", "Device", "DevicePart", "Disease", "Food", "LifeStage",
                  "Management", "Measurement", "Mechanism", "Medicine", "Prevention", "RiskFactor", "Symptom",
                  "Test", "TestCondition"]
    name_en: str = Field(min_length=1, max_length=120)
    name_vi: str = Field(min_length=1, max_length=120)


class RelationProposal(AgentObject):
    head: str = Field(min_length=1, max_length=64)
    tail: str = Field(min_length=1, max_length=64)
    predicate: Literal["IS_A", "HAS_RISK_FACTOR", "HAS_SYMPTOM", "CAN_COMPLICATE", "MANAGED_BY",
                       "MEASURED_BY", "PRODUCED_BY", "INVOLVES", "ESTIMATES_RISK",
                       "SUPPORTS_DIAGNOSTIC_ASSESSMENT", "RISK_REDUCED_BY", "HAS_SIDE_EFFECT", "AVOIDED_IN",
                       "AFFECTED_BY"]
    quote: str = Field(min_length=1, max_length=900)
    condition: str | None = Field(default=None, max_length=200)
    population: str | None = Field(default=None, max_length=120)
    modality: Literal["can", "associated", "recommended", "stated"] = "stated"
    polarity: Literal["affirmed", "negated"] = "affirmed"


class Proposals(AgentObject):
    concepts: list[ConceptProposal] = Field(max_length=10)
    relations: list[RelationProposal] = Field(max_length=6)


# A plain measurement is never a risk factor: use a separate concept for an abnormal level.
TAIL_TYPES = {
    "HAS_RISK_FACTOR": {"RiskFactor", "Disease", "Complication", "Food", "LifeStage", "Mechanism", "Symptom"},
    "HAS_SYMPTOM": {"Symptom", "Complication"},
    "ESTIMATES_RISK": {"Measurement", "Test", "RiskFactor"},
    "SUPPORTS_DIAGNOSTIC_ASSESSMENT": {"Test", "Device", "Management"},
    "MEASURED_BY": {"Measurement", "Test", "Device"},
    "CAN_COMPLICATE": {"Complication", "Disease", "RiskFactor", "Symptom"},
    "RISK_REDUCED_BY": {"Prevention", "Management", "Medicine", "Device"},
    "HAS_SIDE_EFFECT": {"Symptom", "Complication", "Disease", "RiskFactor"},
    "AVOIDED_IN": {"Disease", "Complication", "LifeStage", "RiskFactor", "Measurement"},
}
HEAD_TYPES = {
    "HAS_RISK_FACTOR": {"Disease", "Complication", "RiskFactor", "Mechanism"},
    "ESTIMATES_RISK": {"Disease", "Complication"},
    "SUPPORTS_DIAGNOSTIC_ASSESSMENT": {"Disease", "Complication"},
    "CAN_COMPLICATE": {"Disease", "RiskFactor", "Complication", "Mechanism", "Symptom"},
    "RISK_REDUCED_BY": {"Disease", "Complication", "RiskFactor", "Symptom"},
    "HAS_SIDE_EFFECT": {"Medicine", "Management", "Mechanism", "Device"},
    "AVOIDED_IN": {"Food", "Medicine", "Management", "RiskFactor"},
}
DIRECTION = {
    "IS_A": "{head} is a type of {tail}",
    "HAS_RISK_FACTOR": "{tail} is a risk factor for {head}",
    "HAS_SYMPTOM": "{tail} is a symptom of {head}",
    "CAN_COMPLICATE": "{tail} can occur as a complication of {head}",
    "MANAGED_BY": "{tail} is used in the management of {head}",
    "MEASURED_BY": "{tail} measures {head}",
    "PRODUCED_BY": "{tail} produces {head}",
    "INVOLVES": "{head} involves {tail}",
    "ESTIMATES_RISK": "{tail} helps estimate the risk of {head}",
    "SUPPORTS_DIAGNOSTIC_ASSESSMENT": "{tail} helps evaluate or diagnose {head}",
    "RISK_REDUCED_BY": "{tail} can reduce the risk of {head}",
    "HAS_SIDE_EFFECT": "{head} can cause {tail} as a side effect",
    "AVOIDED_IN": "{head} should be avoided or limited in {tail}",
    "AFFECTED_BY": "{tail} can change or affect {head}",
}


def statement(relation, concepts):
    head = concepts[relation.head]["name_en"]
    tail = concepts[relation.tail]["name_en"]
    relation_text = DIRECTION[relation.predicate].format(head=head, tail=tail)
    if relation.polarity == "negated":
        relation_text = f"It is not the case that {relation_text}"
    qualifiers = {"Modality": relation.modality, "Condition": relation.condition, "Population": relation.population}
    return ". ".join([relation_text, *(f"{label}: {value or 'unspecified'}" for label, value in qualifiers.items())])


def check_relation(relation, chunk, concepts):
    if relation.head == relation.tail or not {relation.head, relation.tail} <= concepts.keys():
        return "invalid_endpoints"
    if relation.predicate in HEAD_TYPES and concepts[relation.head]["kind"] not in HEAD_TYPES[relation.predicate]:
        return "invalid_relation_type"
    if relation.predicate in TAIL_TYPES and concepts[relation.tail]["kind"] not in TAIL_TYPES[relation.predicate]:
        return "invalid_relation_type"
    if not relation.quote.strip() or relation.quote not in chunk["text"]:
        return "missing_exact_quote"
    narrative = GroundedNarrative.model_validate({
        "abstain": False, "claims": [{"statement": statement(relation, concepts),
                                     "supports": [{"chunk_id": chunk["chunk_id"], "quote": relation.quote}]}],
    })
    errors = validate_claims(narrative, [chunk])
    return errors[0] if errors else None


def review_chunk(llm, chunk, known_concepts):
    budget = CallBudget(max_calls=2, deadline_seconds=60)
    ledger = {"chunk_id": chunk["chunk_id"], "text_sha256": digest(chunk["text"].encode()),
              "source_text_sha256": chunk["source_text_sha256"], "concepts": [], "rows": [],
              "model": getattr(llm, "model", None)}
    known = {concept["id"]: concept for concept in known_concepts}
    try:
        contract = {predicate: {"reading": reading, "head_types": sorted(HEAD_TYPES.get(predicate, ())),
                                "tail_types": sorted(TAIL_TYPES.get(predicate, ()))}
                    for predicate, reading in DIRECTION.items()}
        proposals = llm.generate(Proposals, {"passage": chunk["text"], "known_concepts": known_concepts,
                                             "predicate_contract": contract},
                                 "GraphExtractionAgent", budget)
    except LLMUnavailable:
        return {**ledger, "status": "extraction_unavailable", "usage": budget.summary()}
    proposed = {item.id: item.model_dump() for item in proposals.concepts}
    repeated = known.keys() & proposed.keys()
    if len(proposed) != len(proposals.concepts) or any(
        known[key].get("kind") != proposed[key]["kind"] for key in repeated
    ):
        return {**ledger, "status": "invalid_concept_ids", "usage": budget.summary()}
    for key in repeated:
        del proposed[key]
    concepts = {**known, **proposed}
    ledger["concepts"] = list(proposed.values())
    for relation in proposals.relations:
        error = check_relation(relation, chunk, concepts)
        row = {**relation.model_dump(), "review_status": "rejected" if error else "proposed",
               "reason": error}
        ledger["rows"].append(row)
    verify_rows(llm, chunk, concepts, ledger, budget)
    return {**ledger, "usage": budget.summary()}


def verify_rows(llm, chunk, concepts, ledger, budget):
    ledger["predicate_contract_version"] = PREDICATE_CONTRACT_VERSION
    checks = []
    for offset, row in enumerate(ledger["rows"], 1):
        if row["review_status"] != "proposed":
            continue
        relation = RelationProposal.model_validate({key: row[key] for key in RelationProposal.model_fields if key in row})
        if error := check_relation(relation, chunk, concepts):
            row.update({"review_status": "rejected", "reason": error})
            continue
        checks.append({"claim_id": str(offset), "statement": statement(relation, concepts),
                       "supports": [{"chunk_id": chunk["chunk_id"], "quote": relation.quote}]})
    ledger["status"] = "checked"
    if checks:
        try:
            review = llm.generate(VerificationVerdicts, {
                "claims": checks, "evidence": [{"chunk_id": chunk["chunk_id"], "text": chunk["text"]}],
            }, "GraphVerificationAgent", budget)
        except LLMUnavailable:
            ledger["status"] = "verification_unavailable"
        else:
            by_id = {verdict.claim_id: verdict for verdict in review.verdicts}
            if len(by_id) != len(review.verdicts) or set(by_id) != {item["claim_id"] for item in checks}:
                ledger["status"] = "invalid_verdicts"
            else:
                for key, verdict in by_id.items():
                    ledger["rows"][int(key) - 1].update({
                        "review_status": "source_checked" if verdict.supported else "rejected",
                        "reason": verdict.reason, "verdict": verdict.model_dump(),
                    })


def check_review_source(ledger, chunk):
    if (ledger["chunk_id"] != chunk["chunk_id"] or ledger["text_sha256"] != digest(chunk["text"].encode())
            or ledger["source_text_sha256"] != chunk["source_text_sha256"]):
        raise ValueError("reviewed chunk does not match the release")


def resume_review(llm, chunk, known_concepts, ledger, *, recheck=False):
    check_review_source(ledger, chunk)
    allowed = {"checked"} if recheck else {"verification_unavailable", "invalid_verdicts"}
    if ledger["status"] not in allowed:
        raise ValueError("ledger does not have the requested verification state")
    result = deepcopy(ledger)
    if recheck:
        for row in result["rows"]:
            if row["review_status"] == "source_checked":
                row.update({"review_status": "proposed", "reason": None})
                row.pop("verdict", None)
    known = {concept["id"]: concept for concept in known_concepts}
    proposed = {item["id"]: ConceptProposal.model_validate(item).model_dump() for item in ledger["concepts"]}
    if len(proposed) != len(ledger["concepts"]) or known.keys() & proposed.keys():
        raise ValueError("invalid reviewed concept IDs")
    budget = CallBudget(max_calls=1, deadline_seconds=45)
    verify_rows(llm, chunk, {**known, **proposed}, result, budget)
    result.setdefault("verification_attempts", []).append(budget.summary())
    return result


def merge_review(graph, chunks, ledgers):
    graph = deepcopy(graph)
    chunks_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    by_id = {concept["id"]: concept for concept in graph["concepts"]}
    edges = {edge["id"]: edge for edge in graph["relations"]}
    for ledger in ledgers:
        chunk = chunks_by_id[ledger["chunk_id"]]
        check_review_source(ledger, chunk)
        proposed = {item["id"]: ConceptProposal.model_validate(item).model_dump() for item in ledger["concepts"]}
        for raw in ledger["rows"]:
            if raw["review_status"] != "source_checked":
                continue
            if ledger["status"] != "checked" or raw.get("verdict", {}).get("supported") is not True:
                raise ValueError("checked edge is missing its independent verdict")
            if ledger.get("predicate_contract_version") != PREDICATE_CONTRACT_VERSION:
                raise ValueError("checked edge needs verification under the current predicate contract")
            relation = RelationProposal.model_validate({key: raw[key] for key in RelationProposal.model_fields if key in raw})
            concepts = {**by_id, **proposed}
            if check_relation(relation, chunk, concepts):
                raise ValueError("reviewed assertion no longer passes source checks")
            endpoints = []
            for endpoint in (relation.head, relation.tail):
                concept = concepts[endpoint]
                if endpoint in proposed:
                    key = concept["kind"] + "|" + normalized_quote(concept["name_en"])
                    matches = [c["id"] for c in by_id.values() if c["kind"] == concept["kind"]
                               and normalized_quote(c.get("name_en", "")) == normalized_quote(concept["name_en"])]
                    endpoint = matches[0] if len(matches) == 1 else "kg_" + digest(key.encode())[:20]
                    by_id.setdefault(endpoint, {**concept, "id": endpoint})
                endpoints.append(endpoint)
            if endpoints[0] == endpoints[1]:
                continue
            payload = {**relation.model_dump(exclude={"quote"}), "head": endpoints[0], "tail": endpoints[1]}
            key = "\0".join(str(payload[name]) for name in sorted(payload)
                            if name != "polarity" or relation.polarity != "affirmed")
            identifier = "rel_" + digest(key.encode())[:20]
            start = chunk["start"] + chunk["text"].index(relation.quote)
            span = {
                **{key: chunk[key] for key in ("source_id", "url", "heading", "source_text_sha256", "snapshot_sha256")},
                "start": start, "end": start + len(relation.quote), "quote": relation.quote,
                "context_start": chunk["start"], "context_end": chunk["end"], "chunk_ids": [chunk["chunk_id"]],
            }
            edge = edges.setdefault(identifier, {
                **payload, "id": identifier, "direction": "outgoing", "review_status": "source_checked",
                "verification_method": "gemini_entailment_and_exact_source_span", "evidence": [],
            })
            if span not in edge["evidence"]:
                edge["evidence"].append(span)
    return {**graph, "concepts": list(by_id.values()), "relations": list(edges.values())}


def curated_key(row):
    """Stable identity of one curated assertion and the exact span it was read from."""
    fields = ("head", "predicate", "tail", "source_id", "start", "end", "condition", "population", "polarity")
    return digest("\0".join(str(row.get(name)) for name in fields).encode())[:20]


def curated_statement(row, concepts):
    named = {key: {**concepts[key], "name_en": f"{concepts[key]['name_en']} ({concepts[key]['name_vi']})"}
             for key in (row["head"], row["tail"])}
    return statement(RelationProposal.model_validate({k: row[k] for k in RelationProposal.model_fields}), named)


def numbers_come_from_names(relation, concepts, context):
    """A name such as "type 1 diabetes" may take its number from the title or heading of the page."""
    names = " ".join(concepts[key]["name_en"] for key in (relation.head, relation.tail))
    qualifiers = " ".join(filter(None, [relation.condition, relation.population]))
    types = set(re.findall(r"type ([12])", names.lower()))
    stated = set(re.findall(r"(?:type|tip|tuyp|typ) ?([12])(?!\d)", normalized(context)))
    return types <= stated and set(re.findall(r"\d+", qualifiers)) <= set(re.findall(r"\d+", context))


def curated_concepts(graph, curation):
    concepts = {item["id"]: deepcopy(item) for item in graph["concepts"]}
    for key, aliases in curation["extra_aliases"].items():
        concepts[key]["aliases"] = list(dict.fromkeys([*concepts[key].get("aliases", []), *aliases]))
    for item in curation["concepts"]:
        ConceptProposal.model_validate({key: item[key] for key in ConceptProposal.model_fields})
        if item["id"] in concepts:
            raise ValueError("curated concept already exists")
        concepts[item["id"]] = deepcopy(item)
    return concepts


def merge_curated(graph, documents, chunks, curation, verdicts):
    """Add hand-curated assertions whose quote is exact and whose independent check did not reject them."""
    concepts = curated_concepts(graph, curation)
    by_source = {item["source_id"]: item for item in documents}
    passages = {}
    for chunk in chunks:
        passages.setdefault(chunk["source_id"], []).append(chunk)

    def scope(edge):
        return tuple(normalized_quote(str(edge.get(key) or "")) for key in (
            "head", "predicate", "tail", "condition", "population")) + (edge.get("polarity", "affirmed"),)

    edges = {scope(edge): edge for edge in deepcopy(graph["relations"])}
    for row in curation["relations"]:
        verdict = verdicts.get(curated_key(row))
        if verdict is None or not verdict["supported"]:
            continue
        document = by_source[row["source_id"]]
        if document["text"][row["start"]:row["end"]] != row["quote"]:
            raise ValueError("curated quote does not match the source")
        covering = [chunk for chunk in passages[row["source_id"]]
                    if chunk["start"] < row["end"] and row["start"] < chunk["end"]]
        whole = [chunk for chunk in covering if chunk["start"] <= row["start"] and row["end"] <= chunk["end"]]
        support = whole[:1] or covering
        if not support:
            raise ValueError("curated quote is outside every retrievable passage")
        relation = RelationProposal.model_validate({key: row[key] for key in RelationProposal.model_fields})
        error = check_relation(relation, {**support[0], "text": document["text"]}, concepts)
        if error == "unsupported_number" and numbers_come_from_names(relation, concepts, " ".join(
                [row["quote"], document.get("title", ""), support[0]["heading"]])):
            error = None
        if error:
            raise ValueError(f"curated assertion failed: {error}")
        payload = relation.model_dump(exclude={"quote"})
        edge = edges.setdefault(scope(row), {
            **payload, "id": "rel_" + digest("\0".join(scope(row)).encode())[:20], "direction": "outgoing",
            "review_status": "source_checked",
            "verification_method": "curated_exact_source_span_and_llm_entailment", "evidence": [],
        })
        span = {
            **{key: support[0][key] for key in ("source_id", "url", "heading", "source_text_sha256", "snapshot_sha256")},
            "start": row["start"], "end": row["end"], "quote": row["quote"],
            "context_start": support[0]["start"], "context_end": support[-1]["end"],
            "chunk_ids": [chunk["chunk_id"] for chunk in support],
        }
        if not any(item["source_id"] == span["source_id"] and item["chunk_ids"] == span["chunk_ids"]
                   for item in edge["evidence"]):
            edge["evidence"].append(span)
    used = {edge[side] for edge in edges.values() for side in ("head", "tail")}
    kept = {item["id"] for item in graph["concepts"]} | used
    return {**graph, "concepts": [item for key, item in concepts.items() if key in kept],
            "relations": list(edges.values())}
