from copy import deepcopy

import pytest

from src.retrieval.kg_v2 import curated_key, merge_curated
from src.ui.graph import RELATION_LABELS
from src.retrieval.kg_v2 import DIRECTION

TEXT = "Metformin helps the liver. Metformin may cause nausea. Avoid sugary drinks with diabetes."
DOCUMENT = {"source_id": "sample", "text": TEXT}
CHUNKS = [{"chunk_id": f"sample:{number}", "source_id": "sample", "start": start, "end": end, "text": TEXT[start:end],
           "heading": "Medicines", "url": "https://www.niddk.nih.gov/health-information/diabetes/example",
           "source_text_sha256": "source", "snapshot_sha256": "snapshot"}
          for number, (start, end) in enumerate([(0, 53), (54, len(TEXT))])]
GRAPH = {"concepts": [{"id": "diabetes", "kind": "Disease", "name_en": "diabetes", "name_vi": "Đái tháo đường"}],
         "relations": [], "rejected": [], "clinical_human_review": "not_performed"}
CONCEPTS = [
    {"id": "metformin", "kind": "Medicine", "name_en": "metformin", "name_vi": "Metformin", "aliases": []},
    {"id": "nausea", "kind": "Symptom", "name_en": "nausea", "name_vi": "Buồn nôn", "aliases": []},
    {"id": "sweet_drinks", "kind": "Food", "name_en": "sugary drinks", "name_vi": "Nước ngọt", "aliases": []},
]


def row(head, predicate, tail, quote, **extra):
    start = TEXT.index(quote)
    return {"head": head, "predicate": predicate, "tail": tail, "source_id": "sample", "start": start,
            "end": start + len(quote), "quote": quote, "condition": None, "population": None,
            "modality": "stated", "polarity": "affirmed", **extra}


SIDE_EFFECT = row("metformin", "HAS_SIDE_EFFECT", "nausea", "Metformin may cause nausea.")
AVOIDED = row("sweet_drinks", "AVOIDED_IN", "diabetes", "Avoid sugary drinks with diabetes.")


def merge(rows, supported=True, graph=GRAPH):
    curation = {"extra_aliases": {"diabetes": ["tiểu đường"]}, "concepts": CONCEPTS, "relations": rows}
    verdicts = {curated_key(item): {"supported": supported} for item in rows}
    return merge_curated(graph, [DOCUMENT], CHUNKS, curation, verdicts)


def test_side_effects_and_foods_to_avoid_point_to_the_exact_passage():
    result = merge([SIDE_EFFECT, AVOIDED])
    first, second = result["relations"]
    assert [first["evidence"][0]["chunk_ids"], second["evidence"][0]["chunk_ids"]] == [["sample:0"], ["sample:1"]]
    for edge in (first, second):
        span = edge["evidence"][0]
        assert TEXT[span["start"]:span["end"]] == span["quote"]
        assert edge["review_status"] == "source_checked"
    assert result["concepts"][0]["aliases"] == ["tiểu đường"]
    assert "aliases" not in GRAPH["concepts"][0]


def test_rejected_or_unchecked_assertions_never_reach_the_graph():
    result = merge([SIDE_EFFECT], supported=False)
    assert result["relations"] == []
    assert [item["id"] for item in result["concepts"]] == ["diabetes"]
    curation = {"extra_aliases": {}, "concepts": CONCEPTS, "relations": [SIDE_EFFECT]}
    assert merge_curated(GRAPH, [DOCUMENT], CHUNKS, curation, {})["relations"] == []


def test_a_changed_span_needs_a_new_verdict():
    assert curated_key(SIDE_EFFECT) != curated_key({**SIDE_EFFECT, "start": SIDE_EFFECT["start"] + 1})
    assert curated_key(SIDE_EFFECT) != curated_key({**SIDE_EFFECT, "polarity": "negated"})


def test_the_same_fact_from_another_passage_becomes_evidence_of_one_edge():
    graph = merge([SIDE_EFFECT])
    edge = deepcopy(graph["relations"][0])
    edge["evidence"][0].update(source_id="older", chunk_ids=["older:0"])
    base = {**GRAPH, "relations": [edge]}
    merged, = merge([SIDE_EFFECT], graph=base)["relations"]
    assert [span["source_id"] for span in merged["evidence"]] == ["older", "sample"]


def test_quotes_that_do_not_match_and_wrong_types_stop_the_build():
    with pytest.raises(ValueError, match="does not match"):
        merge([{**SIDE_EFFECT, "quote": "Metformin never causes nausea."}])
    with pytest.raises(ValueError, match="invalid_relation_type"):
        merge([row("sweet_drinks", "HAS_SIDE_EFFECT", "nausea", "Metformin may cause nausea.")])


def test_every_relation_type_has_a_label_in_the_app():
    assert set(DIRECTION) == set(RELATION_LABELS)
