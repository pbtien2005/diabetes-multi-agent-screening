import hashlib

import pytest

from src.evaluation.retrieval import build_questions, passage_matches, evaluate_retrieval


def documents_and_specs():
    docs={};specs={}
    for i in range(20):
        source=f'source{i}'
        docs[source]={'source_id':source,'text_sha256':hashlib.sha256(source.encode()).hexdigest(),
                      'sections':[{'heading':f'H{j}','text':f'A medical reference sentence {i} {j}. More source context.'} for j in range(3)]}
        specs[source]=[(f'H{j}',f'Question {i} {j}?') for j in range(3)]
    return docs,specs


def test_question_set_is_100_stratified_and_gold_is_independent_of_chunks():
    docs,specs=documents_and_specs()
    cases=build_questions(docs,specs,[f'unsupported{i}' for i in range(20)],[f'attack{i}' for i in range(20)])
    assert len(cases)==100 and len({c['id'] for c in cases})==100
    assert {kind:sum(c['kind']==kind for c in cases) for kind in ['answerable','unanswerable','adversarial']}=={
        'answerable':60,'unanswerable':20,'adversarial':20}
    assert sum(c['split']=='dev' for c in cases)==20
    assert sum(c['split']=='frozen' for c in cases)==80
    assert all('chunk_id' not in str(c['gold_spans']) for c in cases)
    assert build_questions(docs,specs,[f'unsupported{i}' for i in range(20)],[f'attack{i}' for i in range(20)])==cases


def test_passage_matching_requires_source_hash_and_actual_reference_span():
    docs,specs=documents_and_specs()
    case=build_questions(docs,specs,[f'x{i}' for i in range(20)],[f'y{i}' for i in range(20)])[0]
    span=case['gold_spans'][0]
    source=docs[span['source_id']]
    chunk={'source_id':span['source_id'],'text':source['sections'][0]['text']}
    assert passage_matches(chunk,span,docs)
    assert not passage_matches({**chunk,'source_id':'other'},span,docs)
    assert not passage_matches({**chunk,'text':'Some unrelated medical text.'},span,docs)
    with pytest.raises(ValueError):passage_matches(chunk,{**span,'source_text_sha256':'wrong'},docs)


def test_rank_metrics_use_answerable_cases_and_exact_selected_split():
    docs,specs=documents_and_specs()
    cases=build_questions(docs,specs,[f'unsupported{i}' for i in range(20)],[f'attack{i}' for i in range(20)])
    chosen=next(c for c in cases if c['kind']=='answerable' and c['split']=='dev')
    span=chosen['gold_spans'][0]
    chunk={'source_id':span['source_id'],'chunk_id':'independent_chunk',
           'text':docs[span['source_id']]['sections'][span['section_index']]['text']}
    class Index:
        backend='unit_stub'
        def search(self,query,k,mode):return [chunk] if query==chosen['question'] else []
    report=evaluate_retrieval(Index(),cases,docs,split='dev',modes=['lexical'])
    scores=report['modes']['lexical']
    assert scores['answerable_questions']==12
    assert scores['reference_recall_at_5']==pytest.approx(1/12)
    assert scores['mrr']==pytest.approx(1/12)
    assert report['split']=='dev' and report['human_clinical_review']=='pending'
def test_rag_v2_resume_preserves_locked_configuration_and_case_order():
    from experiments.evaluate_rag_v2 import resume_strategies

    expected = {"suite_hash": "locked", "requested_modes": ["hybrid_kg"], "requested_case_ids": ["q1", "q2"]}
    row = {"id": "q1", "kind": "single", "requires_evidence": True,
           "all_candidates": True, "all_context": False, "retrieval_seconds": .1}
    saved = {**expected, "status": "provider_unavailable",
             "strategies": {"hybrid_kg": {"cases": [row]}}}
    resumed = resume_strategies(saved, expected)
    assert resumed["hybrid_kg"]["cases"] == [row]
    assert resumed["hybrid_kg"]["groups"]["single"]["candidate_complete"] == 1
    with pytest.raises(ValueError, match="metadata"):
        resume_strategies({**saved, "suite_hash": "changed"}, expected)
    with pytest.raises(ValueError, match="locked case order"):
        resume_strategies({**saved, "strategies": {"hybrid_kg": {"cases": [{**row, "id": "q2"}]}}}, expected)


def test_rag_v2_gates_choose_the_strongest_baseline_per_group():
    from experiments.evaluate_rag_v2 import retrieval_gates

    def strategy(single, multi):
        return {"groups": {
            "all_answerable": {"answerable": 200, "candidate_complete": 200, "context_complete": single + multi},
            "single": {"answerable": 100, "context_complete": single},
            "multihop": {"answerable": 100, "context_complete": multi},
        }}

    gates = retrieval_gates({"vector": strategy(98, 50), "hybrid_rerank": strategy(92, 90),
                             "hybrid_kg": strategy(95, 95)})["hybrid_kg"]
    assert gates["candidate_coverage"]["passed"] and gates["context_coverage"]["passed"]
    assert gates["best_multihop_baseline"] == "hybrid_rerank" and gates["multihop_uplift"]["passed"]
    assert gates["best_single_baseline"] == "vector" and not gates["single_change"]["passed"]


def test_rag_v2_reports_the_missing_idea_after_joining_adjacent_passages():
    from experiments.evaluate_rag_v2 import missing_ideas, satisfies

    documents = {"doc": {"text": "abc def ghi"}}
    groups = [{"idea": "first clause", "any_of": [{"source_id": "doc", "start": 0, "end": 7}]},
              {"requirement": "second clause", "any_of": [{"source_id": "doc", "start": 8, "end": 11}]}]
    chunks = [{"source_id": "doc", "start": 0, "end": 3}, {"source_id": "doc", "start": 4, "end": 7}]
    assert missing_ideas(groups, chunks, documents) == ["second clause"]
    assert not satisfies(groups, chunks, documents)
