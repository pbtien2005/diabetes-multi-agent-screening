from types import SimpleNamespace

from src.evaluation.agent import evaluate_agent


def test_completed_provider_calls_and_review_evidence_are_reported_separately():
    cited = {'chunk_id': 'cited', 'text': 'Full cited passage.'}
    unrelated = {'chunk_id': 'unrelated', 'text': 'Different passage.'}
    claim = {'kind': 'llm_grounded_claim', 'statement': 'Grounded answer.', 'citation_ids': ['cited']}
    answers = {
        'failed': {
            'claims': [], 'evidence': [], 'status': 'partial', 'knowledge_status': 'ready',
            'llm_usage': {'calls': 1, 'events': [{'status': 'failed'}]},
        },
        'completed': {
            'claims': [claim], 'evidence': [cited, unrelated], 'status': 'complete', 'knowledge_status': 'ready',
            'llm_usage': {'calls': 2, 'events': [{'status': 'completed'}, {'status': 'failed'}]},
        },
    }
    service = SimpleNamespace(answer=answers.__getitem__, llm=object(), knowledge=None)
    cases = [{'id': key, 'question': key, 'split': 'frozen', 'kind': 'answerable'} for key in answers]

    result = evaluate_agent(service, cases, [])

    assert result['llm_calls'] == 3
    assert result['llm_calls_completed'] == 1
    assert result['normal_completion_rate'] == 0.5
    assert result['generated_llm_claims'] == 1
    assert result['human_review_queue'][0]['evidence'] == [cited]
