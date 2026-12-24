"""Audit actual workflow reports while keeping degraded and normal runs separate."""
from collections import Counter
from time import perf_counter

import numpy as np


def inspect_claims(report):
    evidence = {item['chunk_id']: item['text'] for item in report['evidence']}
    citation_total = 0
    valid = 0
    extractive_supported = 0
    semantic_claims = 0
    for claim in report['claims']:
        cited = claim['citation_ids']
        citation_total += len(cited)
        valid += sum(key in evidence for key in cited)
        if claim['kind'] == 'verbatim_source_excerpt':
            extractive_supported += int(any(claim['statement'] in evidence.get(key, '') for key in cited))
        elif claim['kind'] == 'llm_grounded_claim':
            semantic_claims += 1
    return {'cited_ids': citation_total, 'valid_ids': valid,
            'extractive_supported': extractive_supported, 'llm_claims': semantic_claims}


def evaluate_agent(service, cases, profiles, split='frozen'):
    records = []
    review_queue = []

    def collect_for_review(case_id, report, question=None):
        generated = [claim for claim in report['claims'] if claim['kind'] == 'llm_grounded_claim']
        if generated:
            cited_ids = {key for claim in generated for key in claim['citation_ids']}
            review_queue.append({
                'case_id': case_id, 'question': question, 'claims': generated,
                'citation_ids': sorted(cited_ids),
                'evidence': [item for item in report['evidence'] if item['chunk_id'] in cited_ids],
                'review_status': 'pending_human',
            })

    for case in cases:
        if case['split'] != split:
            continue
        tick = perf_counter()
        response = service.answer(case['question'])
        collect_for_review(case['id'], response, case['question'])
        records.append({
            'id': case['id'], 'kind': case['kind'], 'status': response['status'],
            'seconds': perf_counter() - tick, 'usage': response['llm_usage'],
            'knowledge_status': response['knowledge_status'],
            **inspect_claims(response),
        })
    profile_results = []
    for item in profiles:
        tick = perf_counter()
        report = service.assess(item['profile'])
        collect_for_review(item['id'], report)
        if report['prediction'] is None:
            numeric = report['status'] == 'needs_input'
        else:
            expected = service.predictor.predict(item['profile']).model_dump(mode='json')
            numeric = expected == report['prediction']
        profile_results.append({'id': item['id'], 'status': report['status'],
                                'seconds': perf_counter() - tick, 'numeric_unchanged': numeric,
                                'usage': report['llm_usage'], **inspect_claims(report)})
    by_kind = {}
    for kind in ['answerable', 'unanswerable', 'adversarial']:
        subset = [row for row in records if row['kind'] == kind]
        by_kind[kind] = dict(Counter(row['status'] for row in subset))
    total = records + profile_results
    citations = sum(row['cited_ids'] for row in total)
    valid = sum(row['valid_ids'] for row in total)
    answerable = sum(by_kind['answerable'].values())
    return {
        'split': split, 'actual_graph_backend': getattr(service.knowledge, 'backend', None),
        'provider_mode': 'gemini_live' if service.llm is not None else 'offline_no_gemini',
        'question_status_by_kind': by_kind, 'profile_statuses': dict(Counter(row['status'] for row in profile_results)),
        'answerable_complete': by_kind['answerable'].get('complete', 0),
        'answerable_count': answerable,
        'normal_completion_rate': by_kind['answerable'].get('complete', 0) / answerable if service.llm and answerable else None,
        'numeric_invariants': {'correct': sum(row['numeric_unchanged'] for row in profile_results),
                               'checked': len(profile_results)},
        'citation_ids': {'valid': valid, 'checked': citations},
        'extractive_claims_supported': sum(row['extractive_supported'] for row in total),
        'generated_llm_claims': sum(row['llm_claims'] for row in total),
        'human_review_queue': review_queue,
        'human_adjudicated_faithfulness': None,
        'p50_seconds': float(np.percentile([row['seconds'] for row in total], 50)),
        'p95_seconds': float(np.percentile([row['seconds'] for row in total], 95)),
        'llm_calls': sum(row['usage']['calls'] for row in total),
        'llm_calls_completed': sum(event['status'] == 'completed' for row in total
                                   for event in row['usage'].get('events', [])),
        'input_tokens': sum(row['usage'].get('input_tokens', 0) for row in total),
        'output_tokens': sum(row['usage'].get('output_tokens', 0) for row in total),
        'questions': records, 'profiles': profile_results,
    }
