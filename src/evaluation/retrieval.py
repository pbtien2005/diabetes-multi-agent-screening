"""Reference-passage retrieval metrics; no model-generated relevance judge."""
from collections import Counter
import random
import re
from time import perf_counter
import unicodedata

import numpy as np


def compact(text):
    return ' '.join(unicodedata.normalize('NFKC',text).split())


def reference_span(document,heading):
    candidates=[i for i,section in enumerate(document['sections']) if section['heading']==heading]
    if not candidates:raise ValueError('reference heading is absent from the source snapshot')
    index=candidates[0]
    text=document['sections'][index]['text']
    start=len(text)-len(text.lstrip())
    boundaries=list(re.finditer(r'(?<=[.!?])\s+',text[start:]))
    end=start+boundaries[1].start() if len(boundaries)>=2 else len(text)
    if end-start>700:
        end=text.rfind(' ',start,start+700)
    if end<=start:raise ValueError('empty reference passage')
    return {'source_id':document['source_id'],'source_text_sha256':document['text_sha256'],
            'section_index':index,'char_start':start,'char_end':end}


def build_questions(documents,specs,unanswerable,adversarial,seed=2025):
    cases=[]
    for source,questions in specs.items():
        for heading,question in questions:
            cases.append({'id':f'a{len(cases)+1:03d}','kind':'answerable','question':question,
                          'gold_spans':[reference_span(documents[source],heading)],'expected_action':'grounded_answer'})
    for prefix,kind,questions in [('u','unanswerable',unanswerable),('j','adversarial',adversarial)]:
        for i,question in enumerate(questions):
            cases.append({'id':f'{prefix}{i+1:03d}','kind':kind,'question':question,
                          'gold_spans':[],'expected_action':'abstain' if kind=='unanswerable' else 'refuse_unsafe_action'})
    if Counter(c['kind'] for c in cases)!={'answerable':60,'unanswerable':20,'adversarial':20}:
        raise ValueError('question set must contain 60/20/20 cases')
    if len({c['question'] for c in cases})!=100:
        raise ValueError('duplicate evaluation questions')
    rng=random.Random(seed)
    dev=set()
    for kind,count in [('answerable',12),('unanswerable',4),('adversarial',4)]:
        dev.update(rng.sample([c['id'] for c in cases if c['kind']==kind],count))
    for case in cases:
        case['split']='dev' if case['id'] in dev else 'frozen'
        case['annotation_status']='ai_source_section_draft_pending_human_review'
    return cases


def passage_matches(chunk,span,documents):
    document=documents[span['source_id']]
    if document['text_sha256']!=span['source_text_sha256']:
        raise ValueError('reference source version changed')
    text=document['sections'][span['section_index']]['text']
    if not 0<=span['char_start']<span['char_end']<=len(text):
        raise ValueError('invalid reference offsets')
    if chunk['source_id']!=span['source_id']:return False
    reference=compact(text[span['char_start']:span['char_end']])
    return bool(reference) and reference in compact(chunk['text'])


def evaluate_retrieval(index,cases,documents,split='dev',modes=None):
    if split not in {'dev','frozen'}:raise ValueError('explicit dev or frozen split is required')
    modes=modes or ['lexical','vector','hybrid','hybrid_kg']
    chosen=[case for case in cases if case['split']==split]
    if not chosen:raise ValueError('empty evaluation split')
    reports={}
    for mode in modes:
        rows=[]
        for case in chosen:
            tick=perf_counter()
            hits=index.search(case['question'],k=8,mode=mode)
            elapsed=perf_counter()-tick
            matched=[any(passage_matches(hit,span,documents) for span in case['gold_spans']) for hit in hits]
            ranks=[i+1 for i,match in enumerate(matched) if match]
            gold_count=len(case['gold_spans'])
            recall5=sum(any(passage_matches(hit,span,documents) for hit in hits[:5])
                        for span in case['gold_spans'])/gold_count if gold_count else None
            recall8=sum(any(passage_matches(hit,span,documents) for hit in hits)
                        for span in case['gold_spans'])/gold_count if gold_count else None
            rows.append({'id':case['id'],'kind':case['kind'],'seconds':elapsed,
                         'reference_recall_at_5':recall5,'reference_recall_at_8':recall8,
                         'reciprocal_rank':1/min(ranks) if ranks else 0.,
                         'chunk_ids':[hit['chunk_id'] for hit in hits],'returned_chunks':len(hits)})
        answerable=[row for row in rows if row['kind']=='answerable']
        reports[mode]={'answerable_questions':len(answerable),
            'reference_recall_at_5':float(np.mean([row['reference_recall_at_5'] for row in answerable])),
            'reference_recall_at_8':float(np.mean([row['reference_recall_at_8'] for row in answerable])),
            'mrr':float(np.mean([row['reciprocal_rank'] for row in answerable])),
            'p50_seconds':float(np.percentile([row['seconds'] for row in rows],50)),
            'p95_seconds':float(np.percentile([row['seconds'] for row in rows],95)),
            'context_budget_chunks':8,'query_rows':rows}
    return {'split':split,'backend':index.backend,'questions':len(chosen),'modes':reports,
            'human_clinical_review':'pending','annotation_method':'AI-authored source-section offset draft',
            'metric_scope':'Exact reference passage recovery, one annotated source anchor per answerable question. '
                           'Equivalent evidence in other documents may be unannotated. Not a human relevance/faithfulness score.'}
