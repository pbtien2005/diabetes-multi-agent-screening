"""Evaluate raw-query retrieval ablations, with a source/config lock for frozen cases."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from src.evaluation.retrieval import evaluate_retrieval
from src.prediction.registry import file_hash
from src.retrieval.neo4j_backend import Neo4jKnowledgeIndex,make_driver
from src.retrieval.search import FUSION_WEIGHTS, LocalKnowledgeIndex

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'evaluations/retrieval_v1'
OUT=ROOT/'reports/retrieval_v1'


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--split',choices=['dev','frozen'],default='dev')
    parser.add_argument('--backend',choices=['neo4j','local'],default='neo4j')
    parser.add_argument('--freeze-config',action='store_true')
    args=parser.parse_args()
    load_dotenv(ROOT/'.env',override=False)
    os.environ.setdefault('HF_HUB_OFFLINE','1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
    manifest=json.loads((DATA/'manifest.json').read_text(encoding='utf-8'))
    cases=json.loads((DATA/'questions.json').read_text(encoding='utf-8'))
    if file_hash(DATA/'questions.json')!=manifest['questions_sha256']:
        raise ValueError('frozen question set changed')
    documents={}
    for path in sorted((ROOT/'knowledge/sources/documents').glob('*.json')):
        document=json.loads(path.read_text(encoding='utf-8'))
        documents[document['source_id']]=document
    signature={'backend':args.backend,'questions_sha256':manifest['questions_sha256'],
               'index_manifest_sha256':file_hash(ROOT/'knowledge/index/manifest.json'),
               'code_hashes':{path:file_hash(ROOT/path) for path in
                    ['src/retrieval/search.py','src/retrieval/neo4j_backend.py','src/retrieval/embedding.py',
                     'src/evaluation/retrieval.py']},
               'modes':['lexical','vector','hybrid','hybrid_kg'],
               'context_chunks':8,'vector_candidates':20,'lexical_candidates':20,'rrf_k':60,
               'graph_max_hops':2,'cosine_cutoff':.7,'llm_query_rewrite':False,
               'bilingual_vector_query':True,'fusion_weights':FUSION_WEIGHTS}
    lock_path=DATA/f'{args.backend}_configuration_lock.json'
    if args.split=='frozen':
        if not lock_path.exists() or json.loads(lock_path.read_text(encoding='utf-8'))['signature']!=signature:
            raise RuntimeError('freeze the exact retrieval configuration before evaluating frozen questions')
    index=LocalKnowledgeIndex.from_directory(ROOT/'knowledge/index')
    driver=None
    try:
        if args.backend=='neo4j':
            driver=make_driver(os.environ.get('NEO4J_URI','bolt://localhost:7687'),
                               os.environ.get('NEO4J_USER','neo4j'),os.environ.get('NEO4J_PASSWORD',''))
            index=Neo4jKnowledgeIndex(driver,index,file_hash(ROOT/'knowledge/index/manifest.json'))
        report=evaluate_retrieval(index,cases,documents,split=args.split)
        report['configuration']=signature
        report['evaluated_at']=datetime.now(timezone.utc).isoformat()
        output=OUT/f'{args.backend}_{args.split}.json'
        write_json(output,report)
        if args.freeze_config:
            if args.split!='dev':raise ValueError('configuration locks are made after dev evaluation')
            if lock_path.exists() and json.loads(lock_path.read_text(encoding='utf-8'))['signature']!=signature:
                raise RuntimeError('configuration lock already exists for a different version')
            write_json(lock_path,{'signature':signature,'locked_after_dev_at':datetime.now(timezone.utc).isoformat(),
                                  'dev_report_sha256':file_hash(output)})
        summary={mode:{key:value for key,value in scores.items() if key!='query_rows'}
                 for mode,scores in report['modes'].items()}
        print(json.dumps({'backend':args.backend,'split':args.split,'metrics':summary,'human_review':'pending'}))
    finally:
        if driver is not None:driver.close()


if __name__=='__main__':main()
