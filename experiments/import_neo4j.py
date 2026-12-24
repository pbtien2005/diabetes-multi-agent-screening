"""Load the verified public corpus into this project's dedicated Neo4j volume."""
import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from src.prediction.registry import file_hash
from src.retrieval.neo4j_backend import Neo4jKnowledgeIndex, make_driver, publish_index
from src.retrieval.search import LocalKnowledgeIndex

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--report',default='reports/knowledge_ingestion/neo4j_verification.json')
    args=parser.parse_args()
    load_dotenv(ROOT/'.env',override=False)
    os.environ.setdefault('HF_HUB_OFFLINE','1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
    index_dir=ROOT/'knowledge/index'
    local=LocalKnowledgeIndex.from_directory(index_dir)
    documents=[json.loads(p.read_text(encoding='utf-8')) for p in
               sorted((ROOT/'knowledge/sources/documents').glob('*.json'))]
    manifest_hash=file_hash(index_dir/'manifest.json')
    driver=make_driver(os.environ.get('NEO4J_URI','bolt://localhost:7687'),
                       os.environ.get('NEO4J_USER','neo4j'),os.environ.get('NEO4J_PASSWORD',''))
    try:
        driver.verify_connectivity()
        counts=publish_index(driver,local,manifest_hash,documents)
        index=Neo4jKnowledgeIndex(driver,local,manifest_hash)
        questions=['Xét nghiệm đường huyết lúc đói là gì?',
                   'Bệnh thận và huyết áp có liên quan gì trong tiểu đường?']
        runs=[]
        for question in questions:
            for mode in ['lexical','vector','hybrid','hybrid_kg','graph']:
                hits=index.search(question,k=5,mode=mode)
                if mode!='graph' and not hits:raise ValueError('smoke retrieval returned no evidence')
                runs.append({'question':question,'mode':mode,'backend':'neo4j',
                             'chunk_ids':[h['chunk_id'] for h in hits],
                             'graph_paths':sum(len(h['graph_paths']) for h in hits)})
        # Repeat the actual write: MERGE should keep the same cardinalities.
        repeated=publish_index(driver,local,manifest_hash,documents)
        assert repeated==counts
        actual={}
        for key,label in [('sources','DiabetesSource'),('chunks','DiabetesChunk'),('concepts','DiabetesConcept')]:
            # Labels are fixed operator constants, never supplied by a user/LLM.
            actual[key]=driver.execute_query('MATCH (n:'+label+') WHERE n.corpus_id=$id RETURN count(n) AS count',
                parameters_={'id':'diabetes-screening-v1'},database_='neo4j',routing_='r').records[0]['count']
        actual['relations']=driver.execute_query(
            'MATCH ()-[r:MEDICAL_RELATION]->() WHERE r.corpus_id=$id RETURN count(r) AS count',
            parameters_={'id':'diabetes-screening-v1'},database_='neo4j',routing_='r').records[0]['count']
        assert actual==counts
        versions=driver.execute_query('CALL dbms.components() YIELD name,versions,edition RETURN name,versions,edition',
                                     database_='neo4j',routing_='r').records
        indexes=driver.execute_query('SHOW INDEXES YIELD name,state,type RETURN name,state,type',
                                     database_='neo4j',routing_='r').records
        report={'status':'passed','backend_tested':'neo4j','manifest_sha256':manifest_hash,
                'counts':counts,'idempotent_reimport':True,'queries':runs,
                'actual_database_counts':actual,'server':[dict(r) for r in versions],
                'indexes':[dict(r) for r in indexes],
                'clinical_human_review':'pending','frozen_retrieval_evaluation':'not_run'}
        target=ROOT/args.report
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({'status':'passed','backend':'neo4j','counts':counts},ensure_ascii=False))
    finally:driver.close()


if __name__=='__main__':
    main()
