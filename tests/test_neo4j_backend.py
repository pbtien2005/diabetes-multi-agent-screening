from types import SimpleNamespace

import numpy as np
import pytest

from src.retrieval.neo4j_backend import Neo4jKnowledgeIndex, validate_neo4j_uri
from src.retrieval.search import LocalKnowledgeIndex


class Embedding:
    def query(self,text):return np.eye(1,384,dtype=np.float32)[0]


@pytest.fixture
def local():
    chunk={'chunk_id':'test:0','source_id':'test','title':'Diabetes test','heading':'Diagnosis',
           'text':'Blood tests diagnose diabetes.',
           'url':'https://www.niddk.nih.gov/health-information/diabetes/overview/tests-diagnosis'}
    relation={'id':'r1','head':'diabetes','tail':'blood_test','predicate':'ASSESSED_BY',
              'chunk_id':'test:0','source_id':'test','heading':'Diagnosis','quote':'Blood tests diagnose diabetes.'}
    return LocalKnowledgeIndex([chunk],np.eye(1,384,dtype=np.float32),Embedding(),[relation],
        [{'id':'diabetes','name_en':'diabetes','aliases':['tiểu đường']}])


class Driver:
    def __init__(self,local,manifest='hash'):self.local=local;self.manifest=manifest;self.requests=[]
    def execute_query(self,query,parameters_,**kwargs):
        text=str(query);self.requests.append((text,parameters_))
        if 'KnowledgeBuild' in text:rows=[{'manifest_sha256':self.manifest,'status':'ready'}]
        elif 'queryNodes' in text and 'vector' in text:
            rows=[{'chunk_id':'test:0','embedding':self.local.vectors[0].tolist()}]
        elif 'queryNodes' in text:rows=[{'chunk_id':'test:0'}]
        elif 'MEDICAL_RELATION*1..2' in text:
            rows=[{'root':'diabetes','relations':self.local.relations}]
        elif 'RETURN properties(c) AS chunk' in text:rows=[{'chunk':self.local.chunks[0]}]
        else:rows=[{'ok':1}]
        return SimpleNamespace(records=rows)


def test_neo4j_retrieval_executes_vector_fulltext_and_two_hop_queries(local):
    driver=Driver(local);index=Neo4jKnowledgeIndex(driver,local,'hash')
    hits=index.search('Tiểu đường cần xét nghiệm nào?',mode='hybrid_kg')
    assert hits[0]['backend']=='neo4j' and hits[0]['graph_paths']
    queries=[text for text,_ in driver.requests]
    assert any('db.index.vector.queryNodes' in text for text in queries)
    assert any('db.index.fulltext.queryNodes' in text for text in queries)
    assert any('MEDICAL_RELATION*1..2' in text for text in queries)
    assert hits[0]['text']==local.chunks[0]['text']


def test_user_input_is_never_interpolated_as_cypher_or_lucene_syntax(local):
    driver=Driver(local);index=Neo4jKnowledgeIndex(driver,local,'hash')
    question="diabetes '); MATCH (n) DETACH DELETE n // +* OR"
    index.search(question,mode='lexical')
    assert all(question not in text for text,_ in driver.requests)
    lucene=next(params['query'] for text,params in driver.requests if 'fulltext.queryNodes' in text)
    assert all(symbol not in lucene for symbol in ["'",';','*','(',')','/','+'])


def test_manifest_mismatch_never_silently_uses_the_wrong_database(local):
    with pytest.raises(ValueError):Neo4jKnowledgeIndex(Driver(local,manifest='old'),local,'new')


def test_database_text_tampering_is_rejected(local):
    driver=Driver(local);index=Neo4jKnowledgeIndex(driver,local,'hash')
    original=driver.execute_query
    def tampered(query,parameters_,**kwargs):
        result=original(query,parameters_,**kwargs)
        if 'RETURN properties(c) AS chunk' in str(query):
            result.records=[{'chunk':{**local.chunks[0],'text':'UNSUPPORTED CURE'}}]
        return result
    driver.execute_query=tampered
    with pytest.raises(ValueError):index.search('diabetes')


@pytest.mark.parametrize('uri',['bolt://example.com:7687','http://localhost:7474',
    'bolt://user:password@localhost:7687','bolt://localhost:7687/path','bolt://localhost:7687?x=1'])
def test_local_demo_cannot_connect_to_an_unapproved_database(uri):
    with pytest.raises(ValueError):validate_neo4j_uri(uri)


def test_local_demo_database_uri_and_limits(local):
    assert validate_neo4j_uri('bolt://localhost:7687')=='bolt://localhost:7687'
    index=Neo4jKnowledgeIndex(Driver(local),local,'hash')
    assert index.search('thời tiết ngày mai')==[]
    with pytest.raises(ValueError):index.search('diabetes',k=21)
    with pytest.raises(ValueError):index.search('diabetes',mode='raw_cypher')
