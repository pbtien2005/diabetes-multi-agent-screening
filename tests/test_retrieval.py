import numpy as np
import pytest

from src.retrieval.search import LocalKnowledgeIndex, expanded_query, reciprocal_rank_fusion
from src.retrieval.embedding import LocalEmbedding


class QueryEncoder:
    def query(self,text):
        result=np.zeros(384,dtype=np.float32)
        result[0]=1
        return result


@pytest.fixture
def index():
    chunks=[
        {"chunk_id":"testing:0","source_id":"testing","title":"Diabetes testing","heading":"Fasting test",
         "text":"Fasting plasma glucose is a blood test used to identify diabetes.",
         "url":"https://www.niddk.nih.gov/health-information/diabetes/overview/tests-diagnosis"},
        {"chunk_id":"kidney:0","source_id":"kidney","title":"Kidney disease","heading":"Prevention",
         "text":"Managing blood pressure helps protect the kidneys in people with diabetes.",
         "url":"https://www.niddk.nih.gov/health-information/diabetes/overview/preventing-problems/diabetic-kidney-disease"},
    ]
    vectors=np.eye(2,384,dtype=np.float32)
    return LocalKnowledgeIndex(chunks,vectors,QueryEncoder())


def test_rrf_combines_rank_not_incomparable_raw_scores():
    assert reciprocal_rank_fusion([["a","b"],["b","c"]])==["b","a","c"]
    assert reciprocal_rank_fusion([["a","a","a"],["b"]])==["a","b"]


def test_long_medical_phrases_do_not_add_conflicting_generic_expansions():
    assert expanded_query('Tiền đái tháo đường là gì?').split()[-1]=='prediabetes'
    terms=expanded_query('Đái tháo đường thai kỳ và tăng huyết áp').split()
    assert terms[-5:]==['gestational','diabetes','high','blood','pressure']


def test_weighted_rrf_keeps_the_most_relevant_channel_at_the_top():
    rankings=[['definition','generic'],['generic','definition']]
    assert reciprocal_rank_fusion(rankings,weights=[2,1])[0]=='definition'
    assert reciprocal_rank_fusion(rankings,weights=[1,2])[0]=='generic'


def test_vietnamese_alias_finds_english_evidence(index):
    hits=index.search("Bệnh thận liên quan đến huyết áp như thế nào?",mode="lexical",k=1)
    assert hits[0]["source_id"]=="kidney"
    assert hits[0]["chunk_id"]=="kidney:0"
    assert "niddk.nih.gov" in hits[0]["url"]


def test_vector_results_keep_original_provenance(index):
    hits=index.search("Xét nghiệm đường huyết lúc đói là gì?",mode="vector",k=1)
    assert hits[0]["chunk_id"]=="testing:0"
    assert hits[0]["text"].startswith("Fasting plasma glucose")


def test_out_of_scope_does_not_produce_irrelevant_medical_answer(index):
    assert index.search("Dự báo thời tiết ngày mai?",k=5)==[]
    assert index.search("",k=5)==[]


def test_duplicate_chunks_or_invalid_vector_shape_are_rejected(index):
    with pytest.raises(ValueError):
        LocalKnowledgeIndex([index.chunks[0],index.chunks[0]],np.eye(2,384),QueryEncoder())
    with pytest.raises(ValueError):
        LocalKnowledgeIndex(index.chunks,np.eye(2,5),QueryEncoder())


def test_search_limits_are_validated(index):
    with pytest.raises(ValueError):index.search("diabetes",k=0)
    with pytest.raises(ValueError):index.search("diabetes",mode="arbitrary")


def test_embedding_uses_e5_prefixes_even_for_vietnamese():
    class Encoder:
        calls=[]
        def encode(self,texts,**kwargs):
            self.calls.append(texts)
            return np.eye(len(texts),384,dtype=np.float32)
    raw=Encoder(); embedding=LocalEmbedding(encoder=raw)
    assert embedding.passages(['Tài liệu xét nghiệm']).shape==(1,384)
    assert embedding.query('Đường huyết là gì?').shape==(384,)
    assert raw.calls==[['passage: Tài liệu xét nghiệm'],['query: Đường huyết là gì?']]


def test_two_hop_paths_keep_the_actual_starting_concept(index):
    relations=[
        {'id':'r1','head':'diabetes','tail':'kidney','predicate':'CAN_COMPLICATE','chunk_id':'kidney:0'},
        {'id':'r2','head':'diabetes','tail':'fasting','predicate':'ASSESSED_BY','chunk_id':'testing:0'},
    ]
    concepts=[{'id':'kidney','name_en':'kidney disease','aliases':['bệnh thận']},
              {'id':'diabetes','name_en':'diabetes','aliases':['đái tháo đường']}]
    graph=LocalKnowledgeIndex(index.chunks,index.vectors,index.embedder,relations,concepts)
    ranking,paths=graph.graph_ranking('Bệnh thận liên quan xét nghiệm gì?')
    assert set(ranking)=={'kidney:0','testing:0'}
    assert any(len(p['relations'])==2 for p in paths)
    assert all(p['root']=='kidney' for p in paths)


def test_multi_concept_query_does_not_expand_to_unrelated_two_hop_topics(index):
    relations=[
        {'id':'r1','head':'diabetes','tail':'kidney','predicate':'CAN_COMPLICATE','chunk_id':'kidney:0'},
        {'id':'r2','head':'diabetes','tail':'fasting','predicate':'ASSESSED_BY','chunk_id':'testing:0'},
        {'id':'r3','head':'kidney','tail':'pressure','predicate':'MANAGED_BY','chunk_id':'kidney:0'},
    ]
    concepts=[{'id':'kidney','name_en':'kidney disease','aliases':['bệnh thận']},
              {'id':'pressure','name_en':'blood pressure','aliases':['huyết áp']}]
    graph=LocalKnowledgeIndex(index.chunks,index.vectors,index.embedder,relations,concepts)
    _,paths=graph.graph_ranking('Bệnh thận và huyết áp')
    assert paths
    assert all('r2' not in [r['id'] for r in p['relations']] for p in paths)


def test_graph_tool_uses_only_graph_supported_chunks(index):
    graph=LocalKnowledgeIndex(index.chunks,index.vectors,index.embedder,
        [{'id':'r1','head':'diabetes','tail':'kidney','predicate':'CAN_COMPLICATE','chunk_id':'kidney:0'}],
        [{'id':'kidney','name_en':'kidney disease','aliases':['bệnh thận']}])
    hits=graph.search('Bệnh thận liên quan tiểu đường?',mode='graph')
    assert [h['chunk_id'] for h in hits]==['kidney:0']
    assert hits[0]['graph_paths']


@pytest.mark.parametrize('acronym,phrase',[('CGM','Continuous glucose monitoring'),
    ('OGTT','Oral glucose tolerance test'),('FPG','Fasting plasma glucose')])
def test_medical_acronyms_find_covered_topics_without_requiring_the_word_diabetes(acronym,phrase):
    chunk={'chunk_id':'test:0','source_id':'test','title':phrase,'heading':phrase,
           'text':phrase+' is described in this diabetes education document.',
           'url':'https://www.niddk.nih.gov/health-information/diabetes/overview/tests-diagnosis'}
    index=LocalKnowledgeIndex([chunk],np.eye(1,384,dtype=np.float32),QueryEncoder())
    assert index.search(acronym+' là gì?',mode='lexical')[0]['chunk_id']=='test:0'
