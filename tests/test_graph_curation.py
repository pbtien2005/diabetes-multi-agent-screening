import pytest

from src.retrieval.graph import build_graph


@pytest.fixture
def example():
    concepts=[{'id':'diabetes','name_en':'diabetes','aliases':['đái tháo đường']},
              {'id':'kidney','name_en':'kidney disease','aliases':['bệnh thận']}]
    assertions=[{'head':'diabetes','predicate':'CAN_COMPLICATE','tail':'kidney',
                 'source_id':'niddk','heading':'Complications',
                 'quote':'Diabetes can damage the kidneys.'}]
    chunks=[{'chunk_id':'niddk:1','source_id':'niddk','heading':'Complications',
             'text':'Diabetes can damage the kidneys. Early care is important.'}]
    return concepts,assertions,chunks


def test_graph_edges_keep_exact_provenance_and_are_stable(example):
    first=build_graph(*example)
    assert first==build_graph(*example)
    edge=first['relations'][0]
    assert edge['chunk_id']=='niddk:1'
    assert edge['source_id']=='niddk'
    assert edge['quote']=='Diabetes can damage the kidneys.'


@pytest.mark.parametrize('change',[
    {'source_id':'wrong_source'},{'quote':'Diabetes cures kidney disease.'},
    {'head':'unknown'},{'predicate':'EXECUTE_CYPHER'},{'heading':'Different section'},
])
def test_unsupported_or_untraceable_assertions_are_rejected(example,change):
    concepts,assertions,chunks=example
    with pytest.raises(ValueError):
        build_graph(concepts,[{**assertions[0],**change}],chunks)
