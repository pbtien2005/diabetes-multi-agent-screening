import pytest

from src.retrieval.ingestion import extract_document, validate_source_url, chunk_sections


@pytest.mark.parametrize('url',[
    'http://www.cdc.gov/diabetes/a.html','https://localhost/diabetes/',
    'https://www.cdc.gov.evil.invalid/diabetes/', 'file:///etc/passwd',
    'https://www.cdc.gov@localhost/diabetes/', 'https://www.cdc.gov:8443/diabetes/',
    'https://www.cdc.gov/../../private',
])
def test_source_loader_only_accepts_curated_public_domains(url):
    with pytest.raises(ValueError):validate_source_url(url)


def test_official_source_is_allowed():
    assert validate_source_url('https://www.cdc.gov/diabetes/diabetes-testing/index.html')


def test_document_extracts_article_and_excludes_navigation():
    html='''<html><head><title>Testing | CDC</title></head><body>
    <nav>Ignore this menu</nav><main><h1>Diabetes Testing</h1>
    <time datetime="2024-05-15">May 15, 2024</time>
    <h2>Why get tested</h2><p>Tests can identify diabetes.</p>
    <h2>A1C</h2><p>A blood sample is used.</p><script>fake()</script>
    <footer>Ignore footer</footer></main></body></html>'''
    result=extract_document(html,'cdc_testing','https://www.cdc.gov/diabetes/diabetes-testing/index.html')
    assert result['title']=='Diabetes Testing'
    assert result['published']=='2024-05-15'
    text=' '.join(x['text'] for x in result['sections'])
    assert 'Tests can identify diabetes.' in text and 'A blood sample is used.' in text
    assert 'Ignore' not in text and 'fake()' not in text


def test_empty_or_navigation_only_pages_are_rejected():
    with pytest.raises(ValueError):
        extract_document('<html><nav>menu only</nav></html>','bad','https://www.cdc.gov/diabetes/')


def test_chunks_have_stable_source_and_section_identity():
    sections=[{'heading':'Testing','text':' '.join('word'+str(i) for i in range(45))}]
    chunks=chunk_sections('cdc_testing',sections,max_tokens=20,overlap=5,tokenize=str.split,decode=lambda xs:' '.join(xs))
    assert len(chunks)==3
    assert len({x['chunk_id'] for x in chunks})==3
    assert all(x['source_id']=='cdc_testing' and x['heading']=='Testing' for x in chunks)
    assert chunks==chunk_sections('cdc_testing',sections,max_tokens=20,overlap=5,tokenize=str.split,decode=lambda xs:' '.join(xs))
    assert chunks[0]['text'].split()[-5:]==chunks[1]['text'].split()[:5]


def test_invalid_chunk_overlap_is_rejected():
    with pytest.raises(ValueError):
        chunk_sections('x',[],max_tokens=20,overlap=20,tokenize=str.split,decode=lambda xs:' '.join(xs))


def test_fetch_does_not_use_a_wrong_apparent_encoding(monkeypatch):
    from types import SimpleNamespace
    from experiments.fetch_knowledge import fetch
    original='<html><main><h1>Testing</h1><p>Don’t alter glucose units ≥ 6.5%.</p></main></html>'
    raw=original.encode('utf-8')
    response=SimpleNamespace(status_code=200,headers={'content-type':'text/html'},
                             content=raw,text=raw.decode('ascii',errors='replace'),
                             apparent_encoding='ascii',raise_for_status=lambda:None)
    monkeypatch.setattr('experiments.fetch_knowledge.requests.get',lambda *a,**kw:response)
    _,_,html=fetch('https://www.cdc.gov/diabetes/diabetes-testing/index.html')
    assert 'Don’t alter glucose units ≥ 6.5%.' in html
