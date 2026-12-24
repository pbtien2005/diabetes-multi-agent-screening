import json

import numpy as np
import pytest

from src.retrieval.corpus_v2 import (
    activate, append_sources, build_release, chunk_document, digest, evidence_graph, load_release, structured_document,
)
from src.retrieval.embedding import DIMENSION, MODEL_ID, verify_embedding_artifact
from src.retrieval.ingestion import WHO_HEARTS_D_PDF, validate_source_url


SOURCE = {
    "source_id": "tests",
    "url": "https://www.niddk.nih.gov/health-information/diabetes/testing",
    "publisher": "NIDDK",
    "language": "en",
}
HTML = """
<main><h1>Testing</h1><h2>Overview</h2><h3>Risk</h3>
<p>A measure can estimate risk.</p><ul><li>Ask a clinician.</li></ul>
<table><caption>Example values</caption>
<tr><th>Test</th><th>Unit</th></tr><tr><td>A</td><td>mg/dL</td></tr></table></main>
"""
CURATION = {
    "concepts": [{"id": "type2_diabetes"}, {"id": "waist"}],
    "rules": [["type2_diabetes", "ASSESSED_BY", "waist", "tests", "Risk",
               "A measure can estimate risk."]],
}


class Encoder:
    def passages(self, texts):
        vectors = np.zeros((len(texts), 384), dtype=np.float32)
        vectors[:, 0] = 1
        return vectors


def test_document_preserves_structure_and_offsets():
    document = structured_document(HTML.encode(), SOURCE)
    assert document["title"] == "Testing"
    assert document["blocks"][0]["headings"] == ["Testing", "Overview", "Risk"]
    assert document["blocks"][1]["kind"] == "li"
    assert document["blocks"][2]["rows"] == [["Test", "Unit"], ["A", "mg/dL"]]
    for block in document["blocks"]:
        assert document["text"][block["start"]:block["end"]] == block["text"]


def test_graph_distinguishes_risk_from_diagnosis_and_links_exact_span():
    document = structured_document(HTML.encode(), SOURCE)
    graph = evidence_graph([document], CURATION)
    relation, = graph["relations"]
    assert relation["predicate"] == "ESTIMATES_RISK"
    assert relation["review_status"] == "source_checked"
    assert graph["clinical_human_review"] == "not_performed"
    evidence, = relation["evidence"]
    assert document["text"][evidence["start"]:evidence["end"]] == evidence["quote"]


def test_activation_validates_content_and_rolls_back_to_previous_release(tmp_path):
    document = structured_document(HTML.encode(), SOURCE)
    for version in ("initial", "next"):
        build_release(tmp_path, version, [document], CURATION, Encoder(), str.split)
        activate(tmp_path, version)
    assert load_release(tmp_path)[0]["version"] == "next"
    activate(tmp_path, rollback=True)
    assert load_release(tmp_path)[0]["version"] == "initial"
    assert load_release(tmp_path, "next")[0]["version"] == "next"
    assert load_release(tmp_path)[0]["version"] == "initial"
    (tmp_path / "releases/next/graph.json").write_text(json.dumps({}))
    with pytest.raises(ValueError, match="hash"):
        load_release(tmp_path, "next")
    with pytest.raises(ValueError, match="hash"):
        activate(tmp_path, "next")
    assert load_release(tmp_path)[0]["version"] == "initial"


def test_release_embedding_files_are_verified_before_loading(tmp_path):
    files = {}
    for name in ("config.json", "model.safetensors", "tokenizer.json"):
        (tmp_path / name).write_bytes(name.encode())
        files[name] = digest(name.encode())
    manifest = {"model_id": MODEL_ID, "dimension": DIMENSION, "files": files}
    verify_embedding_artifact(tmp_path, manifest)
    (tmp_path / "tokenizer.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="embedding artifact hash mismatch"):
        verify_embedding_artifact(tmp_path, manifest)


def test_who_vietnamese_article_is_allowlisted_without_opening_other_paths():
    url = "https://www.who.int/vietnam/vi/health-topics/diabetes/diabetes"
    assert validate_source_url(url)
    with pytest.raises(ValueError):
        validate_source_url(url + "/unexpected")


def test_pdf_chunks_keep_the_source_page_when_headings_match():
    first, second = "First page.", "Second page."
    text = first + "\n" + second
    document = {**SOURCE, "title": "Diabetes", "url": WHO_HEARTS_D_PDF, "text": text,
                "source_format": "pdf", "pdf_pages": 2, "text_sha256": digest(text.encode()),
                "snapshot_sha256": digest(b"pdf"), "blocks": [
                    {"kind": "p", "headings": ["Testing"], "text": first, "start": 0,
                     "end": len(first), "pdf_page": 1},
                    {"kind": "p", "headings": ["Testing"], "text": second, "start": len(first) + 1,
                     "end": len(text), "pdf_page": 2},
                ]}
    assert [(chunk["text"], chunk["pdf_page"]) for chunk in chunk_document(document, str.split)] == [
        (first, 1), (second, 2),
    ]
    assert validate_source_url(WHO_HEARTS_D_PDF)
    with pytest.raises(ValueError, match="allowlist"):
        validate_source_url(WHO_HEARTS_D_PDF.replace("2a0b4f68", "00000000"))


def test_kcb_article_keeps_list_items_and_excludes_page_navigation():
    source = {**SOURCE, "source_id": "kcb_symptoms", "publisher": "Bộ Y tế", "language": "vi",
              "url": "https://daithaoduong.kcb.vn/cac-trieu-chung"}
    html = """<title>Triệu chứng</title><p>Phần điều hướng</p>
    <div class="box_container"><div class="content"><p>Nội dung chính.</p>
    <p>– Dòng một<br>– Dòng hai</p><p>Xem chi tiết tại :</p><p>Liên kết ngoài bài</p></div></div>"""
    document = structured_document(html.encode(), source)
    assert document["title"] == "Triệu chứng"
    assert [(item["kind"], item["text"]) for item in document["blocks"]] == [
        ("p", "Nội dung chính."), ("li", "– Dòng một"), ("li", "– Dòng hai"),
    ]
    for suffix in ("/khac", "?redirect=external", "#other"):
        with pytest.raises(ValueError):
            validate_source_url(source["url"] + suffix)


def test_appending_sources_preserves_the_prior_graph_vectors_and_pointer(tmp_path):
    original = structured_document(HTML.encode(), SOURCE)
    build_release(tmp_path, "base", [original], CURATION, Encoder(), str.split)
    activate(tmp_path, "base")
    new = structured_document(HTML.encode(), {**SOURCE, "source_id": "extra", "url": SOURCE["url"] + "/new"})
    append_sources(tmp_path, "base", "staging", [new], Encoder(), str.split)
    _, docs, chunks, graph, vectors = load_release(tmp_path, "staging")
    active, prior_docs, prior_chunks, prior_graph, prior_vectors = load_release(tmp_path)
    assert active["version"] == "base"
    assert docs[:-1] == prior_docs and chunks[:len(prior_chunks)] == prior_chunks and graph == prior_graph
    np.testing.assert_array_equal(vectors[:len(prior_vectors)], prior_vectors)
    with pytest.raises(ValueError, match="unique"):
        append_sources(tmp_path, "base", "duplicate", [original], Encoder(), str.split)


CHROME_HTML = """
<main><h1>Testing</h1><ul><li>Home</li><li>Health Information</li><li>English</li><li>Español</li></ul>
<p>In this section:</p><ul><li>Risk</li><li>Unrelated link</li></ul>
<h2>Risk</h2><p>A measure can estimate risk.</p><ul><li>Ask a clinician.</li></ul>
<h2>Clinical Trials</h2><p>NIDDK conducts and supports clinical trials in many diseases.</p>
<p>Find out if clinical trials are right for you .</p>
<h2>Reference</h2><p>This content is provided as a service of the National Institute of Diabetes.</p></main>
"""


def test_page_chrome_is_flagged_without_changing_document_text_or_offsets():
    from src.retrieval.corpus_v2 import mark_boilerplate

    document = structured_document(CHROME_HTML.encode(), SOURCE)
    marked = mark_boilerplate(document)
    assert marked["text"] == document["text"] and marked["text_sha256"] == document["text_sha256"]
    assert [(b["start"], b["end"]) for b in marked["blocks"]] == [(b["start"], b["end"]) for b in document["blocks"]]
    flagged = [b["text"] for b in marked["blocks"] if b.get("boilerplate")]
    assert flagged == ["Home", "Health Information", "English", "Español", "In this section:", "Risk",
                       "NIDDK conducts and supports clinical trials in many diseases.",
                       "Find out if clinical trials are right for you .",
                       "This content is provided as a service of the National Institute of Diabetes."]
    assert [b["text"] for b in marked["blocks"] if not b.get("boilerplate")] == [
        "Unrelated link", "A measure can estimate risk.", "Ask a clinician."]
    retrieved = " ".join(chunk["text"] for chunk in chunk_document(marked, str.split))
    assert "Home" not in retrieved and "clinical trials" not in retrieved and "A measure can estimate risk." in retrieved


def test_chunks_never_span_a_skipped_block():
    first, chrome, last = "Real first.", "Find out if clinical trials are right for you .", "Real last."
    text = "\n".join((first, chrome, last))
    blocks = [{"kind": "p", "headings": ["Same"], "text": value, "start": text.index(value),
               "end": text.index(value) + len(value)} for value in (first, chrome, last)]
    blocks[1]["boilerplate"] = True
    document = {**SOURCE, "title": "Same", "text": text, "text_sha256": digest(text.encode()),
                "snapshot_sha256": digest(b"s"), "blocks": blocks}
    assert [chunk["text"] for chunk in chunk_document(document, str.split)] == [first, last]


def test_rechunk_reuses_vectors_remaps_graph_and_keeps_spans(tmp_path):
    from src.retrieval.corpus_v2 import rechunk_release

    class Counting(Encoder):
        calls = 0

        def passages(self, texts):
            Counting.calls += len(texts)
            return super().passages(texts)

    document = structured_document(CHROME_HTML.encode(), SOURCE)
    curation = {"concepts": CURATION["concepts"], "rules": [[*CURATION["rules"][0][:4], "Risk",
                                                           "A measure can estimate risk."]]}
    build_release(tmp_path, "base", [document], curation, Encoder(), str.split)
    _, _, old_chunks, _, _ = load_release(tmp_path, "base")
    assert any(chunk["text"].startswith("Home") for chunk in old_chunks)
    rechunk_release(tmp_path, "base", "clean", Counting(), str.split)
    _, docs, chunks, graph, vectors = load_release(tmp_path, "clean")
    assert docs[0]["text"] == document["text"] and vectors.shape[0] == len(chunks)
    assert not any("Home" in chunk["text"] or "clinical trials" in chunk["text"] for chunk in chunks)
    evidence, = graph["relations"][0]["evidence"]
    assert evidence["chunk_ids"] and set(evidence["chunk_ids"]) <= {chunk["chunk_id"] for chunk in chunks}
    assert Counting.calls == len(chunks) - sum(1 for c in chunks if c["chunk_id"] in {o["chunk_id"] for o in old_chunks})
    with pytest.raises(FileExistsError):
        rechunk_release(tmp_path, "base", "clean", Counting(), str.split)


def test_registry_allowlists_exact_urls_only(monkeypatch, tmp_path):
    from src.retrieval import ingestion

    url = "https://medlineplus.gov/lab-tests/hemoglobin-a1c-hba1c-test/"
    registry = tmp_path / "source_registry.json"
    registry.write_text(json.dumps({"sources": [{"url": url}]}), encoding="utf-8")
    monkeypatch.setattr(ingestion, "SOURCE_REGISTRY", registry)
    ingestion.registered_source_urls.cache_clear()
    try:
        assert validate_source_url(url)
        for other in (url + "x", url + "?next=https://evil.invalid", url + "#top", url.replace("https", "http"),
                      "https://medlineplus.gov/lab-tests/", "https://medlineplus.gov:8443/lab-tests/hemoglobin-a1c-hba1c-test/"):
            with pytest.raises(ValueError):
                validate_source_url(other)
    finally:
        ingestion.registered_source_urls.cache_clear()


def test_shipped_registry_entries_pass_the_allowlist():
    from src.retrieval.ingestion import SOURCE_REGISTRY

    sources = json.loads(SOURCE_REGISTRY.read_text(encoding="utf-8"))["sources"]
    assert len({s["source_id"] for s in sources}) == len({s["url"] for s in sources}) == len(sources)
    for source in sources:
        assert validate_source_url(source["url"])
        assert source["language"] in {"en", "vi"} and source["rights"]["distribution"]


def test_reference_lists_comment_forms_and_contact_footers_are_not_retrieved():
    from src.retrieval.corpus_v2 import mark_boilerplate

    html = """<article><h1>Bài viết</h1><p>Nội dung y khoa.</p><p>🏥 Cơ sở Tứ Hiệp: Hà Nội</p>
    <p>📞 Số máy tổng đài bệnh viện: 1900</p><p>Website: https://benhviennoitiet.vn</p><p>Chia sẻ:</p>
    <h2>References</h2><ul><li>Author A. Journal. 2020.</li></ul>
    <h3>Để lại một bình luận Hủy</h3><p>Email *</p></article>"""
    marked = mark_boilerplate(structured_document(html.encode(), SOURCE))
    assert [b["text"] for b in marked["blocks"] if not b.get("boilerplate")] == ["Nội dung y khoa."]


def made(lines, **extra):
    """A document whose blocks are (kind, text) or (kind, text, heading)."""
    blocks, cursor = [], 0
    for kind, text, *heading in lines:
        blocks.append({"kind": kind, "headings": ["Bài", *heading], "text": text,
                       "start": cursor, "end": cursor + len(text)})
        cursor += len(text) + 1
    text = "\n".join(block["text"] for block in blocks)
    return {**SOURCE, "title": "Bài", "text": text, "text_sha256": digest(text.encode()),
            "snapshot_sha256": digest(b"s"), "blocks": blocks, **extra}


def texts(document, **limits):
    return [chunk["text"] for chunk in chunk_document(document, str.split, **limits)]


def test_a_section_that_fits_stays_in_one_passage():
    document = made([("p", "Một hai ba."), ("p", "Bốn năm sáu.")])
    assert texts(document, maximum=6) == ["Một hai ba.\nBốn năm sáu."]


def test_long_sections_are_cut_between_paragraphs_into_even_parts():
    document = made([("p", "a b c d."), ("p", "e f g h."), ("p", "i j k l."), ("p", "m n o p.")])
    assert texts(document, maximum=13) == ["a b c d.\ne f g h.", "i j k l.\nm n o p."]


def test_a_paragraph_over_the_limit_is_cut_at_a_sentence_end_only():
    document = made([("p", "BS. An đo HbA1c 5.7% ở tuần 1. Kết quả không ✓ bất thường. Khám lại sau.")])
    assert texts(document, maximum=9) == ["BS. An đo HbA1c 5.7% ở tuần 1.",
                                          "Kết quả không ✓ bất thường. Khám lại sau."]


def test_a_sentence_over_the_limit_still_becomes_passages():
    document = made([("p", "a b c d e f g")])
    assert texts(document, maximum=3) == ["a b c", "d e f", "g"]


def test_a_split_list_repeats_its_lead_in_outside_the_quotable_text():
    document = made([("p", "Đi khám ngay nếu có:"), ("li", "đau ngực dữ dội."), ("li", "khó thở nhiều hơn."),
                     ("li", "ngất hoặc lơ mơ.")])
    first, second = chunk_document(document, str.split, maximum=10)
    assert first["text"].startswith("Đi khám ngay nếu có:\nđau ngực") and first["context_prefix"] == ""
    assert second["context_prefix"] == "Đi khám ngay nếu có:"
    assert "Đi khám" not in second["text"]


def test_a_lead_in_is_never_left_alone_at_the_end_of_a_passage():
    document = made([("p", "a b c d e."), ("p", "Gồm có:"), ("li", "f g h."), ("li", "i j k.")])
    assert texts(document, maximum=8) == ["a b c d e.", "Gồm có:\nf g h.\ni j k."]


def test_a_lettered_list_keeps_its_lead_in_across_an_explanation():
    document = made([("p", "Dựa vào một trong các tiêu chuẩn sau:"), ("p", "a) đói cao, hoặc:"), ("p", "b) sau giờ cao."),
                     ("p", "Cách làm."), ("p", "c) HbA1c cao từ sáu phẩy năm."),
                     ("p", "d) đường huyết bất kỳ cao kèm triệu chứng kinh điển.")])
    first, second = chunk_document(document, str.split, maximum=18)
    assert first["text"].endswith("Cách làm.") and second["text"].startswith("c) HbA1c")
    assert second["context_prefix"] == "Dựa vào một trong các tiêu chuẩn sau:"


def test_a_paragraph_broken_across_two_lines_is_not_separated():
    document = made([("p", "a b c d."), ("p", "Người dùng tăng 2,7 đến"), ("p", "4 kg trong năm đầu."), ("p", "e f g h.")])
    assert not any(text.endswith("đến") for text in texts(document, maximum=12))


def test_tables_are_cut_between_rows_and_repeat_the_header():
    rows = "Test | Unit\nA | mg/dL\nB | mmol/L\nC | percent"
    document = made([("table", rows)])
    document["blocks"][0]["header"] = "Test | Unit"
    chunks = list(chunk_document(document, str.split, maximum=8))
    assert [c["text"] for c in chunks] == ["Test | Unit\nA | mg/dL", "B | mmol/L\nC | percent"]
    assert [c["context_prefix"] for c in chunks] == ["", "Test | Unit"]


def outline_for(document, headings, noise=()):
    return {document["source_id"]: {"text_sha256": document["text_sha256"], "headings": headings, "noise": list(noise)}}


def test_reviewed_headings_open_sections_without_changing_the_document_text():
    from src.retrieval.corpus_v2 import apply_outlines

    document = made([("p", "BS An"), ("p", "1. Chẩn đoán"), ("p", "Đói cao."), ("p", "2. Tiền bệnh"), ("p", "Hơi cao."),
                     ("p", "Lời khuyên chung.")])
    headings = [{"block": 1, "level": 1, "text": "1. Chẩn đoán"}, {"block": 3, "level": 1, "text": "2. Tiền bệnh"},
                {"block": 5, "level": 0, "text": "Lời khuyên chung."}]
    marked, = apply_outlines([document], outline_for(document, headings, [{"block": 0, "text": "BS An"}]))
    assert marked["text"] == document["text"] and marked["text_sha256"] == document["text_sha256"]
    chunks = list(chunk_document(marked, str.split))
    assert [(c["heading"], c["text"]) for c in chunks] == [
        ("Bài › 1. Chẩn đoán", "1. Chẩn đoán\nĐói cao."), ("Bài › 2. Tiền bệnh", "2. Tiền bệnh\nHơi cao."),
        ("Bài", "Lời khuyên chung.")]
    again, = apply_outlines([marked], outline_for(document, headings, [{"block": 0, "text": "BS An"}]))
    assert again == marked


def test_a_heading_with_no_text_of_its_own_joins_its_first_subsection():
    from src.retrieval.corpus_v2 import apply_outlines

    document = made([("p", "Nên ăn thế nào?"), ("p", "1. Đa dạng"), ("p", "Ăn đủ nhóm."), ("p", "2. Ít bột"), ("p", "Bớt cơm.")])
    headings = [{"block": 0, "level": 1, "text": "Nên ăn thế nào?"}, {"block": 1, "level": 2, "text": "1. Đa dạng"},
                {"block": 3, "level": 2, "text": "2. Ít bột"}]
    marked, = apply_outlines([document], outline_for(document, headings))
    assert [(c["heading"], c["text"]) for c in chunk_document(marked, str.split)] == [
        ("Bài › Nên ăn thế nào? › 1. Đa dạng", "Nên ăn thế nào?\n1. Đa dạng\nĂn đủ nhóm."),
        ("Bài › Nên ăn thế nào? › 2. Ít bột", "2. Ít bột\nBớt cơm.")]


def test_an_outline_for_other_text_is_refused():
    from src.retrieval.corpus_v2 import apply_outlines

    document = made([("p", "Đói cao.")])
    outline = outline_for(document, [{"block": 0, "level": 1, "text": "Khác"}])
    with pytest.raises(ValueError, match="outline"):
        apply_outlines([document], outline)
    outline = outline_for(document, [])
    outline["tests"]["text_sha256"] = "0"
    with pytest.raises(ValueError, match="outline"):
        apply_outlines([document], outline)


def test_vietnamese_reference_lists_and_programme_footers_are_not_retrieved():
    from src.retrieval.corpus_v2 import mark_boilerplate

    document = made([("p", "Nội dung."), ("p", "TÀI LIỆU THAM KHẢO"), ("li", "1. Smith A. Diabetes. 2019."),
                     ("p", "Phần sau.", "Mục khác"),
                     ("p", "Bài viết nằm trong chương trình đào tạo, cập nhật kiến thức.", "Mục khác")])
    marked = mark_boilerplate(document)
    assert [b["text"] for b in marked["blocks"] if not b.get("boilerplate")] == ["Nội dung.", "Phần sau."]


def test_the_shipped_outlines_match_the_documents_they_describe():
    from src.retrieval.corpus_v2 import OUTLINES, apply_outlines, read_json

    root = OUTLINES.parent
    version = read_json(root / "active.json")["version"]
    documents = read_json(root / "releases" / version / "documents.json")
    outlines = read_json(OUTLINES)
    assert set(outlines) <= {d["source_id"] for d in documents if d["language"] == "vi"}
    marked = {d["source_id"]: d for d in apply_outlines(documents, outlines)}
    faq = [c for c in chunk_document(marked["kcb_vi_faq"], str.split) if "sâu răng?" in c["heading"]]
    assert len(faq) == 1 and "\nSai.\n" in faq[0]["text"]


BGE = "BAAI/bge-m3"


class WideEncoder:
    """Stands in for bge-m3: 1,024 numbers per text; remembers what it was asked to encode."""
    def __init__(self):
        self.seen = []

    def encode(self, texts, **_):
        self.seen += texts
        return np.eye(1, 1024, dtype=np.float32).repeat(len(texts), 0)


def test_each_embedding_model_brings_its_own_size_and_prefixes():
    from src.retrieval.embedding import LocalEmbedding

    raw = WideEncoder()
    bge = LocalEmbedding(encoder=raw, manifest={"model_id": BGE})
    assert bge.dimension == 1024 and bge.passages(["đoạn"]).shape == (1, 1024) and bge.query("hỏi").shape == (1024,)
    assert raw.seen == ["đoạn", "hỏi"]
    assert LocalEmbedding(encoder=raw).dimension == 384
    with pytest.raises(ValueError, match="dimension"):
        LocalEmbedding(encoder=raw).query("hỏi")
    with pytest.raises(ValueError, match="unsupported embedding model"):
        LocalEmbedding(encoder=raw, manifest={"model_id": "other/model"})


def test_a_bge_artifact_is_verified_against_its_own_size(tmp_path):
    files = {}
    for name in ("config.json", "model.safetensors", "tokenizer.json"):
        (tmp_path / name).write_bytes(name.encode())
        files[name] = digest(name.encode())
    verify_embedding_artifact(tmp_path, {"model_id": BGE, "dimension": 1024, "files": files})
    with pytest.raises(ValueError, match="does not match"):
        verify_embedding_artifact(tmp_path, {"model_id": BGE, "dimension": 384, "files": files})


def test_rechunk_with_another_embedding_encodes_every_passage_again(tmp_path):
    from src.retrieval.corpus_v2 import rechunk_release
    from src.retrieval.embedding import LocalEmbedding

    document = structured_document(HTML.encode(), SOURCE)
    old = {"model_id": MODEL_ID, "dimension": DIMENSION}
    build_release(tmp_path, "base", [document], CURATION, Encoder(), str.split, old)
    raw, new = WideEncoder(), {"model_id": BGE, "dimension": 1024}
    rechunk_release(tmp_path, "base", "wide", LocalEmbedding(encoder=raw, manifest=new), str.split,
                    embedding_manifest=new)
    manifest, _, chunks, _, vectors = load_release(tmp_path, "wide")
    assert manifest["embedding"] == new and vectors.shape == (len(chunks), 1024) and len(raw.seen) == len(chunks)
    assert load_release(tmp_path, "base")[4].shape[1] == 384
    with pytest.raises(ValueError, match="invalid corpus vectors"):
        rechunk_release(tmp_path, "base", "wrong", Encoder(), str.split, embedding_manifest=new)


def test_the_index_takes_its_size_and_concept_cutoffs_from_the_embedding(tmp_path):
    from types import SimpleNamespace

    from src.retrieval.retrieval_v2 import RagIndex

    document = structured_document(HTML.encode(), SOURCE)
    build_release(tmp_path, "base", [document], CURATION, Encoder(), str.split)
    manifest, documents, chunks, graph, _ = load_release(tmp_path, "base")
    vectors = np.eye(1, 1024, dtype=np.float32).repeat(len(chunks), 0)

    def embedder(score, cutoffs):
        near = np.zeros(1024, dtype=np.float32)
        near[0], near[2] = score, (1 - score ** 2) ** .5
        return SimpleNamespace(dimension=1024, concept_cutoffs=cutoffs, query=lambda _: near,
                               passages=lambda texts: np.eye(len(texts), 1024, dtype=np.float32))

    def linked(score, cutoffs):
        return RagIndex(manifest, documents, chunks, graph, vectors, embedder(score, cutoffs), str.split).semantic_entities("x")

    assert linked(.7, (.6, .05)) == [graph["concepts"][0]["id"]]
    assert linked(.7, (.84, .025)) == []
    with pytest.raises(ValueError, match="invalid index vectors"):
        RagIndex(manifest, documents, chunks, graph, np.eye(1, 384).repeat(len(chunks), 0), embedder(.7, (.6, .05)), str.split)
