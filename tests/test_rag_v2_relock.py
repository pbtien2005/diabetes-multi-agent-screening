import json

import pytest

from experiments.relock_rag_v2_suite import relock
from src.retrieval.corpus_v2 import build_release, digest, rechunk_release, structured_document, load_release
from test_rag_v2_corpus import CHROME_HTML, CURATION, SOURCE, Encoder


def make_suite(path, document, text_hash=None, quote="A measure can estimate risk."):
    path.mkdir()
    start = document["text"].index(quote)
    span = {"source_id": "tests", "start": start, "end": start + len(quote), "source_text_sha256": text_hash or document["text_sha256"]}
    questions = json.dumps([{"id": "q1", "kind": "single", "required_evidence": [{"any_of": [span]}]}]).encode()
    (path / "questions.json").write_bytes(questions)
    (path / "manifest.json").write_text(json.dumps({
        "annotation_status": "pending", "corpus_hashes": {}, "corpus_version": "base",
        "counts": {"single": 1}, "questions_sha256": digest(questions), "splits": {"dev": 1, "frozen": 0}}))


def test_relock_keeps_questions_byte_identical_and_points_to_the_new_release(tmp_path):
    document = structured_document(CHROME_HTML.encode(), SOURCE)
    curation = {"concepts": CURATION["concepts"], "rules": [[*CURATION["rules"][0][:4], "Risk",
                                                           "A measure can estimate risk."]]}
    build_release(tmp_path, "base", [document], curation, Encoder(), str.split)
    rechunk_release(tmp_path, "base", "clean", Encoder(), str.split)
    make_suite(tmp_path / "suite", document)
    summary = relock(tmp_path / "suite", "clean", tmp_path / "relocked", root=tmp_path)
    assert summary["questions"] == 1 and summary["source_spans"] == 1
    assert (tmp_path / "relocked/questions.json").read_bytes() == (tmp_path / "suite/questions.json").read_bytes()
    manifest = json.loads((tmp_path / "relocked/manifest.json").read_text())
    assert manifest["corpus_version"] == "clean"
    assert manifest["corpus_hashes"] == load_release(tmp_path, "clean")[0]["hashes"]
    assert manifest["annotation_status"].startswith("relocked_regression")
    assert manifest["relocked_from"]["corpus_version"] == "base"
    with pytest.raises(FileExistsError):
        relock(tmp_path / "suite", "clean", tmp_path / "relocked", root=tmp_path)


def test_relock_refuses_when_a_source_span_no_longer_matches_the_document(tmp_path):
    document = structured_document(CHROME_HTML.encode(), SOURCE)
    build_release(tmp_path, "base", [document], CURATION, Encoder(), str.split)
    make_suite(tmp_path / "suite", document, text_hash="0" * 64)
    with pytest.raises(ValueError, match="no longer resolve"):
        relock(tmp_path / "suite", "base", tmp_path / "relocked", root=tmp_path)


def test_relock_refuses_a_span_that_only_covers_removed_page_chrome(tmp_path):
    document = structured_document(CHROME_HTML.encode(), SOURCE)
    build_release(tmp_path, "base", [document], CURATION, Encoder(), str.split)
    rechunk_release(tmp_path, "base", "clean", Encoder(), str.split)
    make_suite(tmp_path / "suite", document, quote="Home")
    with pytest.raises(ValueError, match="no longer resolve"):
        relock(tmp_path / "suite", "clean", tmp_path / "relocked", root=tmp_path)
