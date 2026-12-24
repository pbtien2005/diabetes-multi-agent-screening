"""Build the local corpus/graph/vector artifacts from captured source documents."""
import os
os.environ.setdefault("OMP_NUM_THREADS","4")
os.environ.setdefault("HF_HUB_OFFLINE","1")
os.environ.setdefault("TRANSFORMERS_OFFLINE","1")

from datetime import datetime,timezone
import argparse
import json
import hashlib
from pathlib import Path

import numpy as np

from src.prediction.registry import file_hash
from src.retrieval.embedding import MODEL_ID,LocalEmbedding
from src.retrieval.graph import build_graph,compact
from src.retrieval.ingestion import chunk_sections
from src.retrieval.search import LocalKnowledgeIndex

ROOT=Path(__file__).resolve().parents[1]
INDEX=ROOT/"knowledge/index"
SOURCES=ROOT/"knowledge/sources/documents"
CURATION=ROOT/"knowledge/graph/curation.json"


def resolve_rules(documents,rules):
    assertions=[]
    for head,predicate,tail,source_id,heading,needle in rules:
        if source_id not in documents:
            raise ValueError(f"curation source is missing: {source_id}")
        sections=[s for s in documents[source_id]["sections"] if s["heading"]==heading]
        if len(sections)!=1:raise ValueError(f"curation section missing or ambiguous: {source_id}/{heading}")
        text=compact(sections[0]["text"])
        offset=text.casefold().find(needle.casefold())
        if offset<0:raise ValueError(f"curated quote not present: {source_id}/{heading}: {needle}")
        assertions.append({"head":head,"predicate":predicate,"tail":tail,"source_id":source_id,
                           "heading":heading,"quote":text[offset:offset+len(needle)],
                           "interpretation":"Educational source relation; possibility, not a guarantee or individual diagnosis."})
    return assertions


def build_index(destination, report_directory, reuse_vectors=True):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    files=sorted(SOURCES.glob("*.json"))
    if not files:raise RuntimeError("capture sources before building the index")
    documents={}
    for path in files:
        document=json.loads(path.read_text(encoding="utf-8"))
        documents[document["source_id"]]=document
    curation=json.loads(CURATION.read_text(encoding="utf-8"))
    assertions=resolve_rules(documents,curation["rules"])
    embedder=LocalEmbedding(INDEX/"embedding_model")
    tokenizer=embedder.tokenizer
    chunks=[]
    for source_id,document in documents.items():
        pieces=chunk_sections(source_id,document["sections"],max_tokens=300,overlap=50,
                              tokenize=lambda text:tokenizer.encode(text,add_special_tokens=False,verbose=False),
                              decode=lambda ids:tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False))
        chunks.extend([{**piece,"title":document["title"],"url":document["url"],
                        "publisher":document["publisher"],"source_text_sha256":document["text_sha256"],
                        "retrieved_at":document["retrieved_at"]} for piece in pieces])
    graph=build_graph(curation["concepts"],assertions,chunks)
    passages=[chunk["title"]+"\n"+chunk["heading"]+"\n"+chunk["text"] for chunk in chunks]
    chunks_path=destination/"chunks.jsonl"
    serialized="\n".join(json.dumps(c,ensure_ascii=False) for c in chunks)+"\n"
    chunk_digest=hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    lengths=[len(tokenizer.encode("passage: "+p,add_special_tokens=True,verbose=False)) for p in passages]
    if max(lengths)>512:raise ValueError("embedding passages would be truncated")
    previous_path=destination/"manifest.json"
    previous=json.loads(previous_path.read_text(encoding="utf-8")) if previous_path.exists() else {}
    old_hashes=previous.get("artifact_hashes",{})
    vector_path=destination/"vectors.npy"
    embedding_manifest=INDEX/"embedding_manifest.json"
    if (reuse_vectors and chunks_path.exists() and vector_path.exists()
        and old_hashes.get("chunks.jsonl")==file_hash(chunks_path)
        and hashlib.sha256(chunks_path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()==chunk_digest
        and old_hashes.get("embedding_manifest.json")==file_hash(embedding_manifest)
        and old_hashes.get("vectors.npy")==file_hash(vector_path)):
        vectors=np.load(vector_path,allow_pickle=False)
        print("REUSED_VERIFIED_VECTORS",len(passages),flush=True)
    else:
        print("ENCODING_PASSAGES",len(passages),flush=True)
        vectors=embedder.passages(passages)
        np.save(vector_path,vectors,allow_pickle=False)
    if destination.resolve()!=INDEX.resolve():
        (destination/"embedding_manifest.json").write_bytes(embedding_manifest.read_bytes())
    chunks_path.write_text(serialized,encoding="utf-8")
    (destination/"graph.json").write_text(json.dumps(graph,ensure_ascii=False,indent=2),encoding="utf-8")
    declared=json.loads((ROOT/"knowledge/sources/manifest.json").read_text(encoding="utf-8"))["sources"]
    manifest={"schema_version":1,"built_at":datetime.now(timezone.utc).isoformat(),
              "embedding_model":MODEL_ID,"dimension":384,"chunk_tokens":300,"chunk_overlap":50,
              "maximum_passage_tokens":max(lengths),"embedding_input_truncated":False,
              "sources":len(documents),"chunks":len(chunks),"concepts":len(graph["concepts"]),
              "relations":len(graph["relations"]),"source_ids":sorted(documents),
              "missing_source_ids":[s["source_id"] for s in declared if s["source_id"] not in documents],
              "source_document_hashes":{p.name:file_hash(p) for p in files},
              "curation_sha256":file_hash(CURATION),
              "artifact_hashes":{name:file_hash(destination/name) for name in
                                 ["chunks.jsonl","vectors.npy","graph.json","embedding_manifest.json"]},
              "evaluation_status":"Development index; frozen retrieval benchmark and human review pending."}
    (destination/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    loaded=LocalKnowledgeIndex.from_directory(destination,embedder=embedder)
    examples=[]
    for question in ["Xét nghiệm đường huyết lúc đói có cần nhịn ăn không?",
                     "Bệnh thận và huyết áp có liên quan gì trong tiểu đường?",
                     "Làm sao phòng ngừa đái tháo đường type 2?",
                     "Dự báo thời tiết ngày mai?"]:
        hits=loaded.search(question,k=5)
        examples.append({"question":question,"results":[{"chunk_id":h["chunk_id"],"source_id":h["source_id"],
                                                          "heading":h["heading"],"graph_paths":len(h["graph_paths"])} for h in hits]})
    out=Path(report_directory)
    out.mkdir(parents=True,exist_ok=True)
    (out/"retrieval_smoke.json").write_text(json.dumps(examples,ensure_ascii=False,indent=2),encoding="utf-8")
    assert examples[-1]["results"]==[]
    (out/"index_verification.json").write_text(json.dumps({"sources":len(documents),"chunks":len(chunks),
        "vector_shape":list(vectors.shape),"finite_vectors":bool(np.isfinite(vectors).all()),
        "normalized_vectors":bool(np.allclose(np.linalg.norm(vectors,axis=1),1.,atol=.01)),
        "all_relations_linked_to_chunks":True,"relations":len(graph["relations"]),
        "backend_tested":"local","neo4j_integration_tested":False,"clinical_human_review":False},indent=2),encoding="utf-8")
    print("KNOWLEDGE_INDEX_READY",json.dumps({k:manifest[k] for k in ["sources","chunks","concepts","relations"]}),flush=True)
    return manifest


def verify_current_index():
    reference = json.loads((INDEX/"manifest.json").read_text(encoding="utf-8"))
    captured = {path.name:file_hash(path) for path in sorted(SOURCES.glob("*.json"))}
    if captured!=reference["source_document_hashes"] or file_hash(CURATION)!=reference["curation_sha256"]:
        raise RuntimeError("indexed sources or curation changed; use a new corpus version")
    for name, expected in reference["artifact_hashes"].items():
        if file_hash(INDEX/name)!=expected:
            raise RuntimeError("reference index artifact changed")
    embedding_manifest = json.loads((INDEX/"embedding_manifest.json").read_text(encoding="utf-8"))
    model_dir = (INDEX/"embedding_model").resolve()
    for name, expected in embedding_manifest["files"].items():
        path = (model_dir/name).resolve()
        if not path.is_relative_to(model_dir) or file_hash(path)!=expected:
            raise RuntimeError("embedding artifact changed")
    return reference,len(embedding_manifest["files"])


def verify_rebuild():
    reference, embedding_file_count = verify_current_index()
    original_manifest_hash = file_hash(INDEX/"manifest.json")

    from tempfile import TemporaryDirectory
    parent = (ROOT/".test_tmp").resolve()
    parent.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="knowledge_rebuild_", dir=parent) as temp:
        rebuilt_dir = Path(temp).resolve()
        if not rebuilt_dir.is_relative_to(parent):
            raise RuntimeError("rebuild directory escaped the workspace")
        rebuilt = build_index(rebuilt_dir/"index", rebuilt_dir/"reports", reuse_vectors=False)
        for key in ["sources","chunks","concepts","relations","source_document_hashes","curation_sha256"]:
            if reference[key]!=rebuilt[key]:
                raise RuntimeError(f"clean index rebuild mismatch: {key}")
        for name in ["chunks.jsonl","graph.json"]:
            if reference["artifact_hashes"][name]!=rebuilt["artifact_hashes"][name]:
                raise RuntimeError(f"clean index rebuild mismatch: {name}")
        expected = np.load(INDEX/"vectors.npy",allow_pickle=False)
        actual = np.load(rebuilt_dir/"index/vectors.npy",allow_pickle=False)
        np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-6)
        report = {
            "status":"passed",
            "reference_manifest_sha256":original_manifest_hash,
            "reference_preserved":file_hash(INDEX/"manifest.json")==original_manifest_hash,
            "chunks_and_graph_sha256_match":True,
            "embedding_files_verified":embedding_file_count,
            "cached_vectors_used":False,
            "vector_shape":list(actual.shape),
            "vector_sha256_match":reference["artifact_hashes"]["vectors.npy"]==rebuilt["artifact_hashes"]["vectors.npy"],
            "max_vector_difference":float(np.max(np.abs(actual-expected))),
            "vector_tolerance":{"atol":1e-6,"rtol":1e-5},
        }
        if not report["reference_preserved"]:
            raise RuntimeError("reference manifest changed during replay")
    path = ROOT/"reports/knowledge_ingestion/rebuild_verification.json"
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify-rebuild",action="store_true")
    args=parser.parse_args()
    if args.verify_rebuild:
        verify_rebuild()
    elif (INDEX/"manifest.json").exists():
        reference, _ = verify_current_index()
        print("KNOWLEDGE_INDEX_ALREADY_VERIFIED",reference["chunks"],flush=True)
    else:
        build_index(INDEX,ROOT/"reports/knowledge_ingestion")


if __name__=="__main__":main()
