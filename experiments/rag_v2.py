"""Build, inspect, activate or roll back a local RAG v2 corpus."""

import argparse
import json
import os
from datetime import datetime, timezone
from importlib.metadata import version as package_version
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from src.retrieval.corpus_v2 import (
    OUTLINES, activate, append_sources, build_release, digest, load_release, read_json, release_path, rechunk_release,
    save_release, structured_document, verify_release, write_json,
)
from src.retrieval.embedding import MODELS, LocalEmbedding
from src.retrieval.ingestion import KCB_DIABETES_HOST, WHO_VI_DIABETES


ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "knowledge" / "rag_v2"
V1 = ROOT / "knowledge" / "index"
KCB_SOURCES = (
    ("kcb_vi_symptoms", "/cac-trieu-chung", ("symptoms",)),
    ("kcb_vi_risk", "/cac-yeu-to-nguy-co", ("risk",)),
    ("kcb_vi_complications", "/bien-chung", ("complications", "management")),
)


def fetch_sources():
    from experiments.fetch_knowledge import fetch

    V2.mkdir(parents=True, exist_ok=True)
    destination = V2 / "who-vi-source"
    if destination.exists():
        raise FileExistsError(destination)
    url, raw, _ = fetch("https://www.who.int" + WHO_VI_DIABETES)
    source = {
        "source_id": "who_vi_diabetes", "url": url, "publisher": "WHO", "language": "vi",
        "retrieved_at": datetime.now(timezone.utc).isoformat(), "snapshot_sha256": digest(raw),
        "topics": ["risk", "symptoms", "prevention", "management", "complications"],
        "rights": {"policy_url": "https://www.who.int/about/policies/publishing/copyright",
                   "distribution": "metadata_only_pending_page_review"},
    }
    structured_document(raw, source)
    with TemporaryDirectory(dir=V2) as staging:
        directory = Path(staging) / destination.name
        directory.mkdir()
        (directory / "snapshot.html").write_bytes(raw)
        write_json(directory / "source.json", source)
        directory.rename(destination)


def fetch_kcb_sources():
    from experiments.fetch_knowledge import fetch

    destination = V2 / "kcb-vi-sources"
    V2.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=V2) as temporary:
        staging = Path(temporary) / destination.name
        staging.mkdir()
        for source_id, path, topics in KCB_SOURCES:
            url, raw, _ = fetch("https://" + KCB_DIABETES_HOST + path)
            if len(raw) > 1048576:
                raise ValueError("KCB snapshot exceeds the preparation size limit")
            source = {
                "source_id": source_id, "url": url, "publisher": "Bộ Y tế", "language": "vi",
                "publisher_unit": "Cục Quản lý Khám, chữa bệnh", "topics": list(topics),
                "retrieved_at": datetime.now(timezone.utc).isoformat(), "snapshot_sha256": digest(raw),
                "published_at": None, "updated_at": None,
                "rights": {"distribution": "metadata_only_pending_page_review"},
            }
            structured_document(raw, source)
            (staging / f"{source_id}.html").write_bytes(raw)
            write_json(staging / f"{source_id}.json", source)
        staging.rename(destination)


def append_kcb_sources(base, target):
    manifest, *_ = load_release(V2, base)
    snapshots = V2 / "kcb-vi-sources"
    additions = [structured_document((snapshots / f"{source_id}.html").read_bytes(),
                                     read_json(snapshots / f"{source_id}.json"))
                 for source_id, _, _ in KCB_SOURCES]
    return append_documents(base, target, manifest, additions)


def append_documents(base, target, manifest, additions):
    embedder = LocalEmbedding(manifest=manifest["embedding"])
    return append_sources(V2, base, target, additions, embedder,
                          lambda text: embedder.tokenizer.encode(text, add_special_tokens=False, verbose=False))


def rechunk(base, target, model=None):
    manifest, *_ = load_release(V2, base)
    embedding_manifest = manifest["embedding"]
    if model:
        embedding_manifest = read_json(V1 / MODELS[model]["manifest"])
        embedding_manifest["runtime"] = {
            name: package_version(name) for name in ("transformers", "sentence-transformers", "torch")
        }
    embedder = LocalEmbedding(manifest=embedding_manifest)
    return rechunk_release(V2, base, target, embedder, embedder.tokenize, read_json(OUTLINES), embedding_manifest)


def build(version, include_vietnamese=False):
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    sources = ROOT / "knowledge" / "sources"
    inventory = read_json(sources / "inventory.json")
    documents = []
    for source in inventory["sources"]:
        if source["indexed"]:
            snapshot = sources / "snapshots" / f'{source["source_id"]}.html'
            documents.append(structured_document(snapshot.read_bytes(), {**source, "language": "en"}))
    if include_vietnamese:
        extra = V2 / "who-vi-source"
        documents.append(structured_document((extra / "snapshot.html").read_bytes(), read_json(extra / "source.json")))
    embedding_manifest = read_json(V1 / "embedding_manifest.json")
    model_directory = V1 / "embedding_model"
    embedding_manifest["runtime"] = {
        name: package_version(name) for name in ("transformers", "sentence-transformers", "torch")
    }
    embedder = LocalEmbedding(model_directory, manifest=embedding_manifest)
    curation = read_json(ROOT / "knowledge" / "graph" / "curation.json")
    return build_release(
        V2, version, documents, curation, embedder,
        lambda text: embedder.tokenizer.encode(text, add_special_tokens=False, verbose=False),
        embedding_manifest,
    )


def extract_kg(version, source, limit, chunk_ids=()):
    from dotenv import load_dotenv

    from src.llm.gemini import GeminiClient
    from src.retrieval.kg_v2 import review_chunk

    if not 1 <= limit <= 20:
        raise ValueError("review limit must be between 1 and 20 passages")
    manifest, _, chunks, graph, _ = verify_release(release_path(V2, version), version)
    candidates = [chunk for chunk in chunks if chunk["source_id"] == source]
    if not candidates:
        raise ValueError("source is missing from the release")
    if chunk_ids:
        if not set(chunk_ids) <= {chunk["chunk_id"] for chunk in candidates} or len(set(chunk_ids)) > limit:
            raise ValueError("selected passages must belong to the source and fit the review limit")
        candidates = [chunk for chunk in candidates if chunk["chunk_id"] in chunk_ids]
    load_dotenv(ROOT / ".env", override=False)
    llm = GeminiClient(os.environ.get("GEMINI_API_KEY"), os.environ.get("GEMINI_MODEL", "gemini-3.8-flash"),
                       request_timeout_seconds=45)
    directory = V2 / "reviews"
    directory.mkdir(exist_ok=True)
    path = directory / (version + "-" + uuid4().hex[:10] + ".json")
    batch = {"version": version, "artifact_hashes": manifest["hashes"], "reviews": []}
    for chunk in candidates[:limit]:
        review = review_chunk(llm, chunk, graph["concepts"])
        batch["reviews"].append(review)
        write_json(path, batch)
        print(json.dumps({"chunk_id": chunk["chunk_id"], "status": review["status"],
                          "checked_edges": sum(row["review_status"] == "source_checked" for row in review["rows"])}),
              flush=True)
        if review["status"] in {"extraction_unavailable", "verification_unavailable"}:
            break
    print(path)


def apply_kg(version, target, review_paths):
    from src.retrieval.kg_v2 import merge_review

    manifest, documents, chunks, graph, vectors = verify_release(release_path(V2, version), version)
    ledgers = []
    for path in review_paths:
        batch = read_json(path)
        if batch["version"] != version or batch["artifact_hashes"] != manifest["hashes"]:
            raise ValueError("review ledger was created against a different release")
        ledgers.extend(batch["reviews"])
    graph = merge_review(graph, chunks, ledgers)
    graph["review_batches"] = [digest(path.read_bytes()) for path in review_paths]
    return save_release(V2, target, documents, chunks, graph, vectors, manifest["embedding"])


def retry_kg(path, *, recheck=False):
    from dotenv import load_dotenv

    from src.llm.gemini import GeminiClient
    from src.retrieval.kg_v2 import resume_review

    batch = read_json(path)
    version = batch["version"]
    manifest, _, chunks, graph, _ = verify_release(release_path(V2, version), version)
    if batch["artifact_hashes"] != manifest["hashes"]:
        raise ValueError("review ledger was created against a different release")
    by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    load_dotenv(ROOT / ".env", override=False)
    llm = GeminiClient(os.environ.get("GEMINI_API_KEY"), os.environ.get("GEMINI_MODEL", "gemini-3.8-flash"),
                       request_timeout_seconds=45)
    target_states = {"checked"} if recheck else {"verification_unavailable", "invalid_verdicts"}
    pending = [i for i, review in enumerate(batch["reviews"]) if review["status"] in target_states]
    if not pending:
        raise ValueError("no matching verification state in the ledger")
    operation = "recheck" if recheck else "retry"
    output = path.with_name(version + "-" + operation + "-" + uuid4().hex[:10] + ".json")
    batch["parent_review_sha256"] = digest(path.read_bytes())
    for i in pending:
        old = batch["reviews"][i]
        batch["reviews"][i] = resume_review(llm, by_id[old["chunk_id"]], graph["concepts"], old, recheck=recheck)
        write_json(output, batch)
        print(batch["reviews"][i]["status"], flush=True)
    print(output)


def clinical_review_queue(manifest, graph):
    priority = {"SUPPORTS_DIAGNOSTIC_ASSESSMENT", "ESTIMATES_RISK", "MEASURED_BY"}
    names = {node["id"]: node["name_vi"] for node in graph["concepts"]}
    pending = [edge for edge in graph["relations"] if edge["review_status"] == "source_checked"]
    pending.sort(key=lambda edge: (edge["predicate"] not in priority, edge["predicate"], edge["id"]))
    return {
        "version": manifest["version"], "graph_sha256": manifest["hashes"]["graph.json"],
        "clinical_human_review": graph["clinical_human_review"],
        "pending_count": len(pending),
        "relations": [
            {**{key: edge[key] for key in ("id", "head", "predicate", "tail", "direction", "condition",
                                          "population", "modality", "review_status", "verification_method")},
             "head_name_vi": names[edge["head"]], "tail_name_vi": names[edge["tail"]],
             "sources": [{key: source[key] for key in ("source_id", "url", "heading", "start", "end",
                                                       "snapshot_sha256", "source_text_sha256", "chunk_ids")}
                         for source in edge["evidence"]]}
            for edge in pending
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    builder = commands.add_parser("build")
    builder.add_argument("version")
    builder.add_argument("--include-vietnamese", action="store_true")
    commands.add_parser("activate").add_argument("version")
    commands.add_parser("rollback")
    commands.add_parser("verify").add_argument("--version")
    queue = commands.add_parser("review-queue")
    queue.add_argument("--version")
    queue.add_argument("output", type=Path)
    commands.add_parser("prepare-reranker")
    commands.add_parser("publish-neo4j").add_argument("--version")
    export = commands.add_parser("export-cypher")
    export.add_argument("output", type=Path)
    export.add_argument("--version")
    commands.add_parser("fetch-sources").add_argument("--bundle", choices=("who", "kcb", "pdf"), default="who")
    for command in ("append-kcb-sources", "append-pdf-sources", "rechunk"):
        append = commands.add_parser(command)
        append.add_argument("base")
        append.add_argument("target")
        if command == "rechunk":
            append.add_argument("--embedding", choices=MODELS, help="move the new release to this model")
    extraction = commands.add_parser("extract-kg")
    extraction.add_argument("version")
    extraction.add_argument("source")
    extraction.add_argument("--limit", type=int, default=1)
    extraction.add_argument("--chunk-id", action="append", default=[])
    application = commands.add_parser("apply-kg")
    application.add_argument("version")
    application.add_argument("target")
    application.add_argument("reviews", type=Path, nargs="+")
    retry = commands.add_parser("retry-kg")
    retry.add_argument("review", type=Path)
    retry.add_argument("--recheck", action="store_true")
    args = parser.parse_args()
    if args.command == "review-queue":
        manifest, _, _, graph, _ = load_release(V2, args.version)
        write_json(args.output, clinical_review_queue(manifest, graph))
        print(args.output)
        return
    if args.command == "extract-kg":
        extract_kg(args.version, args.source, args.limit, args.chunk_id)
        return
    if args.command == "retry-kg":
        retry_kg(args.review, recheck=args.recheck)
        return
    if args.command == "fetch-sources":
        if args.bundle == "kcb":
            fetch_kcb_sources()
            print("Captured the three allowlisted KCB Vietnamese articles.")
        elif args.bundle == "pdf":
            from experiments.rag_pdf_sources import fetch_pdf_sources

            fetch_pdf_sources(V2 / "pdf-sources")
            print("Verified the WHO and CDC PDF snapshots.")
        else:
            fetch_sources()
            print("Captured the allowlisted WHO Vietnamese article.")
        return
    if args.command == "prepare-reranker":
        from src.retrieval.reranker_v2 import prepare
        prepare(V2 / "reranker")
        return
    if args.command == "export-cypher":
        from src.retrieval.neo4j_v2 import export_cypher

        manifest, _, _, graph, _ = load_release(V2, args.version)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(export_cypher(manifest, graph), encoding="utf-8", newline="\n")
        print(args.output)
        return
    if args.command == "publish-neo4j":
        from dotenv import load_dotenv
        from src.retrieval.neo4j_backend import make_driver
        from src.retrieval.neo4j_v2 import Neo4jRagGraph
        load_dotenv(ROOT / ".env", override=False)
        manifest, _, _, graph, _ = load_release(V2, args.version or os.environ.get("RAG_CORPUS_VERSION") or None)
        with make_driver(os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
                         os.environ.get("NEO4J_USER", "neo4j"), os.environ["NEO4J_PASSWORD"]) as driver:
            Neo4jRagGraph(driver, manifest).publish(graph)
        print(json.dumps({"published": manifest["version"], "relations": len(graph["relations"])}))
        return
    if args.command == "build":
        manifest = build(args.version, args.include_vietnamese)
    elif args.command == "append-kcb-sources":
        manifest = append_kcb_sources(args.base, args.target)
    elif args.command == "append-pdf-sources":
        from experiments.rag_pdf_sources import load_pdf_sources

        manifest, *_ = load_release(V2, args.base)
        manifest = append_documents(args.base, args.target, manifest, load_pdf_sources(V2 / "pdf-sources"))
    elif args.command == "rechunk":
        manifest = rechunk(args.base, args.target, args.embedding)
    elif args.command == "apply-kg":
        manifest = apply_kg(args.version, args.target, args.reviews)
    else:
        if args.command == "activate":
            activate(V2, args.version)
        elif args.command == "rollback":
            activate(V2, rollback=True)
        manifest, *_ = load_release(V2, args.version if args.command == "verify" else None)
    print(json.dumps({key: manifest[key] for key in ("version", "sources", "chunks", "relations")}))


if __name__ == "__main__":
    main()
