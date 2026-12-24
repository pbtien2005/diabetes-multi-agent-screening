"""Measure RAG v2 retrieval on the existing development passages only."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from src.evaluation.retrieval import compact
from src.retrieval.corpus_v2 import read_json, write_json
from src.retrieval.embedding import LocalEmbedding
from src.retrieval.reranker_v2 import load
from src.retrieval.retrieval_v2 import RagIndex


ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "knowledge" / "rag_v2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    questions = [row for row in read_json(ROOT / "evaluations/retrieval_v1/questions.json")
                 if row["split"] == "dev" and row["kind"] == "answerable"]
    embedder = LocalEmbedding()
    reranker = None if args.baseline_only else load(V2 / "reranker")
    index = RagIndex.from_release(V2, embedder, reranker)
    by_source = {}
    for question in questions:
        for span in question["gold_spans"]:
            source = span["source_id"]
            if source not in by_source:
                by_source[source] = read_json(ROOT / "knowledge/sources/documents" / (source + ".json"))
    gold = {}
    for question in questions:
        groups = []
        for span in question["gold_spans"]:
            source = span["source_id"]
            text = by_source[source]["sections"][span["section_index"]]["text"]
            quote = compact(text[span["char_start"]:span["char_end"]])
            groups.append({chunk["chunk_id"] for chunk in index.chunks if chunk["source_id"] == source
                           and quote in compact(chunk["text"])})
        gold[question["id"]] = groups
    index.search(questions[0]["question"], mode="hybrid_rerank" if reranker else "vector")
    output = {}
    settings = [("vector", 40), ("hybrid", 40), ("hybrid_kg", 40)]
    if reranker:
        settings += [(mode, size) for mode in ("vector_rerank", "hybrid_rerank", "hybrid_kg")
                     for size in (40, 80) if (mode, size) != ("hybrid_kg", 40)]
    for mode, size in settings:
        index.rerank_limit = size
        rows = []
        for question in questions:
            tick = perf_counter()
            hits = index.search(question["question"], mode=mode)
            elapsed = perf_counter() - tick
            groups = gold[question["id"]]
            ids = [hit["chunk_id"] for hit in hits]
            rows.append({"id": question["id"], "mapped": all(groups),
                         "all_at_5": all(set(ids[:5]) & group for group in groups),
                         "all_at_8": all(set(ids) & group for group in groups),
                         "seconds": elapsed, "chunk_ids": ids})
        key = f"{mode}:{size}"
        output[key] = {
            "matched_at_5": sum(row["all_at_5"] for row in rows),
            "matched_at_8": sum(row["all_at_8"] for row in rows),
            "p50_seconds": float(np.median([row["seconds"] for row in rows])),
            "p95_seconds": float(np.percentile([row["seconds"] for row in rows], 95)),
            "rows": rows,
        }
        print(key, {k: v for k, v in output[key].items() if k != "rows"}, flush=True)
    directory = ROOT / "reports" / "rag_v2"
    directory.mkdir(exist_ok=True)
    write_json(directory / ("retrieval_dev_baseline.json" if args.baseline_only else "retrieval_dev.json"), {
        "scope": "Legacy dev references projected to v2 by exact source text. Retrieval only.",
        "version": index.version, "questions": len(questions),
        "mapped_questions": sum(all(groups) for groups in gold.values()), "strategies": output,
    })


if __name__ == "__main__":
    main()
