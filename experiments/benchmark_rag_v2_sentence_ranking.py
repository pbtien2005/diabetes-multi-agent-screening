"""Compare passage and sentence-level E5 scores on locked development cases."""

from functools import lru_cache
import re

import numpy as np

from experiments.evaluate_rag_v2 import checkpoint, missing_ideas, validate_cases
from experiments.rag_v2 import ROOT, V2
from src.retrieval.corpus_v2 import digest, read_json, release_path, verify_release
from src.retrieval.embedding import LocalEmbedding
from src.retrieval.retrieval_v2 import RagIndex
from src.retrieval.search import embedding_query


RELEASE = "v2-vi-reviewed4"
SUITES = ("confirmation_v1", "confirmation_v2", "independent_v1")
WEIGHTS = (0.0, .25, .50, .75)
MODES = ("vector", "hybrid", "hybrid_kg")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")


def sentence_index(chunks, embedder):
    owners = []
    sentences = []
    for index, chunk in enumerate(chunks):
        pieces = [piece.strip() for piece in SENTENCE_END.split(chunk["text"]) if len(piece.split()) >= 4]
        for sentence in pieces or [chunk["text"]]:
            owners.append(index)
            sentences.append("\n".join(filter(None, (chunk.get("context_prefix"), sentence))))
    return np.asarray(owners), embedder.passages(sentences)


class SentenceRankingIndex(RagIndex):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.owners, self.sentence_vectors = sentence_index(self.chunks, self.embedder)
        self.sentence_weight = 0.0

    @lru_cache(maxsize=256)
    def score(self, query):
        vector = self.embedder.query(embedding_query(self.retrieval_query(query)))
        passage_scores = self.vectors @ vector
        sentence_scores = np.full(len(self.chunks), -np.inf, dtype=np.float32)
        np.maximum.at(sentence_scores, self.owners, self.sentence_vectors @ vector)
        return passage_scores, sentence_scores

    def dense_ranking(self, query, limit):
        passage, sentence = self.score(query)
        ranking = self.prefer_content(query, [self.chunks[i]["chunk_id"] for i in np.argsort(-passage, kind="stable")])
        pool = ranking[:limit]
        if not self.sentence_weight:
            return pool
        combined = (1 - self.sentence_weight) * passage + self.sentence_weight * sentence
        scores = {chunk["chunk_id"]: score for chunk, score in zip(self.chunks, combined, strict=True)}
        return self.prefer_content(query, sorted(pool, key=lambda key: -scores[key]))


def dev_cases(name, corpus, documents):
    directory = ROOT / "evaluations/rag_v2" / name
    manifest = read_json(directory / "manifest.json")
    questions = directory / "questions.json"
    if (digest(questions.read_bytes()) != manifest["questions_sha256"] or
            any(corpus["hashes"][key] != value for key, value in manifest["corpus_hashes"].items() if key != "graph.json")):
        raise ValueError(f"locked suite or corpus mismatch: {name}")
    cases = read_json(questions)
    validate_cases(cases, documents)
    return manifest["questions_sha256"], [row for row in cases if row["split"] == "dev"]


def main():
    target = ROOT / "reports/rag_v2/sentence_ranking_dev_reviewed4.json"
    if target.exists():
        raise FileExistsError(target)
    manifest, documents, chunks, graph, vectors = verify_release(release_path(V2, RELEASE), RELEASE)
    document_map = {doc["source_id"]: doc for doc in documents}
    embedder = LocalEmbedding(manifest=manifest["embedding"])
    index = SentenceRankingIndex(manifest, documents, chunks, graph, vectors, embedder,
                                 lambda text: embedder.tokenizer.encode(text, add_special_tokens=False, verbose=False))
    report = {"status": "running", "version": RELEASE, "corpus_hashes": manifest["hashes"],
              "sentence_count": len(index.owners), "split": "dev", "latency_measured": False, "suites": {}}
    for name in SUITES:
        suite_hash, cases = dev_cases(name, manifest, document_map)
        results = {}
        for weight in WEIGHTS:
            index.sentence_weight = weight
            measurements = {}
            for mode in MODES:
                rows = []
                for case in cases:
                    hits, ids = index.search_with_trace(case["resolved_question"] or case["question"], mode=mode)
                    required = case["required_evidence"]
                    rows.append({"id": case["id"], "kind": case["kind"],
                                 "candidate_missing": missing_ideas(required, [index.by_id[key] for key in ids], document_map),
                                 "context_missing": missing_ideas(required, hits, document_map)})
                measurements[mode] = {"context_complete": sum(not row["context_missing"] for row in rows), "cases": rows}
            results[str(weight)] = measurements
        report["suites"][name] = {"suite_hash": suite_hash, "cases": len(cases), "results": results}
        print(name, {weight: {mode: metrics["context_complete"] for mode, metrics in modes.items()}
                     for weight, modes in results.items()}, flush=True)
        checkpoint(target, report)
    report["status"] = "complete"
    checkpoint(target, report)


if __name__ == "__main__":
    main()
