"""Measure evidence packing with different per-document diversity limits on dev."""

from functools import lru_cache

from experiments.benchmark_rag_v2_sentence_ranking import RELEASE, SUITES, dev_cases
from experiments.evaluate_rag_v2 import checkpoint, missing_ideas
from experiments.rag_v2 import ROOT, V2
from src.retrieval.corpus_v2 import digest
from src.retrieval.retrieval_v2 import RagIndex


class CachedRagIndex(RagIndex):
    @lru_cache(maxsize=512)
    def dense_ranking(self, query, limit):
        return super().dense_ranking(query, limit)

    @lru_cache(maxsize=512)
    def sparse_ranking(self, query, limit):
        return super().sparse_ranking(query, limit)


def measure(index, cases):
    result = []
    for case in cases:
        question = case["resolved_question"] or case["question"]
        hits = index.search(question)
        missing = missing_ideas(case["required_evidence"], hits, index.documents)
        result.append({"id": case["id"], "kind": case["kind"], "missing": missing,
                       "chunk_ids": [hit["chunk_id"] for hit in hits]})
    return {"context_complete": sum(not row["missing"] for row in result),
            "multihop_complete": sum(row["kind"] == "multihop" and not row["missing"] for row in result),
            "cases": result}


def main():
    output = ROOT / "reports/rag_v2/source_diversity_dev_reviewed4.json"
    if output.exists():
        raise FileExistsError(output)
    index = CachedRagIndex.from_release(V2, version=RELEASE)
    report = {"status": "running", "version": RELEASE, "corpus_hashes": index.manifest["hashes"],
              "retrieval_sha256": digest((ROOT / "src/retrieval/retrieval_v2.py").read_bytes()),
              "mode": "hybrid_kg", "split": "dev", "latency_measured": False, "suites": {}}
    for name in SUITES:
        suite_hash, cases = dev_cases(name, index.manifest, index.documents)
        cases = [case for case in cases if case["required_evidence"]]
        results = {}
        for limit in (3, 4, 5, 8):
            index.source_diversity_limit = limit
            results[str(limit)] = measure(index, cases)
        report["suites"][name] = {"suite_hash": suite_hash, "cases": len(cases), "results": results}
        print(name, {limit: result["context_complete"] for limit, result in results.items()}, flush=True)
        checkpoint(output, report)
    report["status"] = "complete"
    checkpoint(output, report)


if __name__ == "__main__":
    main()
