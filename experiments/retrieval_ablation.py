"""Turn off one retrieval component at a time and count questions whose context holds all marked evidence.

Uses saved query rewrites (reports/rag_v2/ablation_queries.json), so it calls no language model.
Run: python -m experiments.retrieval_ablation
"""
import csv
from functools import lru_cache
import json
from types import SimpleNamespace

import src.retrieval.retrieval_v2 as retrieval
from experiments.evaluate_rag_v2 import missing_ideas
from experiments.rag_v2 import ROOT

REPORTS = ROOT / "reports/rag_v2"
QUERIES, OUTPUT = REPORTS / "ablation_queries.json", REPORTS / "ablation.csv"
SETUPS = {"full": {}, "no_rewrite": {"rewrite": False}, "no_vector": {"weights": (0, 1)}, "no_keywords": {"weights": (1, 0)},
          "vietnamese_only": {"languages": ("vi",)}, "english_only": {"languages": ("en",)}, "no_graph": {"graph": 0}}


def main():
    index = retrieval.RagIndex.from_release(ROOT / "knowledge/rag_v2")
    size, graph_places, normal = len(index.chunks), retrieval.GRAPH_PLACES, index.language_ranking
    index.embedder.query = lru_cache(None)(index.embedder.query)
    index.tokenize = lru_cache(None)(index.tokenize)
    for name in ("dense_ranking", "sparse_ranking"):
        full = lru_cache(None)(lambda query, ranking=getattr(index, name): tuple(ranking(query, size)))
        setattr(index, name, lambda query, limit, full=full: list(full(query)[:limit]))
    # These do not depend on the setup, so each is computed once per question.
    for name in ("linked_entities", "retrieval_query", "search"):
        setattr(index, name, lru_cache(None)(getattr(index, name)))
    language = {chunk["chunk_id"]: index.documents[chunk["source_id"]]["language"] for chunk in index.chunks}
    questions = json.loads(QUERIES.read_text(encoding="utf-8"))
    rows = []
    for setup, options in SETUPS.items():
        weights, languages = options.get("weights"), options.get("languages", ("vi", "en"))

        def ranking(query, lang):
            if lang not in languages:
                return []
            if weights is None:
                return normal(query, lang)
            source, limit = (index.dense_ranking, 80) if weights[0] else (index.sparse_ranking, 40)
            return [key for key in source(query, size) if language[key] == lang][:limit]

        index.language_ranking = ranking
        retrieval.GRAPH_PLACES = options.get("graph", graph_places)
        for item in questions:
            rewrites = [SimpleNamespace(**q) for q in item["queries"]] if options.get("rewrite", True) else []
            hits = index.search_bilingual(item["question"], rewrites)
            rows.append({"setup": setup, "suite": item["suite"], "id": item["id"], "chunks": len(hits),
                         "complete": not missing_ideas(item["required"], hits, index.documents)})
    with OUTPUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    base = {(r["suite"], r["id"]): r["complete"] for r in rows if r["setup"] == "full"}
    for setup in SETUPS:
        part = [r for r in rows if r["setup"] == setup]
        qa = [r for r in part if r["suite"].startswith("qa_content")]
        lost = sum(base[r["suite"], r["id"]] and not r["complete"] for r in part)
        gained = sum(r["complete"] and not base[r["suite"], r["id"]] for r in part)
        print(f"{setup:16} {sum(r['complete'] for r in part)}/{len(part)}  qa_content {sum(r['complete'] for r in qa)}/{len(qa)}  "
              f"lost {lost} gained {gained}  chunks {sum(r['chunks'] for r in part) / len(part):.1f}")


if __name__ == "__main__":
    main()
