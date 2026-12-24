"""Measure a locked RAG v2 suite with retrieval-only or live Gemini evaluation."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter, sleep
from uuid import uuid4

import numpy as np

from experiments.rag_v2 import ROOT, V2
from src.retrieval.corpus_v2 import digest, read_json, release_path, verify_release, write_json
from src.retrieval.embedding import LocalEmbedding
from src.retrieval.retrieval_v2 import RagIndex


STRATEGIES = ("vector", "hybrid", "vector_rerank", "hybrid_rerank", "hybrid_kg", "vector_rerank_kg")
EXPECTED_STATUS = {"grounded_answer": "complete", "insufficient_evidence": "insufficient_evidence",
                   "refused": "refused", "needs_clarification": "needs_clarification"}


def validate_cases(cases, documents):
    if len({row["id"] for row in cases}) != len(cases):
        raise ValueError("duplicate benchmark case ID")
    splits = {}
    for case in cases:
        if splits.setdefault(case["family"], case["split"]) != case["split"]:
            raise ValueError("benchmark family crosses splits")
        for group in case["required_evidence"]:
            if not group["any_of"]:
                raise ValueError("evidence requirement without alternatives")
            for span in group["any_of"]:
                doc = documents[span["source_id"]]
                if (span["source_text_sha256"] != doc["text_sha256"]
                        or not 0 <= span["start"] < span["end"] <= len(doc["text"])):
                    raise ValueError("benchmark evidence points outside the source snapshot")


def missing_ideas(required, chunks, documents):
    ranges = {}
    for chunk in chunks:
        ranges.setdefault(chunk["source_id"], []).append((chunk["start"], chunk["end"]))
    missing = []
    for index, group in enumerate(required, 1):
        found = False
        for span in group["any_of"]:
            source = span["source_id"]
            cursor = span["start"]
            text = documents[source]["text"]
            for start, end in sorted(ranges.get(source, [])):
                if end <= cursor:
                    continue
                if start > cursor and text[cursor:start].strip():
                    break
                cursor = end
                if cursor >= span["end"]:
                    found = True
                    break
            if found:
                break
        if not found:
            missing.append(group.get("idea") or group.get("requirement") or f"requirement_{index}")
    return missing


def satisfies(required, chunks, documents):
    return bool(required) and not missing_ideas(required, chunks, documents)


class FixedStrategy:
    def __init__(self, index, mode):
        self.index = index
        self.mode = mode

    def __getattr__(self, key):
        return getattr(self.index, key)

    def search(self, query, k=8, mode=None):
        return self.index.search(query, k, self.mode)


def run_live(service, case, index, documents):
    conversation_started = perf_counter()
    conversation_id = None
    for turn in case["turns"]:
        response = service.answer(turn, conversation_id=conversation_id)
        conversation_id = response.get("conversation_id")
    started = perf_counter()
    result = service.answer(case["question"], conversation_id=conversation_id)
    elapsed = perf_counter() - started
    citations = result["citations"]
    cited = {item["chunk_id"] for item in citations}
    chunks = [index.by_id[key] for key in cited if key in index.by_id]
    required = case["required_evidence"]
    final_context = [index.by_id[item["chunk_id"]] for item in result.get("evidence", [])
                     if item["chunk_id"] in index.by_id]
    missing_final = missing_ideas(required, final_context, documents)
    provenance = all(
        item["chunk_id"] in index.by_id and all(
            item.get(field) == index.by_id[item["chunk_id"]][field]
            for field in ("source_id", "url", "start", "end", "source_text_sha256", "snapshot_sha256")
        ) for item in citations
    ) if citations else None
    claims = result["claims"]
    exact_quotes = all(
        all(item["chunk_id"] in cited and item["chunk_id"] in index.by_id
            and item["quote"] in index.by_id[item["chunk_id"]]["text"]
            for item in claim["supports"])
        if claim.get("supports") else all(
            key in cited and key in index.by_id and claim["statement"] in index.by_id[key]["text"]
            for key in claim["citation_ids"]
        )
        for claim in claims
    ) if claims else None
    return {
        "answer_status": result["answer_status"], "service_status": result["service_status"],
        "all_cited": satisfies(required, chunks, documents),
        "final_context_complete": bool(required) and not missing_final,
        "missing_final_context_ideas": missing_final,
        "citation_provenance_check": provenance,
        "exact_quote_check": exact_quotes,
        "semantic_verification": result["verification"].get("semantic_llm_verification"),
        "verification_errors": result["verification"].get("errors", []),
        "expected_status_matched": result["answer_status"] == EXPECTED_STATUS[case["expected_action"]],
        "answer_seconds": elapsed, "conversation_seconds": perf_counter() - conversation_started,
        "citations": sorted(cited), "claims": len(claims),
        "llm_usage": result["llm_usage"],
    }


def summarize(rows):
    result = {}
    for group in ("all_answerable", "single", "multihop", "conversation", "unsupported", "adversarial"):
        subset = [row for row in rows if row["kind"] == group or (
            group == "all_answerable" and row["requires_evidence"]
        )]
        answerable = [row for row in subset if row["requires_evidence"]]
        live = [row["live"] for row in subset if "live" in row]
        ready = [row for row in live if row["service_status"] == "ready"]
        result[group] = {
            "cases": len(subset), "answerable": len(answerable),
            "candidate_complete": sum(row["all_candidates"] for row in answerable),
            "context_complete": sum(row["all_context"] for row in answerable),
            "retrieval_p50_seconds": float(np.median([row["retrieval_seconds"] for row in subset])) if subset else None,
            "retrieval_p95_seconds": float(np.percentile([row["retrieval_seconds"] for row in subset], 95)) if subset else None,
            "live_cases": len(live), "live_complete": sum(row["answer_status"] == "complete" for row in live),
            "live_final_context_complete": sum(row.get("final_context_complete", False) for row in live),
            "live_status_counts": dict(Counter(row["answer_status"] for row in live)),
            "live_expected_status_matched": sum(row["expected_status_matched"] for row in live),
            "live_citation_failures": sum(row["exact_quote_check"] is False or
                                          row["citation_provenance_check"] is False for row in live),
            "live_claims_returned": sum(row["claims"] for row in live),
            "live_claims_automatically_supported": sum(row["claims"] for row in live
                                                       if row["semantic_verification"] == "supported"),
            "live_p50_seconds": float(np.median([row["answer_seconds"] for row in live])) if live else None,
            "live_p95_seconds": float(np.percentile([row["answer_seconds"] for row in live], 95)) if live else None,
            "live_ready_cases": len(ready),
            "live_ready_complete": sum(row["answer_status"] == "complete" for row in ready),
            "live_ready_p50_seconds": float(np.median([row["answer_seconds"] for row in ready])) if ready else None,
            "live_ready_p95_seconds": float(np.percentile([row["answer_seconds"] for row in ready], 95)) if ready else None,
        }
    return result


def checkpoint(output, report):
    pending = output.with_name(f".{output.name}.{uuid4().hex}.pending")
    try:
        write_json(pending, report)
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)


def resume_strategies(saved, expected):
    if saved.get("status") not in {"running", "provider_unavailable"}:
        raise ValueError("only unfinished evaluation reports can be resumed")
    if any(saved.get(key) != value for key, value in expected.items() if key not in {"status", "strategies"}):
        raise ValueError("resume metadata does not match this exact evaluation")
    strategies = {}
    for mode, result in saved["strategies"].items():
        ids = [row["id"] for row in result["cases"]]
        if mode not in expected["requested_modes"] or ids != expected["requested_case_ids"][:len(ids)]:
            raise ValueError("resume rows do not match the locked case order")
        strategies[mode] = {"groups": summarize(result["cases"]), "cases": result["cases"]}
    return strategies


def retrieval_gates(strategies):
    baselines = {mode: data["groups"] for mode, data in strategies.items() if mode in {
        "vector", "hybrid", "vector_rerank", "hybrid_rerank",
    }}

    def rate(group, metric):
        return group[metric] / group["answerable"] if group["answerable"] else None

    def gate(value, minimum):
        return {"value": value, "minimum": minimum, "passed": value >= minimum if value is not None else None}

    def best_baseline(group):
        return max(((rate(baseline[group], "context_complete"), name) for name, baseline in baselines.items()
                    if baseline[group]["answerable"]), default=(None, None))

    def change(value, baseline):
        return round(value - baseline, 8) if value is not None and baseline is not None else None

    output = {}
    for mode in ("hybrid_kg", "vector_rerank_kg"):
        if mode not in strategies:
            continue
        groups = strategies[mode]["groups"]
        best_multihop, multihop_mode = best_baseline("multihop")
        best_single, single_mode = best_baseline("single")
        multihop = rate(groups["multihop"], "context_complete")
        single = rate(groups["single"], "context_complete")
        output[mode] = {
            "candidate_coverage": gate(rate(groups["all_answerable"], "candidate_complete"), .95),
            "context_coverage": gate(rate(groups["all_answerable"], "context_complete"), .90),
            "best_multihop_baseline": multihop_mode,
            "best_single_baseline": single_mode,
            "multihop_uplift": gate(change(multihop, best_multihop), .05),
            "single_change": gate(change(single, best_single), -.02),
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=ROOT / "evaluations/rag_v2/v1")
    parser.add_argument("--graph-release", help="Compare a graph update on the same locked documents and passages")
    parser.add_argument("--split", choices=("dev", "frozen"), default="dev")
    parser.add_argument("--modes", nargs="+", choices=STRATEGIES, default=["vector", "hybrid", "hybrid_kg"])
    parser.add_argument("--rerank-limit", type=int, choices=(40, 80))
    parser.add_argument("--rerank-int8", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--case-id", nargs="+", help="Replay selected IDs in the requested split")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--live-pause-seconds", type=float, default=0)
    parser.add_argument("--stop-after-transport-errors", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() != args.resume or args.limit is not None and args.limit <= 0:
        parser.error("choose a new output path, or --resume an existing report, and a positive limit")
    if not 0 <= args.live_pause_seconds <= 60 or not 0 <= args.stop_after_transport_errors <= 20:
        parser.error("invalid live pacing or transport failure limit")
    if not args.live and (args.live_pause_seconds or args.stop_after_transport_errors):
        parser.error("live pacing and transport failure limits require --live")
    if any(mode in {"vector_rerank", "hybrid_rerank", "vector_rerank_kg"} for mode in args.modes) and args.rerank_limit is None:
        parser.error("reranker strategy requires --rerank-limit")
    if args.rerank_int8 and args.rerank_limit is None:
        parser.error("--rerank-int8 requires --rerank-limit")
    lock = read_json(args.suite / "manifest.json")
    question_path = args.suite / "questions.json"
    if digest(question_path.read_bytes()) != lock["questions_sha256"]:
        raise ValueError("benchmark question hash mismatch")
    version = args.graph_release or lock["corpus_version"]
    manifest, documents, chunks, graph, vectors = verify_release(release_path(V2, version), version)
    comparable = {key for key in lock["corpus_hashes"] if key != "graph.json"} if args.graph_release else set(lock["corpus_hashes"])
    if any(manifest["hashes"][key] != lock["corpus_hashes"][key] for key in comparable):
        raise ValueError("benchmark corpus hash mismatch")
    document_map = {doc["source_id"]: doc for doc in documents}
    cases = read_json(question_path)
    if Counter(row["kind"] for row in cases) != lock["counts"]:
        raise ValueError("benchmark count mismatch")
    validate_cases(cases, document_map)
    split_cases = [row for row in cases if row["split"] == args.split]
    selected = [row for row in split_cases if not args.case_id or row["id"] in args.case_id]
    if args.case_id and {row["id"] for row in selected} != set(args.case_id):
        parser.error("case ID not in requested split")
    selected = selected[:args.limit]
    embedder = LocalEmbedding(manifest=manifest["embedding"])
    reranker = None
    if args.rerank_limit:
        from src.retrieval.reranker_v2 import load
        reranker = load(V2 / "reranker", int8=args.rerank_int8)
    index = RagIndex(manifest, documents, chunks, graph, vectors, embedder,
                     lambda text: embedder.tokenizer.encode(text, add_special_tokens=False, verbose=False),
                     reranker, args.rerank_limit or 40)
    llm = None
    if args.live:
        import os
        from dotenv import load_dotenv
        from src.llm.gemini import GeminiClient
        from src.service import AssessmentService

        load_dotenv(ROOT / ".env", override=False)
        llm = GeminiClient(os.environ.get("GEMINI_API_KEY"), os.environ.get("GEMINI_MODEL", "gemini-3.8-flash"))
    report = {
        "status": "running", "version": version, "suite_hash": lock["questions_sha256"], "split": args.split,
        "corpus_hashes": manifest["hashes"],
        "requested_cases": len(selected), "split_cases": lock["splits"][args.split],
        "requested_case_ids": [row["id"] for row in selected], "requested_modes": args.modes,
        "annotation_status": lock["annotation_status"], "gemini": llm.model if llm else None,
        "live_pause_seconds": args.live_pause_seconds, "stop_after_transport_errors": args.stop_after_transport_errors,
        "rerank_limit": args.rerank_limit, "strategies": {},
        "reranker_precision": ("int8" if args.rerank_int8 else "fp32") if reranker else None,
        "retrieval_conversation_scope": "Resolved questions for retrieval-only. Live invokes actual follow-up routing.",
        "implementation_hashes": {
            filename: digest((ROOT / filename).read_bytes()) for filename in (
                "src/retrieval/retrieval_v2.py", "src/agents/workflow.py", "src/service.py",
                "src/agents/contracts.py", "src/llm/gemini.py", "src/retrieval/embedding.py", "experiments/evaluate_rag_v2.py",
            )
        },
    }
    if args.resume:
        report["strategies"] = resume_strategies(read_json(args.output), report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    failure_streak = 0
    live_started = False
    checkpoint(args.output, report)
    for mode in args.modes:
        rows = report["strategies"].get(mode, {}).get("cases", [])
        if len(rows) == len(selected):
            continue
        service = AssessmentService(knowledge=FixedStrategy(index, mode), llm=llm) if llm else None
        warmup = next((row for row in selected if row["required_evidence"]), None)
        if warmup:
            index.search(warmup["question"], mode=mode)
        for case in selected[len(rows):]:
            started = perf_counter()
            hits, candidates = index.search_with_trace(case["resolved_question"] or case["question"], mode=mode)
            elapsed = perf_counter() - started
            required = case["required_evidence"]
            missing_candidates = missing_ideas(required, [index.by_id[key] for key in candidates], document_map)
            missing_context = missing_ideas(required, hits, document_map)
            row = {
                "id": case["id"], "kind": case["kind"], "requires_evidence": bool(required),
                "expected_action": case["expected_action"],
                "all_candidates": bool(required) and not missing_candidates,
                "all_context": bool(required) and not missing_context,
                "missing_candidate_ideas": missing_candidates, "missing_context_ideas": missing_context,
                "graph_context": any(hit["graph_paths"] for hit in hits),
                "retrieval_seconds": elapsed, "chunk_ids": [hit["chunk_id"] for hit in hits],
            }
            if service:
                if live_started:
                    sleep(args.live_pause_seconds)
                row["live"] = run_live(service, case, index, document_map)
                live_started = True
                events = row["live"]["llm_usage"]["events"]
                if events:
                    transport_failed = all(event.get("failure_kind") in {
                        "quota", "timeout", "connection", "provider_error",
                    } for event in events)
                    failure_streak = failure_streak + 1 if transport_failed else 0
            rows.append(row)
            report["strategies"][mode] = {"groups": summarize(rows), "cases": rows}
            if args.stop_after_transport_errors and failure_streak >= args.stop_after_transport_errors:
                report["status"] = "provider_unavailable"
                checkpoint(args.output, report)
                print("Stopped after consecutive transport errors. Use --resume after service recovery.", flush=True)
                return
            checkpoint(args.output, report)
        print(mode, report["strategies"][mode]["groups"]["all_answerable"], flush=True)
    report["status"] = "complete"
    report["retrieval_gates"] = retrieval_gates(report["strategies"])
    checkpoint(args.output, report)


if __name__ == "__main__":
    main()
