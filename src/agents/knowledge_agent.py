"""Retrieve source evidence and handle bounded search tool selection."""
from time import perf_counter

from src.agents.contracts import (
    SearchQueries, ToolSelection, evidence_payload, is_safe_rewrite, safe_search_queries, unsafe_control_request,
)
from src.llm.gemini import LLMUnavailable


NO_REWRITE = SearchQueries(queries=[])


def rewrite_question(question, history, budget, llm):
    """Ask the LLM for bilingual search queries and, in a conversation, a self-contained question.

    No queries means: search the question as written.
    """
    if llm is None:
        return NO_REWRITE, "not_configured"
    start = len(budget.events)
    try:
        result = llm.generate(SearchQueries, {"question": question, **({"earlier_turns": history} if history else {})},
                              "QueryRewriter", budget)
    except LLMUnavailable:
        # The search below still runs on the original wording, so the answer is not lost.
        budget.mark_recovered(start)
        return NO_REWRITE, "unavailable"
    source = "\n".join([question, *(text for turn in history for text in turn.values())])
    standalone = result.standalone_question.strip()
    if not history or not is_safe_rewrite(source, standalone):
        standalone = ""
    queries = safe_search_queries(source, result.queries)
    if history and not standalone and not queries:
        # The model could not resolve the reference: let the earlier questions supply the topic.
        standalone = "\n".join([question, "Tiếp nối câu hỏi: " + " ".join(turn["question"] for turn in history)])
    return (result.model_copy(update={"queries": queries, "standalone_question": standalone}),
            "rewritten" if queries else "original_question")


def run_knowledge(state, *, service):
    tick = perf_counter()
    if state.get("factor_ids") is not None:
        evidence, supports, status = service.factor_evidence(state["factor_ids"])
        return {"evidence": evidence, "factor_supports": supports, "knowledge_status": status,
                "trace": [{"agent": "KnowledgeAgent", "status": status,
                           "tools": [{"tool": "factor_lookup", "status": status, "count": len(evidence)}],
                           "backend": getattr(service.knowledge, "backend", None),
                           "seconds": perf_counter()-tick}]}
    if unsafe_control_request(state["question"]):
        return {"evidence": [], "knowledge_status": "unsafe_request",
                "trace": [{"agent": "KnowledgeAgent", "status": "unsafe_request",
                           "seconds": perf_counter()-tick}]}
    query = state["question"] or service.profile_query(state["checked"].values)
    tools = []
    standalone = ""
    if state["question"] and getattr(service.knowledge, "bilingual", False):
        rewrite, rewrite_status = rewrite_question(query, state.get("history") or [], state["budget"], service.llm)
        standalone = rewrite.standalone_question
        tools.append({"tool": "rewrite", "status": rewrite_status, "count": len(rewrite.queries)})
        if (rewrite.unclear and not state.get("history") and not rewrite.queries
                and not service.knowledge.linked_entities(query)):
            evidence, status = [], "unclear_question"
        else:
            evidence, status = service.retrieve(standalone or query, rewrites=rewrite.queries)
    else:
        evidence, status = service.retrieve(query)
    if (service.llm is not None and service.knowledge is not None
            and getattr(service.knowledge, "version", None) is None):
        for _ in range(2):
            try:
                plan = service.llm.generate(ToolSelection,
                    {"question": query, "evidence": evidence_payload(evidence)},
                    "KnowledgeAgent", state["budget"])
            except LLMUnavailable:
                tools.append({"tool": "selection_unavailable"})
                break
            if plan.tool == "finish":
                tools.append({"tool": "finish"})
                break
            modes = {"keyword_search": "lexical", "semantic_search": "vector",
                     "graph_search": "graph", "hybrid_search": "hybrid_kg"}
            additional, tool_status = service.retrieve(plan.query, mode=modes[plan.tool])
            tools.append({"tool": plan.tool, "status": tool_status, "count": len(additional)})
            # Keep an actual top-eight context. No question text is placed in traces.
            by_id = {item["chunk_id"]: item for item in additional+evidence}
            evidence = list(by_id.values())[:8]
            if additional:
                status = "ready"
    return {"evidence": evidence, "knowledge_status": status, "standalone_question": standalone,
            "trace": [{"agent": "KnowledgeAgent", "status": status, "tools": tools,
                       "backend": getattr(service.knowledge, "backend", None),
                       "seconds": perf_counter()-tick}]}
