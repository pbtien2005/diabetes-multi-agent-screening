"""Generate the evidence-backed report and retrieve missing evidence if needed."""
from time import perf_counter

from src.agents.contracts import (
    GroundedNarrative, RagNarrative, evidence_payload, resolve_support_spans, unsafe_control_request, validate_claims,
)
from src.factors import BY_ID, factor_note
from src.llm.gemini import LLMUnavailable


def _use_supplemental_narrative(initial, evidence, updated, merged):
    initial_checked = resolve_support_spans(initial, evidence)
    if initial.abstain or validate_claims(initial_checked, evidence):
        return True
    updated_checked = resolve_support_spans(updated, merged)
    return (not updated.abstain and len(updated.missing_aspects) <= len(initial.missing_aspects)
            and not validate_claims(updated_checked, merged))


def factor_report(state, tick):
    """Put the reviewed text, the sources and the model comparison of each factor together."""
    values, supports = state["checked"].values, state["factor_supports"]
    passages = {item["chunk_id"]: item for item in state["evidence"]}
    effects = {item["factor"]: item["effect"] for item in (state.get("model_explanation") or {}).get("items", ())}
    notes, claims = [], []
    for key in state["factor_ids"]:
        effect = effects.get(key, "unknown") if BY_ID[key].without else "not_used"
        notes.append(factor_note(key, values, effect, supports.get(key, ()), passages).model_dump(mode="json"))
        if key in supports:
            claims.append({"statement": BY_ID[key].text, "supports": supports[key], "kind": "reviewed_factor_text",
                           "citation_ids": list(dict.fromkeys(item["chunk_id"] for item in supports[key]))})
    return {"factors": notes, "claims": claims,
            "trace": [{"agent": "ReportAgent", "status": "reviewed_text", "seconds": perf_counter()-tick}]}


def run_report(state, *, service):
    tick = perf_counter()
    if state.get("factor_ids") is not None:
        return factor_report(state, tick)
    summary = state["mode"] == "summary"
    role = "SummaryWriter" if summary else "ReportAgent"
    narrative = None
    error = "not_configured" if service.llm is None else "no_evidence"
    evidence = state["evidence"]
    supplemented = state.get("supplemented", False)
    question = state.get("standalone_question") or state["question"] or "Giải thích các thông tin sàng lọc liên quan trong nguồn."
    rag_v2 = getattr(service.knowledge, "version", None) is not None
    schema = RagNarrative if rag_v2 else GroundedNarrative
    calls = []
    if service.llm is not None and state["evidence"]:
        payload = {"question": question, "evidence": evidence_payload(evidence, numbered_spans=rag_v2),
                   "repair_errors": state.get("verification", {}).get("errors", [])}
        if state.get("repair_claims"):
            payload["repair_claims"] = state["repair_claims"]
        accepted = state.get("accepted_draft")
        if accepted:
            payload["accepted_claims"] = [claim.statement for claim in accepted["claims"].values()]
        try:
            narrative = service.llm.generate(schema, payload, role, state["budget"])
            error = ""
        except LLMUnavailable:
            error = "generation_unavailable"
        if (isinstance(narrative, RagNarrative) and narrative.missing_aspects and narrative.followup_query.strip()
                and not summary and not supplemented and not accepted and not unsafe_control_request(narrative.followup_query)
                and state["budget"].remaining_seconds > 0):
            supplemented = True
            bilingual = bool(state["question"]) and getattr(service.knowledge, "bilingual", False)
            additional, status = service.retrieve(narrative.followup_query, rewrites=[] if bilingual else None)
            calls.append({"tool": "supplement", "status": status, "count": len(additional)})
            repack = getattr(service.knowledge, "repack", None)
            if additional and repack:
                try:
                    merged = repack(question, evidence, additional)
                except (RuntimeError, ValueError, KeyError):
                    calls[-1]["status"] = "rerank_unavailable"
                    merged = evidence
                if {item["chunk_id"] for item in merged} != {item["chunk_id"] for item in evidence}:
                    try:
                        updated = service.llm.generate(schema, {
                            "question": question, "evidence": evidence_payload(merged, numbered_spans=rag_v2),
                            "repair_errors": [],
                        }, "ReportAgent", state["budget"])
                    except LLMUnavailable:
                        calls[-1]["status"] = "generation_unavailable"
                    else:
                        if _use_supplemental_narrative(narrative, evidence, updated, merged):
                            narrative, evidence = updated, merged
                        else:
                            calls[-1]["status"] = "initial_evidence_retained"
    return {"narrative": narrative, "narrative_error": error,
            "evidence": evidence, "supplemented": supplemented,
            "trace": [{"agent": "ReportAgent", "status": "generated" if narrative else error,
                       "attempt": state["repairs"]+1, "tools": calls, "seconds": perf_counter()-tick}]}
