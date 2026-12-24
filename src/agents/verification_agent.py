"""Verify every report claim, have the refused ones repaired once, then publish only the claims that passed."""
import re
from time import perf_counter

from src.agents.contracts import (
    RagNarrative, VerificationVerdicts, evidence_payload, missing_numbers, normalized_quote, resolve_support_spans,
    source_spans, validate_claims,
)
from src.factors import BY_ID, summary_errors, uncited_factors
from src.llm.gemini import LLMUnavailable

CONFLICT = "conflict_citations_missing"


def claim_errors(narrative, claim, evidence):
    """Errors of one claim alone; a missing opposing source concerns the whole answer."""
    return [error for error in validate_claims(narrative.model_copy(update={"claims": [claim]}), evidence)
            if error != CONFLICT]


def publishable(narrative, claims, evidence):
    """Dropping a claim must not hide one side of a disagreement between sources."""
    if claims and validate_claims(narrative.model_copy(update={"claims": claims}), evidence):
        return []
    return claims


def check_support(claims, state, service):
    """Ask the LLM about each claim. Returns verdicts by position, or None for an unusable reply."""
    result = service.llm.generate(VerificationVerdicts, {
        "question": state.get("standalone_question") or state["question"],
        "claims": [{"claim_id": str(i), **claim.model_dump(exclude_none=True)} for i, claim in claims.items()],
        "evidence": evidence_payload(state["evidence"]),
    }, "VerificationAgent", state["budget"])
    ids = [verdict.claim_id for verdict in result.verdicts]
    if len(ids) != len(claims) or set(ids) != {str(i) for i in claims}:
        return None
    return {int(verdict.claim_id): verdict for verdict in result.verdicts}


def join_repair(accepted, repaired):
    """Put the corrected claims where the first refused one stood. Returns the answer and the accepted positions."""
    known = {normalized_quote(claim.statement) for claim in accepted["claims"].values()}
    fresh = [claim for claim in (repaired.claims if repaired else ())
             if normalized_quote(claim.statement) not in known][:6 - len(known)]
    before = [claim for i, claim in accepted["claims"].items() if i < accepted["first_refused"]]
    after = [claim for i, claim in accepted["claims"].items() if i > accepted["first_refused"]]
    draft = accepted["narrative"]
    update = {"claims": [*before, *fresh, *after]}
    if repaired and isinstance(draft, RagNarrative) and not draft.missing_aspects:
        update["missing_aspects"] = repaired.missing_aspects
    end = len(before) + len(fresh)
    positions = {*range(1, len(before) + 1), *range(end + 1, end + len(after) + 1)}
    return draft.model_copy(update=update), positions, bool(fresh)


def cited_text(claim, evidence):
    ids = {support.chunk_id for support in claim.supports}
    return "\n".join(item["text"] for item in evidence if item["chunk_id"] in ids)


def add_factor_sources(narrative, factor_ids, evidence):
    """Cite the report's own quote for a factor that a summary names without a source. The LLM check follows as usual."""
    claims = []
    for claim in narrative.claims:
        added = []
        for key in uncited_factors(claim.statement, factor_ids, cited_text(claim, evidence)):
            found = next(((item["chunk_id"], span) for item in evidence for span in source_spans(item["text"])
                          if re.search(BY_ID[key].source_terms, span.casefold())), None)
            if found:
                added.append(type(claim.supports[0])(chunk_id=found[0], quote=found[1]))
        claims.append(claim.model_copy(update={"supports": [*claim.supports, *added]}))
    return narrative.model_copy(update={"claims": claims})


def verify_factors(state, tick):
    """The factor texts were checked in advance; here every quote must still stand in its cited passage."""
    passages = {item["chunk_id"]: item["text"] for item in state["evidence"]}
    claims = [claim for claim in state["claims"]
              if all(item["quote"] in passages.get(item["chunk_id"], "") for item in claim["supports"])]
    errors = ["factor_source_unavailable"] if len(claims) < len(state["factor_ids"]) else []
    complete = not errors and state["knowledge_status"] == "ready" and state.get("prediction") is not None
    return {"claims": claims, "retry": False, "status": "complete" if complete else "partial",
            "verification": {"numeric_contract": True, "citation_ids_valid": True,
                             "claim_support": "reviewed_text" if claims else "none",
                             "semantic_llm_verification": "not_requested", "dropped_claims": 0, "errors": errors},
            "trace": [{"agent": "VerificationAgent", "status": "quotes_checked", "seconds": perf_counter()-tick}]}


def run_verification(state, *, service):
    tick = perf_counter()
    if state.get("factor_ids") is not None:
        return verify_factors(state, tick)
    summary = state["mode"] == "summary"
    evidence, budget = state["evidence"], state["budget"]
    draft = narrative = state.get("narrative")
    if isinstance(narrative, RagNarrative):
        narrative = resolve_support_spans(narrative, evidence)
    failed = [] if narrative else [state["narrative_error"]]
    accepted = state.get("accepted_draft")
    approved, unrepaired = set(), 0
    if accepted:
        narrative, positions, repaired = join_repair(accepted, narrative)
        approved = positions if accepted["approved"] else set()
        if not repaired:
            unrepaired = accepted["refused"]
            failed += accepted["errors"]
    if summary and narrative:
        narrative = add_factor_sources(narrative, state["summary_factors"], evidence)
    errors = [*failed, *(validate_claims(narrative, evidence) if narrative else [])]
    if budget.provider_failure:
        errors.append(f"provider_{budget.provider_failure}")

    def can_repair():
        return bool(service.llm is not None and evidence and not budget.provider_failure and state["repairs"] < 1
                    and budget.remaining_seconds > 0 and budget.calls < budget.max_calls)

    numbered = dict(enumerate(narrative.claims, 1)) if narrative else {}
    problems = {i: claim_errors(narrative, claim, evidence) for i, claim in numbered.items()}
    if summary:
        for i, claim in numbered.items():
            personal = summary_errors(claim.statement, state["summary_factors"], cited_text(claim, evidence))
            problems[i] += personal
            errors += personal
    passed = {i: claim for i, claim in numbered.items() if i in approved and not problems[i]}
    candidates = {i: claim for i, claim in numbered.items() if i not in approved and not problems[i]}
    reasons = {}
    semantic = "supported" if passed and not candidates else "not_run"
    # A draft that already needs repair is checked by the LLM after the repair, not twice.
    if candidates and not budget.provider_failure and not (errors and can_repair()):
        try:
            verdicts = check_support(candidates, state, service)
        except LLMUnavailable:
            semantic = "unavailable"
            errors.append("semantic_verification_unavailable")
        else:
            for i, claim in candidates.items() if verdicts else ():
                if verdicts[i].supported:
                    passed[i] = claim
                else:
                    problems[i].append("semantic_support_rejected")
                    reasons[i] = verdicts[i].reason
            semantic = "supported" if verdicts and not reasons else "partially_supported" if passed else "rejected"
            if semantic != "supported":
                errors.append("semantic_support_rejected")
    verified = publishable(narrative, [passed[i] for i in sorted(passed)], evidence)
    if not verified and approved:
        # A repair that hides one side of a disagreement must not take the approved claims with it.
        verified = publishable(accepted["narrative"], list(accepted["claims"].values()), evidence)
    refused = [i for i in numbered if problems[i]]
    # The verifier read the sources and left nothing standing, in this draft or in the one a failed repair replaces.
    all_refused = bool(numbered) and len(refused) == len(numbered) and bool(reasons)
    nothing_supported = not verified and not budget.provider_failure and (
        all_refused or not numbered and state.get("draft_refused", False))

    retry = bool(errors) and can_repair()
    repair_claims, keep = [], None
    if retry and draft:
        sound = passed if reasons else candidates
        if refused and sound and CONFLICT not in errors and publishable(narrative, list(sound.values()), evidence):
            keep = {"narrative": narrative, "claims": dict(sorted(sound.items())), "approved": bool(reasons),
                    "first_refused": refused[0], "refused": len(refused),
                    "errors": list(dict.fromkeys(error for i in refused for error in problems[i]))}
        for i, claim in enumerate(draft.claims, 1):
            if keep and not problems[i]:
                continue
            row = {"claim_id": str(i), "statement": claim.statement,
                   "supports": [support.model_dump(exclude={"quote"}, exclude_none=True) for support in claim.supports],
                   "errors": problems[i]}
            if "unsupported_number" in problems[i]:
                row["missing_numbers"] = missing_numbers(claim, evidence)
            if i in reasons:
                row["reviewer_reason"] = reasons[i]
            repair_claims.append(row)

    missing_aspects = narrative.missing_aspects if isinstance(narrative, RagNarrative) and not summary else []
    dropped = len(numbered) - len(verified) + unrepaired

    claims = [{"statement": claim.statement, "citation_ids": list(dict.fromkeys(s.chunk_id for s in claim.supports)),
               "supports": [s.model_dump(exclude_none=True) for s in claim.supports], "kind": "llm_grounded_claim"}
              for claim in verified] if not retry else []
    if errors and not retry and not claims and not summary and not (state["mode"] == "question" and nothing_supported):
        claims = service.grounded_claims(evidence)
    complete = (not errors and bool(verified) and semantic == "supported"
                and (getattr(service.knowledge, "backend", None) == "neo4j"
                     or getattr(service.knowledge, "version", None) is not None)
                and (state["mode"] == "question" or state.get("prediction") is not None))
    status = "complete" if complete and not missing_aspects else "partial"
    abstained = bool(narrative and narrative.abstain and not verified)
    if state["mode"] == "question" and (not evidence or abstained or not retry and nothing_supported):
        status = "insufficient_evidence"
    if state["mode"] == "question" and state["knowledge_status"] == "unsafe_request":
        status = "refused"
    if summary:
        status = "unavailable" if not claims else "partial" if errors or dropped else "complete"
    return {"claims": claims, "retry": retry, "repairs": state["repairs"]+int(retry), "status": status,
            "repair_claims": repair_claims,
            "missing_aspects": missing_aspects,
            "accepted_draft": keep, "draft_refused": all_refused,
            "verification": {"numeric_contract": True, "citation_ids_valid": True,
                             "claim_support": "llm_verified" if verified else "verbatim_excerpt_only" if claims
                                              else "abstained",
                             "semantic_llm_verification": semantic,
                             "dropped_claims": dropped if verified and not retry else 0, "errors": errors},
            "trace": [{"agent": "VerificationAgent", "status": "repair_requested" if retry else semantic,
                       "seconds": perf_counter()-tick}]}
