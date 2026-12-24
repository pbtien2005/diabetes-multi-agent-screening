"""Actual LangGraph fan-out/fan-in with bounded report repair and tool selection."""
from functools import partial
from operator import add
from typing import Annotated, TypedDict

from langgraph.graph import StateGraph, START, END
from langsmith import tracing_context

from src.agents.knowledge_agent import run_knowledge
from src.agents.prediction_agent import run_prediction
from src.agents.profile_agent import run_profile
from src.agents.report_agent import run_report
from src.agents.verification_agent import run_verification
from src.llm.gemini import CallBudget


class AgentState(TypedDict, total=False):
    mode: str
    input_profile: dict
    answers: object
    factor_ids: list[str] | None
    factor_supports: dict
    factors: list[dict]
    summary_factors: list[str]
    question: str | None
    history: list[dict]
    standalone_question: str
    checked: object
    prediction: object
    model_explanation: dict | None
    evidence: list
    knowledge_status: str
    narrative: object
    narrative_error: str
    claims: list
    verification: dict
    repairs: int
    repair_claims: list[dict]
    accepted_draft: dict | None
    draft_refused: bool
    retry: bool
    status: str
    supplemented: bool
    missing_aspects: list[str]
    budget: object
    trace: Annotated[list, add]
    notices: Annotated[list, add]


class AgentWorkflow:
    def __init__(self, runtime):
        self.runtime = runtime
        graph = StateGraph(AgentState)
        graph.add_node("ProfileAgent", run_profile)
        graph.add_node("PredictionAgent", partial(run_prediction, service=runtime))
        graph.add_node("KnowledgeAgent", partial(run_knowledge, service=runtime))
        graph.add_node("ReportAgent", partial(run_report, service=runtime))
        graph.add_node("VerificationAgent", partial(run_verification, service=runtime))
        graph.add_conditional_edges(START, lambda state: "ReportAgent" if state["mode"] == "summary" else "ProfileAgent",
                                    ["ProfileAgent", "ReportAgent"])
        graph.add_conditional_edges("ProfileAgent", self.after_profile,
                                    ["PredictionAgent", "KnowledgeAgent", END])
        graph.add_edge(["PredictionAgent", "KnowledgeAgent"], "ReportAgent")
        graph.add_edge("ReportAgent", "VerificationAgent")
        graph.add_conditional_edges("VerificationAgent", lambda state: "repair" if state["retry"] else "done",
                                    {"repair": "ReportAgent", "done": END})
        self.graph = graph.compile()

    def run(self, profile=None, question=None, mode="assessment", history=(), answers=None, **known):
        # Explicitly disable external state/prompt tracing, including inherited env config.
        with tracing_context(enabled=False):
            max_calls = 6 * getattr(self.runtime.llm, "attempts_per_call", 1)
            return self.graph.invoke({"mode": mode, "input_profile": profile or {}, "question": question,
                                      "history": list(history),
                                      # Read by ProfileAgent only, to stop or to find risk factors. The model,
                                      # the search, the language model and the trace never receive them.
                                      "answers": answers, **known,
                                      "budget": CallBudget(max_calls=max_calls, deadline_seconds=55), "repairs": 0, "trace": [], "notices": []},
                                     {"recursion_limit": 16})

    @staticmethod
    def after_profile(state):
        return END if state.get("status") in {"needs_input", "not_applicable"} else ["PredictionAgent", "KnowledgeAgent"]
