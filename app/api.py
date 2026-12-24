"""Local research-demo API. Start with: python -m uvicorn app.api:app."""
from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path
import os
from time import monotonic
import anyio

from dotenv import load_dotenv
from fastapi import FastAPI, Path as PathParameter, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware
from app.middleware import BodyLimitMiddleware

from src.contracts import AssessmentRequest
from src.data.profile import FEATURE_SCHEMA, MINIMUM_KNOWN
from src.prediction.registry import ArtifactError, load_registered_predictor
from src.service import AssessmentService, ModelUnavailable, SessionMissing

ROOT=Path(__file__).resolve().parents[1]


class QuestionRequest(BaseModel):
    model_config=ConfigDict(extra="forbid")
    question:str=Field(min_length=1,max_length=2000)
    assessment_id:str|None=Field(default=None,max_length=100)
    conversation_id: str | None = Field(default=None, pattern=r"^[a-f0-9-]{36}$")


@lru_cache(maxsize=1)
def default_service():
    load_dotenv(ROOT/".env",override=False)
    path=Path(os.environ.get("MODEL_REGISTRY","models/screening19/registry.json"))
    if not path.is_absolute():
        path=ROOT/path
    try:
        predictor=load_registered_predictor(path)
    except (ArtifactError,OSError,KeyError,ValueError):
        predictor=None
    os.environ.setdefault("HF_HUB_OFFLINE","1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
    knowledge = None
    rag_v2 = ROOT / "knowledge" / "rag_v2"
    preview_version = os.environ.get("RAG_CORPUS_VERSION") or None
    if preview_version or (rag_v2 / "active.json").is_file():
        from src.retrieval.retrieval_v2 import RagIndex
        reranker = None
        rerank_limit = os.environ.get("RAG_RERANK_LIMIT", "0")
        if rerank_limit in {"40", "80"} and (rag_v2 / "reranker" / "manifest.json").is_file():
            from src.retrieval.reranker_v2 import load
            try:
                reranker = load(rag_v2 / "reranker", int8=os.environ.get("RAG_RERANK_INT8") == "1")
            except (OSError, RuntimeError, ValueError, KeyError):
                pass
        try:
            knowledge = RagIndex.from_release(
                rag_v2, reranker=reranker, rerank_limit=int(rerank_limit) if reranker is not None else 40,
                version=preview_version,
            )
            knowledge.reranker_requested = rerank_limit in {"40", "80"}
            knowledge.concept_vectors  # encoded once here, so that no question waits for it
        except (OSError, RuntimeError, ValueError, KeyError, ImportError):
            knowledge = None
    else:
        try:
            from src.retrieval.search import LocalKnowledgeIndex
            knowledge = LocalKnowledgeIndex.from_directory(ROOT/"knowledge/index")
        except (OSError, RuntimeError, ValueError, KeyError, ImportError):
            pass
    if knowledge is not None and not hasattr(knowledge, "version") and os.environ.get("NEO4J_PASSWORD", "").strip():
        from neo4j.exceptions import DriverError, Neo4jError
        from src.retrieval.neo4j_backend import Neo4jKnowledgeIndex, make_driver
        from src.prediction.registry import file_hash
        driver=None
        try:
            driver=make_driver(os.environ.get("NEO4J_URI","bolt://localhost:7687"),
                               os.environ.get("NEO4J_USER","neo4j"),os.environ["NEO4J_PASSWORD"])
            knowledge=Neo4jKnowledgeIndex(driver,knowledge,file_hash(ROOT/"knowledge/index/manifest.json"))
        except (OSError,RuntimeError,ValueError,DriverError,Neo4jError):
            if driver is not None:driver.close()
    elif knowledge is not None and os.environ.get("NEO4J_PASSWORD", "").strip():
        from src.retrieval.neo4j_backend import make_driver
        from src.retrieval.neo4j_v2 import Neo4jRagGraph
        try:
            driver = make_driver(os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
                                 os.environ.get("NEO4J_USER", "neo4j"), os.environ["NEO4J_PASSWORD"])
            knowledge.graph_backend = Neo4jRagGraph(driver, knowledge.manifest)
        except (OSError, ValueError):
            pass
    return AssessmentService(predictor=predictor,knowledge=knowledge,llm=build_llm())


def build_llm():
    """Pick the LLM from LLM_PROVIDER (claude, gemini or groq), else the first provider with a key.

    A list such as ``groq,claude`` tries the providers in that order: the next one is called
    only when the one before it fails.
    """
    from src.llm.fallback import FallbackClient
    keys = {name: os.environ.get(variable, "").strip() for name, variable in (
        ("claude", "ANTHROPIC_API_KEY"), ("gemini", "GEMINI_API_KEY"), ("groq", "GROQ_API_KEY"))}
    chosen = [name.strip().lower() for name in os.environ.get("LLM_PROVIDER", "").split(",") if name.strip()]
    chosen = list(dict.fromkeys(chosen)) or [name for name in keys if keys[name]][:1]
    chosen = [name for name in chosen if keys.get(name)]
    clients = [client for name in chosen
               if (client := make_llm(name, keys[name], has_backup=name != chosen[-1])) is not None]
    return FallbackClient(clients) if len(clients) > 1 else clients[0] if clients else None


def make_llm(provider, key, has_backup=False):
    from src.llm.gemini import GeminiClient, LLMUnavailable
    try:
        if provider == "groq":
            from src.llm.groq import DEFAULT_MODEL as GROQ_MODEL, GroqClient
            return GroqClient(api_key=key, model=os.environ.get("GROQ_MODEL", "").strip() or GROQ_MODEL,
                              mode=os.environ.get("GROQ_JSON_MODE", "").strip() or "schema",
                              request_timeout_seconds=15 if has_backup else 30)
        if provider == "claude":
            from src.llm.claude import DEFAULT_MODEL, ClaudeClient
            return ClaudeClient(api_key=key, model=os.environ.get("CLAUDE_MODEL", "").strip() or DEFAULT_MODEL)
        return GeminiClient(api_key=key, model=os.environ.get("GEMINI_MODEL", "gemini-3.8-flash"))
    except (LLMUnavailable, ImportError):
        return None


def create_app(predictor=None,service=None,request_timeout_seconds=60):
    if not 0 < request_timeout_seconds <= 90:
        raise ValueError("request timeout must be between 0 and 90 seconds")
    runtime=service or (AssessmentService(predictor=predictor) if predictor is not None else default_service())
    application=FastAPI(title="BRFSS multi-agent screening demo",version="0.1.0")
    application.state.service=runtime
    application.add_middleware(TrustedHostMiddleware,allowed_hosts=["localhost","127.0.0.1","testserver","api"])
    application.add_middleware(BodyLimitMiddleware,max_bytes=16384)
    requests_by_client=defaultdict(deque)

    async def within_deadline(function,*args):
        with anyio.move_on_after(request_timeout_seconds):
            return await anyio.to_thread.run_sync(function,*args,abandon_on_cancel=True)
        return JSONResponse(status_code=504,content={"error":"assessment_deadline_exceeded"})

    @application.middleware("http")
    async def local_boundary(request:Request,call_next):
        origin=request.headers.get("origin")
        if origin and origin not in {"http://localhost:8501","http://127.0.0.1:8501"}:
            return JSONResponse(status_code=403,content={"error":"origin_not_allowed"})
        if request.method=="POST":
            declared=request.headers.get("content-length")
            if declared:
                try:
                    if int(declared)>16384:
                        return JSONResponse(status_code=413,content={"error":"request_too_large"})
                except ValueError:
                    return JSONResponse(status_code=400,content={"error":"invalid_length"})
            key=request.client.host if request.client else "local"
            now=monotonic(); recent=requests_by_client[key]
            while recent and now-recent[0]>=60:
                recent.popleft()
            if len(recent)>=30:
                return JSONResponse(status_code=429,content={"error":"rate_limited"})
            recent.append(now)
        return await call_next(request)

    @application.exception_handler(RequestValidationError)
    async def invalid_request(request,exc):
        # Pydantic errors normally include the invalid input; never echo health data.
        fields=[".".join(str(x) for x in e["loc"]) for e in exc.errors()]
        return JSONResponse(status_code=422,content={"error":"invalid_request","fields":fields})

    @application.exception_handler(ModelUnavailable)
    async def unavailable_model(request,exc):
        return JSONResponse(status_code=503,content={"error":"model_unavailable"})

    @application.exception_handler(SessionMissing)
    async def missing_session(request,exc):
        return JSONResponse(status_code=404,content={"error":"assessment_not_found_or_expired"})

    @application.get("/health")
    def health():
        return runtime.health()

    @application.get("/v1/model")
    def model():
        if runtime.predictor is None:
            raise ModelUnavailable()
        return {"manifest":runtime.predictor.manifest.model_dump(mode="json"),
                "feature_schema":FEATURE_SCHEMA,"minimum_known_features":MINIMUM_KNOWN,
                "required_for_score":["_AGE80","BMI"]}

    @application.get("/v1/knowledge/graph")
    def knowledge_graph(query: str = "", predicate: str | None = None):
        if len(query) > 200 or predicate is not None and len(predicate) > 64:
            return JSONResponse(status_code=422, content={"error": "invalid_graph_filter"})
        explore = getattr(runtime.knowledge, "explore", None)
        if explore is None:
            return JSONResponse(status_code=503, content={"error": "knowledge_graph_unavailable"})
        return {"corpus_version": runtime.knowledge.version, **explore(query, predicate)}

    @application.post("/v1/assessments")
    async def assess(request:AssessmentRequest):
        return await within_deadline(runtime.assess,request.profile,request.question,request.answers)

    @application.post("/v1/assessments/{assessment_id}/summary")
    async def summary(assessment_id:str=PathParameter(max_length=100)):
        return await within_deadline(runtime.summarize,assessment_id)

    @application.post("/v1/questions")
    async def question(request:QuestionRequest):
        if request.conversation_id is not None:
            return await within_deadline(runtime.answer, request.question, request.assessment_id, request.conversation_id)
        return await within_deadline(runtime.answer,request.question,request.assessment_id)

    return application


app=create_app()
