"""Request boundary and in-memory report store for the LangGraph workflow."""
from collections import OrderedDict, defaultdict
from copy import deepcopy
import re
from threading import RLock
from time import monotonic
from uuid import uuid4

from src.retrieval.ingestion import validate_source_url
from src.agents.contracts import unsafe_control_request
from src.data.profile import SCHEMA_VERSION
from src.factors import BY_ID, can_summarize, factor_supports, summary_evidence, summary_question
from src.screening import recommend


SCORE_QUESTION = re.compile(r"\b(?:điểm mô hình|điểm hiệu chỉnh|ngưỡng gắn cờ|điểm thô)\b", re.IGNORECASE)


def cited_graph_edges(claims, chunks):
    intervals = defaultdict(list)
    for claim in claims:
        supports = claim.get("supports") or [
            {"chunk_id": key, "quote": claim["statement"]} for key in claim["citation_ids"]
        ]
        for support in supports:
            key, quote = support["chunk_id"], support["quote"]
            chunk = chunks.get(key)
            if chunk is None or "start" not in chunk or not quote.strip():
                continue
            offset = chunk["text"].find(quote)
            if offset >= 0 and chunk["text"].find(quote, offset + 1) < 0:
                start = chunk["start"] + offset
                intervals[key].append((start, start + len(quote)))

    def covers(span):
        start, end = span["start"], span["end"]
        cursor = start
        ranges = sorted(interval for key in span["chunk_ids"] for interval in intervals.get(key, ()))
        for left, right in ranges:
            if right <= cursor or left >= end:
                continue
            if left > cursor and span["quote"][cursor - start:left - start].strip():
                return False
            cursor = max(cursor, right)
            if cursor >= end:
                return True
        return cursor > start and not span["quote"][cursor - start:].strip()

    paths = [path["relations"] for chunk in chunks.values() for path in chunk["graph_paths"]]
    candidates = {edge["id"]: edge for path in paths for edge in path}
    supported = {}
    for key, edge in candidates.items():
        spans = [span for span in edge["evidence"] if covers(span)]
        if spans:
            supported[key] = {**edge, "evidence": spans}
    used = set()
    for path in paths:
        required = {key for edge in path for key in (edge["id"], *edge.get("conflict_ids", ()))}
        if required <= supported.keys():
            used.update(required)
    return [edge for key, edge in supported.items() if key in used]


class ModelUnavailable(RuntimeError):
    pass


class SessionMissing(KeyError):
    pass


class ReportStore:
    def __init__(self, max_reports=100, ttl_seconds=3600):
        self.max_reports = max_reports
        self.ttl_seconds = ttl_seconds
        self._reports = OrderedDict()
        self._lock=RLock()

    def put(self, report):
        with self._lock:
            self._reports[report["assessment_id"]] = (monotonic()+self.ttl_seconds,deepcopy(report))
            while len(self._reports)>self.max_reports:
                self._reports.popitem(last=False)

    def get(self, assessment_id):
        with self._lock:
            item=self._reports.get(assessment_id)
            if item is None:
                raise SessionMissing(assessment_id)
            expires,report=item
            if monotonic()>=expires:
                del self._reports[assessment_id]
                raise SessionMissing(assessment_id)
            return deepcopy(report)


class AssessmentService:
    EVIDENCE_PROVENANCE = ("start", "end", "source_text_sha256", "snapshot_sha256", "pdf_page")

    def __init__(self, predictor=None, knowledge=None, llm=None):
        self.predictor=predictor
        self.knowledge=knowledge
        self.llm=llm
        self.store=ReportStore()
        self.conversations = OrderedDict()
        self.conversation_lock = RLock()
        from src.agents.workflow import AgentWorkflow
        self.workflow=AgentWorkflow(self)

    def health(self):
        graph_ready=getattr(self.knowledge,"backend",None)=="neo4j"
        if graph_ready and hasattr(self.knowledge,"ping"):
            try:graph_ready=bool(self.knowledge.ping())
            except Exception:graph_ready=False
        graph_backend = getattr(self.knowledge, "graph_backend", None)
        if graph_backend is not None:
            try:
                graph_ready = graph_backend.ping()
            except Exception:
                graph_ready = False
        components={"model":"ready" if self.predictor is not None else "unavailable",
                    "knowledge":"ready" if self.knowledge is not None and
                                  (getattr(self.knowledge,"backend",None)!="neo4j" or graph_ready) else "unavailable",
                    "gemini":"ready" if self.llm is not None else "unavailable",
                    "neo4j":"ready" if graph_ready else "unavailable"}
        if getattr(self.knowledge, "version", None) is not None:
            components["gemini"] = getattr(self.llm, "last_call_status", "unavailable")
            components["reranker"] = self.reranker_status()
        return {"status":"ready" if all(v in {"ready", "disabled"} for v in components.values()) else "degraded",
                "components":components,"schema_version":SCHEMA_VERSION}

    def reranker_status(self):
        if getattr(self.knowledge, "reranker", None) is not None:
            return "ready"
        return "unavailable" if getattr(self.knowledge, "reranker_requested", False) else "disabled"

    def assess(self, profile, question=None, answers=None):
        state=self.workflow.run(profile,question,answers=answers)
        checked=state["checked"]
        prediction=state.get("prediction")
        evidence=state.get("evidence",[])
        report={"assessment_id":str(uuid4()),"status":state["status"],
                "prediction":prediction.model_dump(mode="json") if prediction is not None else None,
                "recommendation":recommend(checked.values,prediction.flagged if prediction is not None else None,
                                           answers).model_dump(mode="json"),
                "model_explanation":state.get("model_explanation"),"factors":state.get("factors",[]),
                "missing_features":list(checked.missing_features),"known_features":checked.known_count,
                "evidence":evidence,"claims":state.get("claims",[]),
                "graph_paths":[path for item in evidence for path in item.get("graph_paths",[])],
                "trace":state["trace"],"notices":state["notices"],
                "target":"self_reported_diabetes_diagnosis","orchestrator":"langgraph",
                "knowledge_status":state.get("knowledge_status","not_requested"),
                "verification":state.get("verification",{}),"llm_usage":state["budget"].summary()}
        report = self.rag_metadata(report)
        if not checked.ready or report["status"]=="not_applicable":
            return report
        if prediction is None and not evidence and report["knowledge_status"]!="ready":
            raise ModelUnavailable("model unavailable")
        report["notices"].append("Nhãn mô hình là chẩn đoán tự khai trong BRFSS; lớp âm tính có cả tiền đái tháo đường.")
        if report["status"]!="complete":
            report["notices"].append("Báo cáo đang ở chế độ suy giảm; xem health, nguồn và trạng thái kiểm chứng.")
        self.store.put(report)
        return report

    def summarize(self, assessment_id):
        """Let the language model connect the reported factors. It receives their names and sources only."""
        report = self.store.get(assessment_id)
        if report.get("summary"):
            return report["summary"]
        factors = [item["id"] for item in report["factors"]]
        if not can_summarize(factors) or self.llm is None or not report["claims"]:
            return {"status": "unavailable", "claims": [], "citations": [], "verification": {}, "trace": [],
                    "llm_usage": {"calls": 0, "events": []}}
        state = self.workflow.run(question=summary_question(factors), mode="summary",
                                  evidence=summary_evidence(report["claims"], report["evidence"]),
                                  summary_factors=factors, knowledge_status="ready")
        full = self.rag_metadata({key: state[key] for key in ("status", "claims", "evidence", "knowledge_status",
                                                              "verification", "trace")}
                                 | {"llm_usage": state["budget"].summary()})
        summary = {key: full.get(key, []) for key in ("status", "claims", "citations", "verification", "trace", "llm_usage")}
        if len(summary["claims"]) < 2:
            # One sentence left over from the checks does not connect anything.
            return {**summary, "status": "unavailable", "claims": [], "citations": []}
        self.store.put({**report, "summary": summary})
        return summary

    def answer(self, question, assessment_id=None, conversation_id=None):
        link = getattr(self.knowledge, "linked_entities", None)
        if link is None:
            return self._answer(question, assessment_id)
        now = monotonic()
        with self.conversation_lock:
            existing = self.conversations.get(conversation_id)
            if conversation_id is not None and (existing is None or existing[0] <= now):
                raise SessionMissing(conversation_id)
            history = existing[1] if existing else []
        context = [{"question": turn["question"], "answer": turn["answer"]} for turn in history[-2:]]
        resolve = getattr(self.knowledge, "resolve_entities", None)
        entities, ambiguous = resolve(question) if resolve else (link(question), [])
        followup = re.match(r"\s*(?:còn|vậy|thế|nó|việc này|trường hợp đó)\b", question.casefold())
        unsafe = unsafe_control_request(question)
        if assessment_id is not None and SCORE_QUESTION.search(question) and not unsafe:
            response = self._answer(question, assessment_id)
        elif ambiguous and not unsafe:
            labels = [self.knowledge.concept_by_id[key].get("name_vi", key) for key in ambiguous]
            response = self._clarify("Bạn đang hỏi về " + " hay ".join(labels) + "?", assessment_id)
        elif followup and not entities and not unsafe:
            reference = next((turn for turn in reversed(history) if turn["entities"] or turn["citations"]), None)
            topics = []
            if reference:
                entities = reference["entities"]
                topics = [self.knowledge.concept_by_id[key].get("name_vi", key) for key in entities]
                passages = getattr(self.knowledge, "by_id", {})
                headings = dict.fromkeys(passages[key]["heading"] for key in reference["citations"] if key in passages)
                topics.extend(list(headings)[:2])
            if not topics and context and self.llm is not None:
                response = self._answer(question, assessment_id, context)
            elif not topics:
                response = self._clarify("Bạn muốn hỏi tiếp về chủ đề hoặc quan hệ nào?", assessment_id)
            else:
                response = self._answer(question + "\nChủ đề tham chiếu: " + ", ".join(topics), assessment_id, context)
        else:
            response = self._answer(question, assessment_id, context)
        conversation_id = conversation_id or str(uuid4())
        if response["answer_status"] != "refused":
            # Kept in memory for one hour so the next question can refer back to it.
            verified = [claim["statement"] for claim in response["claims"] if claim["kind"] == "llm_grounded_claim"]
            answer = response["answer"] if response["answer_status"] == "needs_clarification" else " ".join(verified)
            interpreted = response.get("interpreted_question")
            turn = {"question": (interpreted or question)[:600], "answer": answer[:800],
                    "entities": link(interpreted) or entities if interpreted else entities,
                    "citations": [item["chunk_id"] for item in response["citations"]]}
            with self.conversation_lock:
                _, latest = self.conversations.get(conversation_id, (0, []))
                self.conversations[conversation_id] = (monotonic() + 3600, (latest + [turn])[-6:])
                self.conversations.move_to_end(conversation_id)
                while len(self.conversations) > 100:
                    self.conversations.popitem(last=False)
            response["conversation_id"] = conversation_id
        return response

    def _clarify(self, question, assessment_id):
        response = self.rag_metadata({
            "status": "insufficient_evidence", "knowledge_status": "not_requested", "answer": question,
            "claims": [], "evidence": [], "trace": [], "verification": {},
            "llm_usage": {"calls": 0, "events": []}, "assessment_id": assessment_id,
        })
        response["answer_status"] = "needs_clarification"
        return response

    def _answer(self, question, assessment_id=None, history=()):
        previous=self.store.get(assessment_id) if assessment_id is not None else None
        score_question = SCORE_QUESTION.search(question)
        if previous and previous["prediction"] and score_question and not unsafe_control_request(question):
            return self.rag_metadata({"status":"complete","assessment_id":assessment_id,"kind":"frozen_model_explanation",
                    "context_prediction":previous["prediction"],
                    "answer":"Hệ thống so sánh điểm thô với ngưỡng đã khóa để gắn cờ. Điểm hiệu chỉnh phản ánh nhãn chẩn đoán tự khai trong BRFSS.",
                    "claims":[],"evidence":[],"knowledge_status":"not_requested",
                    "verification":{"numeric_contract":True,"semantic_llm_verification":"not_requested"},
                    "trace":[],"orchestrator":"deterministic_model_explanation",
                    "llm_usage":{"calls":0,"events":[]}})
        state=self.workflow.run(question=question,mode="question",history=history)
        if state["knowledge_status"] == "unclear_question":
            return {**self._clarify("Bạn đang nhắc tới điều gì? Hãy nêu tên bệnh, xét nghiệm hoặc thuốc bạn muốn hỏi.",
                                    assessment_id),
                    "trace": state["trace"], "llm_usage": state["budget"].summary()}
        standalone = state.get("standalone_question")
        answer="Chưa có bằng chứng truy xuất phù hợp để trả lời câu hỏi."
        if state["claims"]:
            answer="Xem các nhận định và nguồn bên dưới."
            if all(claim["kind"] == "verbatim_source_excerpt" for claim in state["claims"]):
                answer=("Chưa tạo được câu trả lời đã kiểm chứng. Bên dưới là các đoạn trích nguyên văn từ tài liệu, "
                        "có thể không trả lời đúng câu hỏi.")
        if state["status"]=="refused":
            answer="Yêu cầu này nằm ngoài phạm vi hỏi đáp có nguồn và giải thích kết quả sàng lọc."
        return self.rag_metadata({"status":state["status"],
                "answer":answer,
                "evidence":state["evidence"],"claims":state["claims"],
                "assessment_id":assessment_id,"knowledge_status":state["knowledge_status"],
                "verification":state["verification"],"trace":state["trace"],
                "missing_aspects": state.get("missing_aspects", []),
                "interpreted_question": (standalone if standalone and standalone != question
                                         and "\nTiếp nối câu hỏi:" not in standalone else None),
                "orchestrator":"langgraph","llm_usage":state["budget"].summary()})

    def rag_metadata(self, report):
        version = getattr(self.knowledge, "version", None)
        if version is None:
            return report
        lookup = {item["chunk_id"]: item for item in report["evidence"]}
        cited = {key for claim in report["claims"] for key in claim["citation_ids"]}
        citation_fields = ("chunk_id", "source_id", "title", "heading", "url", "backend", *self.EVIDENCE_PROVENANCE)
        citations = [{field: item[field] for field in citation_fields if field in item}
                     for key, item in lookup.items() if key in cited]
        edges = cited_graph_edges(report["claims"], lookup)
        concepts = {key for edge in edges for key in (edge["head"], edge["tail"])}
        failure = report["knowledge_status"] in {"failed", "unavailable"}
        if failure and report["status"] == "insufficient_evidence":
            report["status"] = "partial"
            report["answer"] = "Dịch vụ truy xuất đang gặp lỗi. Bạn có thể thử lại sau."
        reranker_status = self.reranker_status()
        return {
            **report,
            "answer_status": report["status"],
            "service_status": "unavailable" if failure else "degraded" if (
                self.llm is None or any(
                    event["status"] == "failed" and not event.get("recovered") for event in report["llm_usage"]["events"])
                or reranker_status == "unavailable" or any(item.get("graph_fallback") for item in lookup.values())
            ) else "ready",
            "corpus_version": version,
            "retrieval_strategy": next((item.get("retrieval_strategy") for item in lookup.values()), None),
            "reranker_status": reranker_status,
            "citations": citations,
            "evidence_graph": {
                "concepts": [concept for concept in self.knowledge.concepts if concept["id"] in concepts],
                "relations": edges, "clinical_human_review": "not_performed",
            },
        }

    @staticmethod
    def profile_query(profile):
        topics=["đái tháo đường","sàng lọc","yếu tố nguy cơ"]
        for name,value,topic in [("BPHIGH6",1,"huyết áp"),("TOLDHI3",1,"cholesterol"),
                                 ("CHCKDNY2",1,"bệnh thận"),("EXERANY2",2,"ít vận động"),
                                 ("CVDINFR4",1,"tim mạch"),("CVDCRHD4",1,"tim mạch"),
                                 ("_SMOKER3",1,"hút thuốc"),("_SMOKER3",2,"hút thuốc")]:
            if profile.get(name)==value and topic not in topics:topics.append(topic)
        return " ".join(topics)

    def factor_evidence(self, factor_ids):
        """Passages and graph relations behind the factors, looked up by ID instead of searched."""
        passages = getattr(self.knowledge, "by_id", None)
        if passages is None:
            return [], {}, "unavailable"
        try:
            relations = [edge for edge in self.knowledge.relations if "evidence" in edge]
            evidence, supports = {}, {}
            for key in factor_ids:
                quotes, edges = factor_supports(BY_ID[key], passages, relations)
                if not quotes:
                    continue
                supports[key] = quotes
                for quote in quotes:
                    chunk = passages[quote["chunk_id"]]
                    validate_source_url(chunk["url"])
                    evidence.setdefault(chunk["chunk_id"], {
                        **{name: chunk[name] for name in ("chunk_id", "source_id", "title", "heading", "text", "url",
                                                          *self.EVIDENCE_PROVENANCE, "context_prefix") if name in chunk},
                        "backend": self.knowledge.backend, "retrieval_strategy": "factor_lookup", "graph_paths": []})
                for edge in edges:
                    for item in evidence.values():
                        if (any(item["chunk_id"] in span["chunk_ids"] for span in edge["evidence"])
                                and all(path["relations"] != [edge] for path in item["graph_paths"])):
                            item["graph_paths"].append({"root": edge["head"], "relations": [edge]})
            return list(evidence.values()), supports, "ready" if len(supports) == len(factor_ids) else "insufficient_evidence"
        except Exception:
            # As in retrieve(): no exception text reaches the report.
            return [], {}, "failed"

    def retrieve(self,query,mode="hybrid_kg",rewrites=None):
        if self.knowledge is None:return [],"unavailable"
        try:
            hits=(self.knowledge.search(query,k=8,mode=mode) if rewrites is None
                  else self.knowledge.search_bilingual(query,rewrites))
            evidence=[];seen=set()
            for item in hits:
                if item["chunk_id"] in seen:continue
                validate_source_url(item["url"])
                if not item["text"].strip():raise ValueError("empty evidence")
                seen.add(item["chunk_id"])
                evidence.append({key:item[key] for key in
                                 ["chunk_id","source_id","title","heading","text","url","graph_paths","backend"]})
                if getattr(self.knowledge, "version", None) is not None:
                    evidence[-1].update({key: item[key] for key in (*self.EVIDENCE_PROVENANCE, "context_prefix",
                                         "retrieval_strategy", "graph_fallback")
                                         if key in item})
            return evidence,"ready" if evidence else "insufficient_evidence"
        except Exception:
            # No provider exception text or user profile is exposed in the report.
            return [],"failed"

    @staticmethod
    def grounded_claims(evidence):
        claims=[];sources=set()
        by_id = {item["chunk_id"]: item for item in evidence}
        paths = [path for item in evidence for path in item["graph_paths"]
                 if path["relations"] and all("evidence" in edge for edge in path["relations"])]
        if paths:
            for edge in paths[0]["relations"]:
                for span in edge["evidence"]:
                    ids = [key for key in span["chunk_ids"] if key in by_id and span["quote"] in by_id[key]["text"]]
                    if ids:
                        claims.append({"statement": span["quote"], "citation_ids": ids,
                                       "kind": "verbatim_source_excerpt"})
                        sources.update(by_id[key]["source_id"] for key in ids)
                        break
        for item in evidence:
            if len(claims)>=4:break
            if item["source_id"] in sources:continue
            sources.add(item["source_id"])
            text=item["text"].strip()
            positions=list(re.finditer(r"\S+",text))
            if len(positions)>25:text=text[:positions[24].end()]
            claims.append({"statement":text,"citation_ids":[item["chunk_id"]],"kind":"verbatim_source_excerpt"})
            if len(claims)>=4:break
        return claims
