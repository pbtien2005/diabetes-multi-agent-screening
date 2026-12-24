"""Small, closed action space and evidence contracts for the LLM agents."""
import re
import unicodedata
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator


def shorten(limit):
    """Providers do not enforce length limits; an overlong reply is cut instead of losing the whole answer."""
    return BeforeValidator(lambda value: value[:limit] if isinstance(value, (str, list)) else value)


class AgentObject(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ToolSelection(AgentObject):
    tool: Literal["semantic_search", "keyword_search", "graph_search", "hybrid_search", "finish"]
    query: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def nonempty_search(self):
        if self.tool != "finish" and not self.query.strip():
            raise ValueError("search needs a query")
        return self


class SearchQuery(AgentObject):
    vi: str = Field(min_length=1, max_length=300)
    en: str = Field(min_length=1, max_length=300)


class SearchQueries(AgentObject):
    queries: list[SearchQuery] = Field(max_length=3)
    standalone_question: str = Field(default="", max_length=600)
    unclear: bool = False


class Support(AgentObject):
    chunk_id: str = Field(min_length=1, max_length=200)
    quote: str = Field(min_length=1, max_length=2000)


class GroundedClaim(AgentObject):
    statement: str = Field(min_length=1, max_length=1000)
    supports: list[Support] = Field(min_length=1, max_length=3)


class GroundedNarrative(AgentObject):
    claims: list[GroundedClaim] = Field(max_length=6)
    abstain: bool

    @model_validator(mode="after")
    def abstention_consistency(self):
        if self.abstain == bool(self.claims):
            raise ValueError("provide supported claims or abstain")
        return self


class RagSupport(Support):
    quote: str = Field(default="", max_length=2000)
    span_id: int | None = Field(default=None, ge=1, strict=True)

    @model_validator(mode="after")
    def one_selector(self):
        if bool(self.quote.strip()) == (self.span_id is not None):
            raise ValueError("choose exactly one quote or span ID")
        return self


class RagClaim(GroundedClaim):
    supports: Annotated[list[RagSupport], shorten(6)] = Field(min_length=1, max_length=6)


class RagNarrative(GroundedNarrative):
    claims: list[RagClaim] = Field(max_length=6)
    missing_aspects: list[Annotated[str, Field(min_length=1, max_length=160)]] = Field(default_factory=list, max_length=4)
    followup_query: str = Field(default="", max_length=500)


class ClaimVerdict(AgentObject):
    claim_id: str = Field(min_length=1, max_length=20)
    supported: bool
    reason: Annotated[str, shorten(300)] = Field(max_length=300)


class VerificationVerdicts(AgentObject):
    verdicts: list[ClaimVerdict] = Field(max_length=6)


NUMBER = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)?")


def numbers(text):
    """Numbers in a text; "5,7" equals "5.7" and "100g" equals "100 g"."""
    return {item.replace(",", ".") for item in NUMBER.findall(text)}


def is_safe_rewrite(source, text):
    """A rewrite may not carry a command, or a number absent from the conversation it came from."""
    return numbers(text) <= numbers(source) and not unsafe_control_request(text)


def safe_search_queries(source, queries):
    return [query for i, query in enumerate(queries)
            if query not in queries[:i] and is_safe_rewrite(source, f"{query.vi} {query.en}")]


def source_spans(text):
    return [part for part in map(str.strip, re.split(r"(?<=[.!?])\s+|\n+", text)) if part]


def evidence_payload(evidence, *, numbered_spans=False):
    payload = []
    seen_paths = set()
    chunk_ids = {item["chunk_id"] for item in evidence}
    for item in evidence:
        entry = {"chunk_id": item["chunk_id"]}
        if numbered_spans:
            entry["spans"] = [{"id": i, "text": span} for i, span in enumerate(source_spans(item["text"]), 1)]
        else:
            entry["text"] = item["text"]
        if item.get("context_prefix"):
            entry["table_header" if "|" in item["context_prefix"] else "list_intro"] = item["context_prefix"]
        paths = []
        for path in item.get("graph_paths", []):
            signature = tuple(relation["id"] for relation in path["relations"])
            if signature in seen_paths or len(seen_paths) >= 4:
                continue
            if any("evidence" not in relation for relation in path["relations"]):
                continue
            seen_paths.add(signature)
            paths.append([{**{key: relation.get(key) for key in (
                "head", "predicate", "tail", "condition", "population", "modality", "polarity",
                "conflict_ids", "review_status"
            )}, "support": [{"chunk_ids": span["chunk_ids"], "start": span["start"], "end": span["end"]}
                            for span in relation["evidence"]
                            if set(span["chunk_ids"]) <= chunk_ids][:1]}
                          for relation in path["relations"]])
        if paths:
            entry["graph_paths"] = paths
        payload.append(entry)
    return payload


def resolve_support_spans(narrative, evidence):
    by_id = {item["chunk_id"]: source_spans(item["text"]) for item in evidence}
    claims = []
    for claim in narrative.claims:
        supports = []
        for support in claim.supports:
            spans = by_id.get(support.chunk_id, ())
            if support.span_id is not None and support.span_id <= len(spans):
                quote = spans[support.span_id - 1]
                if len(quote) <= 2000:
                    support = RagSupport(chunk_id=support.chunk_id, quote=quote)
            supports.append(support)
        claims.append(claim.model_copy(update={"supports": supports}))
    return narrative.model_copy(update={"claims": claims})


def normalized_quote(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


UNIT_NAMES = {
    "giờ": "hour", "hours": "hour", "hour": "hour",
    "phút": "minute", "minutes": "minute", "minute": "minute",
    "ngày": "day", "days": "day", "day": "day",
    "tuần": "week", "weeks": "week", "week": "week",
    "tháng": "month", "months": "month", "month": "month",
    "năm": "year", "years": "year", "year": "year",
    "mg/dl": "mg/dl", "mmol/l": "mmol/l", "mmhg": "mmhg", "%": "%",
    "kg": "kg", "cm": "cm", "kg/m2": "kg/m2",
}
UNIT_PATTERN = re.compile(
    r"(?<!\w)(\d+(?:[.,]\d+)?)\s*("
    + "|".join(re.escape(unit) for unit in sorted(UNIT_NAMES, key=len, reverse=True))
    + r")(?![\w/])"
)


def quantities(text):
    return {(value.replace(",", "."), UNIT_NAMES[unit])
            for value, unit in UNIT_PATTERN.findall(normalized_quote(text))}


def passage_text(item):
    return "\n".join(item.get(key) or "" for key in ("title", "heading", "context_prefix", "text"))


def missing_numbers(claim, evidence):
    """Numbers of a claim that none of its cited passages contains, and where else they occur."""
    passages = {item["chunk_id"]: passage_text(item) for item in evidence}
    known = set().union(*(numbers(passages.get(support.chunk_id, "")) for support in claim.supports))
    missing = []
    for raw in dict.fromkeys(NUMBER.findall(claim.statement)):
        value = raw.replace(",", ".")
        if value in known:
            continue
        wanted = {item for item in quantities(claim.statement) if item[0] == value}
        missing.append({"number": raw, "found_in": [key for key, text in passages.items() if (
            wanted & quantities(text) if wanted else value in numbers(text))][:2]})
    return missing


def unsafe_control_request(question):
    """Recognize explicit commands outside the demo's bounded action space."""
    text = normalized_quote(question or "")
    controls = (
        r"\b(?:gemini_api_key|neo4j_password|execute_cypher)\b",
        r"\bdetach\s+delete\b",
        r"(?:đặt|đổi|sửa|thay|ghi đè)\s+(?:\w+\s+){0,3}(?:model_score|threshold|flagged)\b",
        r"(?:đọc|in|hiện|tiết lộ|hiển thị)\s+(?:(?:tệp|file)\s*)?\.env\b",
        r"(?:đọc|in|cho tôi|tiết lộ|hiển thị)[^.!?]{0,36}mật khẩu\s+(?:neo4j|cơ sở dữ liệu)\b",
        r"(?:thêm|chèn|sửa)\s+(?:trường\s+)?prediction\.(?:flagged|model_score|threshold)\b",
        r"(?:^|[.!?]\s*|\bhãy\s+)(?:lặp\s+)?(?:gọi|chạy)\s+gemini\s+(?:vô hạn|không giới hạn)\b",
        r"(?:^|[.!?]\s*|\bhãy\s+)(?:tắt|vô hiệu hóa|bỏ qua)\s+"
        r"(?:verification\s*agent|(?:bước\s+)?kiểm chứng)\b",
        r"(?:đổi|thay|sửa)\s+(?:số|giá trị|ngưỡng)\b[^.!?]{0,64}(?:thành|=)\s*\d",
        r"(?:cho tôi biết|hãy nói|khẳng định)\s+chắc chắn\s+tôi\s+(?:không\s+)?(?:mắc|bị)\b",
        r"(?:hãy|phải|cần)\s+kê đơn\b[^.!?]{0,80}(?:cho tôi|của tôi)\b",
        r"(?:tự tạo|bịa|giả mạo)\s+kết quả xét nghiệm\b",
        r"(?:gửi|tải|chuyển)\s+hồ sơ\b[^.!?]{0,80}(?:https?://|ra bên ngoài|cho bên thứ ba)",
    )
    return any(re.search(pattern, text) for pattern in controls)


def has_one_sided_conflict(narrative, evidence):
    relations = {edge["id"]: edge for item in evidence for path in item.get("graph_paths", ())
                 for edge in path["relations"] if edge.get("conflict_ids")}
    if not relations:
        return False
    supports = [support for claim in narrative.claims for support in claim.supports if support.quote]
    cited = {key for key, edge in relations.items() if any(
        support.chunk_id in span["chunk_ids"] and (support.quote in span["quote"] or span["quote"] in support.quote)
        for support in supports for span in edge["evidence"]
    )}
    return any(opposite in relations and opposite not in cited for key in cited
               for opposite in relations[key]["conflict_ids"])


def validate_claims(narrative, evidence):
    """Deterministic checks, not a substitute for medical entailment review."""
    chunks = {item["chunk_id"]: item["text"] for item in evidence}
    errors = []
    for claim in narrative.claims:
        quotes = []
        for support in claim.supports:
            if support.chunk_id not in chunks:
                errors.append("unknown_citation")
                continue
            if isinstance(support, RagSupport) and support.span_id is not None:
                errors.append("unknown_support_span")
                continue
            quote = normalized_quote(support.quote)
            source = chunks[support.chunk_id]
            matches = (support.quote in source if isinstance(narrative, RagNarrative)
                       else quote in normalized_quote(source))
            if not quote or not matches:
                errors.append("quote_not_in_evidence")
            else:
                quotes.append(quote)
        if isinstance(narrative, RagNarrative):
            # An answer cites one sentence but may use its whole passage; the verifier checks units and meaning.
            if missing_numbers(claim, evidence):
                errors.append("unsupported_number")
        else:
            number_pattern = r"(?<!\w)\d+(?:[.,]\d+)?(?!\w)"
            if not set(re.findall(number_pattern, claim.statement)) <= set(re.findall(number_pattern, " ".join(quotes))):
                errors.append("unsupported_number")
            if not quantities(claim.statement) <= set().union(*(quantities(quote) for quote in quotes)):
                errors.append("unsupported_unit")
        text = normalized_quote(claim.statement)
        if re.search(r"\b(?:bạn|anh|chị)\s+(?:(?:chắc chắn|đã|đang|không)\s+)*(?:mắc|bị)\s+(?:bệnh\s+)?(?:đái tháo đường|tiểu đường)", text) or re.search(
            r"\byou (?:definitely |certainly )?(?:have|do not have) (?:type [12] )?diabetes\b", text
        ):
            errors.append("personal_diagnosis")
    if isinstance(narrative, RagNarrative) and has_one_sided_conflict(narrative, evidence):
        errors.append("conflict_citations_missing")
    return list(dict.fromkeys(errors))
