"""Groq structured generation (OpenAI-compatible chat completions) with the GeminiClient contract.

One HTTP request per ``generate``. No tools, no streaming and no retries, so each attempt
is counted by ``CallBudget``. The reply is always validated client-side with the pydantic
schema, whatever the server enforced.
"""
import json

from src.llm.gemini import LLMUnavailable, instruction_for

DEFAULT_MODEL = "openai/gpt-oss-120b"
BASE_URL = "https://api.groq.com/openai/v1"
# Keywords dropped from the schema sent to the server; pydantic enforces them afterwards.
_UNSUPPORTED = {"minLength", "maxLength", "minItems", "maxItems", "pattern", "minimum", "maximum",
                "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "title", "default", "$defs"}


def plain_schema(schema):
    """Inline ``$ref`` pointers and drop constraints that constrained decoding may reject."""
    defs = schema.get("$defs", {})

    def walk(node):
        if isinstance(node, list):
            return [walk(item) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            return walk(defs[node["$ref"].rsplit("/", 1)[-1]])
        out = {}
        for key, value in node.items():
            if key in _UNSUPPORTED:
                continue
            # Property names are data, not keywords: never filter them.
            out[key] = ({name: walk(sub) for name, sub in value.items()}
                        if key == "properties" else walk(value))
        return out

    return walk(schema)


MAX_SUPPORTS = 3


def normalize_reply(data):
    """Fix two shape errors Groq's best-effort JSON mode makes against the report contract.

    A support naming both ``span_id`` and ``quote`` keeps the span; more than MAX_SUPPORTS
    supports keep the first ones. Only the shape changes: every claim still goes through
    claim validation and semantic verification downstream. Returns the number of edits.
    """
    edits = 0
    if isinstance(data, list):
        return sum(normalize_reply(item) for item in data)
    if not isinstance(data, dict):
        return 0
    supports = data.get("supports")
    if isinstance(supports, list):
        for support in supports:
            if isinstance(support, dict) and support.get("span_id") is not None and support.get("quote"):
                support["quote"] = ""
                edits += 1
        if len(supports) > MAX_SUPPORTS:
            del supports[MAX_SUPPORTS:]
            edits += 1
    return edits + sum(normalize_reply(value) for value in data.values() if isinstance(value, (dict, list)))


def token_limit(role, default):
    # Groq counts the reserved output against the per-minute quota; search queries are short.
    return min(default, 1200) if role == "QueryRewriter" else default


class GroqClient:
    provider = "groq"

    def __init__(self, api_key=None, model=DEFAULT_MODEL, client=None, *, request_timeout_seconds=30,
                 mode="schema", reasoning_effort="low", max_tokens=4000):
        if not 0 < request_timeout_seconds <= 60:
            raise ValueError("Groq timeout must be between 0 and 60 seconds")
        if mode not in {"schema", "object"}:
            raise ValueError("Groq mode must be schema or object")
        if client is None:
            if not api_key or not api_key.strip():
                raise LLMUnavailable("Groq is not configured")
            import httpx
            client = httpx.Client(base_url=BASE_URL, headers={"Authorization": f"Bearer {api_key}"},
                                  follow_redirects=False)
        self.client = client
        self.model = model
        self.mode = mode
        self.reasoning_effort = reasoning_effort
        self.max_tokens = max_tokens
        self.request_timeout_seconds = request_timeout_seconds
        self.last_call_status = "unchecked"

    def _body(self, schema, payload, role):
        user = json.dumps({"role": role, "data": payload}, ensure_ascii=False)
        json_schema = plain_schema(schema.model_json_schema())
        system = instruction_for(role)
        if self.mode == "schema":
            response_format = {"type": "json_schema",
                               "json_schema": {"name": schema.__name__, "schema": json_schema}}
        else:
            response_format = {"type": "json_object"}
            system += "\nReturn one JSON object matching this JSON Schema:\n" + json.dumps(json_schema)
        body = {"model": self.model, "stream": False, "temperature": 0, "max_completion_tokens": token_limit(role, self.max_tokens),
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "response_format": response_format}
        if self.model.startswith("openai/gpt-oss") and self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        return body

    def generate(self, schema, payload, role, budget):
        call = budget.reserve()
        tick = budget.clock()
        event = {"call": call, "role": role, "requested_model": self.model,
                 "status": "failed", "input_tokens": 0, "output_tokens": 0,
                 "thought_tokens": 0}
        try:
            response = self.client.post(
                "/chat/completions", json=self._body(schema, payload, role),
                timeout=min(self.request_timeout_seconds, budget.remaining_seconds))
            if response.status_code != 200:
                event["http_status"] = response.status_code
                event["failure_kind"] = "quota" if response.status_code == 429 else "provider_error"
                raise LLMUnavailable("Groq request rejected")
            data = response.json()
            usage = data.get("usage") or {}
            event["input_tokens"] = int(usage.get("prompt_tokens", 0) or 0)
            event["output_tokens"] = int(usage.get("completion_tokens", 0) or 0)
            event["returned_model"] = data.get("model")
            choice = data["choices"][0]
            if choice.get("finish_reason") != "stop" or budget.remaining_seconds <= 0:
                raise ValueError("unfinished response")
            reply = json.loads(choice["message"]["content"])
            edits = normalize_reply(reply)
            if edits:
                event["normalized_edits"] = edits
            result = schema.model_validate(reply)
            event["status"] = "completed"
            return result
        except Exception as exc:
            # SDK exceptions may include request payloads or credentials.
            if "failure_kind" not in event:
                name = type(exc).__name__
                if "Timeout" in name:
                    event["failure_kind"] = "timeout"
                elif name in {"ConnectError", "ConnectionError", "NetworkError", "APIConnectionError"}:
                    event["failure_kind"] = "connection"
                elif name in {"ValueError", "ValidationError", "JSONDecodeError", "KeyError",
                              "IndexError", "TypeError", "AttributeError"}:
                    event["failure_kind"] = "invalid_response"
                else:
                    event["failure_kind"] = "provider_error"
            raise LLMUnavailable("Groq structured generation failed") from None
        finally:
            self.last_call_status = "ready" if event["status"] == "completed" else "unavailable"
            event["seconds"] = budget.clock()-tick
            budget.record(event)
