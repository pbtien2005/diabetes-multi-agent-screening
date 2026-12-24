"""Claude structured generation with the same contract as GeminiClient.

One Messages API call per ``generate``. No tools, no streaming, and no implicit
retries (``max_retries=0``) so every attempt is counted by ``CallBudget``.
"""
import json

from src.llm.gemini import LLMUnavailable, instruction_for

DEFAULT_MODEL = "claude-opus-5-5"
# httpx2 crashes on brotli replies when an older system brotli (<1.2) is importable.
HEADERS = {"Accept-Encoding": "gzip, deflate"}


class ClaudeClient:
    provider = "claude"

    def __init__(self, api_key=None, model=DEFAULT_MODEL, client=None, *,
                 request_timeout_seconds=30, effort="low", max_tokens=8000):
        if not 0 < request_timeout_seconds <= 60:
            raise ValueError("Claude timeout must be between 0 and 60 seconds")
        if client is None:
            if not api_key or not api_key.strip():
                raise LLMUnavailable("Claude is not configured")
            import anthropic
            client = anthropic.Anthropic(api_key=api_key, max_retries=0, default_headers=HEADERS,
                                         timeout=float(request_timeout_seconds))
        self.client = client
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.request_timeout_seconds = request_timeout_seconds
        self.last_call_status = "unchecked"

    def generate(self, schema, payload, role, budget):
        call = budget.reserve()
        tick = budget.clock()
        event = {"call": call, "role": role, "requested_model": self.model,
                 "status": "failed", "input_tokens": 0, "output_tokens": 0,
                 "thought_tokens": 0}
        try:
            response = self.client.messages.parse(
                model=self.model, max_tokens=self.max_tokens, system=instruction_for(role),
                messages=[{"role": "user",
                           "content": json.dumps({"role": role, "data": payload}, ensure_ascii=False)}],
                output_format=schema, output_config={"effort": self.effort},
                timeout=min(self.request_timeout_seconds, budget.remaining_seconds))
            usage = getattr(response, "usage", None)
            event["input_tokens"] = int(getattr(usage, "input_tokens", 0) or 0)
            event["output_tokens"] = int(getattr(usage, "output_tokens", 0) or 0)
            event["returned_model"] = getattr(response, "model", None)
            stop = getattr(response, "stop_reason", None)
            if stop != "end_turn" or budget.remaining_seconds <= 0:
                raise ValueError("unfinished response")
            result = getattr(response, "parsed_output", None)
            if result is None:
                raise ValueError("no structured output")
            event["status"] = "completed"
            return result
        except Exception as exc:
            # SDK exceptions may include request payloads or credentials.
            name = type(exc).__name__
            status_code = getattr(exc, "status_code", None)
            if status_code == 429 or name == "RateLimitError":
                event["failure_kind"] = "quota"
            elif "Timeout" in name:
                event["failure_kind"] = "timeout"
            elif name in {"ConnectError", "ConnectionError", "APIConnectionError"}:
                event["failure_kind"] = "connection"
            elif name in {"ValueError", "ValidationError", "JSONDecodeError"}:
                event["failure_kind"] = "invalid_response"
            else:
                event["failure_kind"] = "provider_error"
            raise LLMUnavailable("Claude structured generation failed") from None
        finally:
            self.last_call_status = "ready" if event["status"] == "completed" else "unavailable"
            event["seconds"] = budget.clock()-tick
            budget.record(event)
