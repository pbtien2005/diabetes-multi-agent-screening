import pytest
from types import SimpleNamespace

from src.agents.contracts import ToolSelection
from src.llm.claude import ClaudeClient
from src.llm.gemini import BudgetExhausted, CallBudget, LLMUnavailable


class Wire:
    def __init__(self, parsed=None, error=None, stop='end_turn'):
        self.requests = []
        self.parsed = parsed if parsed is not None else ToolSelection(tool='finish', query='')
        self.error = error
        self.stop = stop

    def parse(self, **kwargs):
        self.requests.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(parsed_output=self.parsed, stop_reason=self.stop, model='claude-opus-5-5',
                               usage=SimpleNamespace(input_tokens=120, output_tokens=15))


def make(wire):
    return ClaudeClient(client=SimpleNamespace(messages=wire))


def test_request_is_single_structured_and_bounded():
    wire = Wire()
    budget = CallBudget(max_calls=2)
    result = make(wire).generate(ToolSelection, {'question': 'diabetes'}, 'KnowledgeAgent', budget)
    assert result.tool == 'finish'
    request = wire.requests[0]
    assert request['output_format'] is ToolSelection
    assert request['model'] == 'claude-opus-5-5'
    assert 'tools' not in request and 'stream' not in request
    assert 'temperature' not in request and 'thinking' not in request
    assert request['output_config'] == {'effort': 'low'}
    assert 0 < request['timeout'] <= 30
    assert budget.calls == 1 and budget.events[0]['input_tokens'] == 120
    assert budget.events[0]['output_tokens'] == 15
    assert 'question' not in budget.events[0]


def test_provider_errors_are_classified_without_leaking_details():
    class RateLimitError(Exception):
        status_code = 429

    class APITimeoutError(Exception):
        pass

    cases = [(RateLimitError('SECRET'), 'quota'), (APITimeoutError('SECRET'), 'timeout'),
             (RuntimeError('SECRET'), 'provider_error')]
    for error, kind in cases:
        budget = CallBudget(max_calls=1)
        client = make(Wire(error=error))
        with pytest.raises(LLMUnavailable) as caught:
            client.generate(ToolSelection, {}, 'KnowledgeAgent', budget)
        assert 'SECRET' not in str(caught.value)
        assert budget.events[0]['failure_kind'] == kind
        assert budget.provider_failure == kind
        assert client.last_call_status == 'unavailable'
        with pytest.raises(BudgetExhausted):
            client.generate(ToolSelection, {}, 'KnowledgeAgent', budget)


@pytest.mark.parametrize('stop', ['max_tokens', 'refusal'])
def test_unfinished_or_refused_response_is_not_accepted(stop):
    budget = CallBudget(max_calls=1)
    with pytest.raises(LLMUnavailable):
        make(Wire(stop=stop)).generate(ToolSelection, {}, 'KnowledgeAgent', budget)
    assert budget.events[0]['failure_kind'] == 'invalid_response'


def test_missing_parsed_output_is_invalid_response():
    budget = CallBudget(max_calls=1)
    wire = Wire()
    wire.parsed = None
    # parsed=None falls back to a valid default in Wire, so build the response directly.
    wire.parse = lambda **kw: SimpleNamespace(parsed_output=None, stop_reason='end_turn', model='m',
                                              usage=SimpleNamespace(input_tokens=1, output_tokens=1))
    with pytest.raises(LLMUnavailable):
        make(wire).generate(ToolSelection, {}, 'KnowledgeAgent', budget)
    assert budget.events[0]['failure_kind'] == 'invalid_response'


def test_expired_deadline_does_not_send_a_request():
    clock = [0.]
    budget = CallBudget(deadline_seconds=1, clock=lambda: clock[0])
    clock[0] = 2.
    wire = Wire()
    with pytest.raises(BudgetExhausted):
        make(wire).generate(ToolSelection, {}, 'KnowledgeAgent', budget)
    assert wire.requests == []


def test_missing_key_is_not_an_attempt_to_call_claude():
    with pytest.raises(LLMUnavailable):
        ClaudeClient(api_key='')
