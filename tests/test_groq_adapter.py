import json
from types import SimpleNamespace

import pytest

from src.agents.contracts import RagNarrative, ToolSelection
from src.llm.gemini import BudgetExhausted, CallBudget, LLMUnavailable
from src.llm.groq import GroqClient, plain_schema


class Wire:
    def __init__(self, content=None, status=200, finish='stop', error=None):
        self.requests = []
        self.content = content if content is not None else json.dumps({'tool': 'finish', 'query': ''})
        self.status = status
        self.finish = finish
        self.error = error

    def post(self, path, **kwargs):
        self.requests.append({'path': path, **kwargs})
        if self.error:
            raise self.error
        body = {'model': 'openai/gpt-oss-120b', 'usage': {'prompt_tokens': 90, 'completion_tokens': 12},
                'choices': [{'finish_reason': self.finish, 'message': {'content': self.content}}]}
        return SimpleNamespace(status_code=self.status, json=lambda: body)


def make(wire, **kwargs):
    return GroqClient(client=wire, **kwargs)


def test_request_is_single_structured_and_bounded():
    wire = Wire()
    budget = CallBudget(max_calls=2)
    result = make(wire).generate(ToolSelection, {'question': 'diabetes'}, 'KnowledgeAgent', budget)
    assert result.tool == 'finish'
    request = wire.requests[0]
    body = request['json']
    assert request['path'] == '/chat/completions'
    assert body['stream'] is False and 'tools' not in body
    assert body['response_format']['type'] == 'json_schema'
    assert body['response_format']['json_schema']['name'] == 'ToolSelection'
    assert body['reasoning_effort'] == 'low' and body['model'] == 'openai/gpt-oss-120b'
    assert [m['role'] for m in body['messages']] == ['system', 'user']
    assert 0 < request['timeout'] <= 30
    assert budget.calls == 1 and budget.events[0]['input_tokens'] == 90
    assert budget.events[0]['output_tokens'] == 12
    assert 'question' not in budget.events[0]


def test_reasoning_effort_is_sent_only_to_gpt_oss_models():
    wire = Wire()
    make(wire, model='qwen/qwen3.8-27b').generate(ToolSelection, {}, 'KnowledgeAgent', CallBudget())
    assert 'reasoning_effort' not in wire.requests[0]['json']


def test_object_mode_puts_the_schema_in_the_prompt():
    wire = Wire()
    make(wire, mode='object').generate(ToolSelection, {}, 'KnowledgeAgent', CallBudget())
    body = wire.requests[0]['json']
    assert body['response_format'] == {'type': 'json_object'}
    assert '"tool"' in body['messages'][0]['content'] and 'JSON Schema' in body['messages'][0]['content']


def test_schema_is_inlined_and_stripped_of_constraints():
    schema = plain_schema(RagNarrative.model_json_schema())
    text = json.dumps(schema)
    assert '$ref' not in text and '$defs' not in text
    for keyword in ('minLength', 'maxLength', 'minItems', 'maxItems', 'title'):
        assert f'"{keyword}"' not in text
    assert {'claims', 'abstain', 'missing_aspects', 'followup_query'} <= set(schema['properties'])
    claim = schema['properties']['claims']['items']
    assert {'statement', 'supports'} <= set(claim['properties'])


def narrative(supports):
    return json.dumps({'abstain': False, 'missing_aspects': [], 'followup_query': '',
                       'claims': [{'statement': 'x', 'supports': supports}]})


def test_span_plus_quote_and_extra_supports_are_normalized():
    supports = [{'chunk_id': 'c1', 'quote': 'q1', 'span_id': 2}] + [
        {'chunk_id': f'c{i}', 'quote': '', 'span_id': i} for i in range(2, 7)]
    budget = CallBudget(max_calls=1)
    result = make(Wire(content=narrative(supports))).generate(RagNarrative, {}, 'ReportAgent', budget)
    claim = result.claims[0]
    assert len(claim.supports) == 3
    assert claim.supports[0].span_id == 2 and claim.supports[0].quote == ''
    assert budget.events[0]['normalized_edits'] == 2 and budget.events[0]['status'] == 'completed'


def test_quote_only_support_is_left_untouched():
    budget = CallBudget(max_calls=1)
    result = make(Wire(content=narrative([{'chunk_id': 'c1', 'quote': 'text'}]))).generate(
        RagNarrative, {}, 'ReportAgent', budget)
    assert result.claims[0].supports[0].quote == 'text'
    assert 'normalized_edits' not in budget.events[0]


def test_normalization_does_not_hide_a_support_with_neither_selector():
    budget = CallBudget(max_calls=1)
    with pytest.raises(LLMUnavailable):
        make(Wire(content=narrative([{'chunk_id': 'c1', 'quote': ''}]))).generate(
            RagNarrative, {}, 'ReportAgent', budget)
    assert budget.events[0]['failure_kind'] == 'invalid_response'


def test_property_named_like_a_keyword_is_kept():
    out = plain_schema({'type': 'object', 'properties': {'title': {'type': 'string', 'minLength': 1}}})
    assert out == {'type': 'object', 'properties': {'title': {'type': 'string'}}}


@pytest.mark.parametrize('kwargs,kind', [
    ({'status': 429}, 'quota'), ({'status': 500}, 'provider_error'), ({'status': 403}, 'provider_error'),
    ({'finish': 'length'}, 'invalid_response'), ({'content': 'not json'}, 'invalid_response'),
    ({'content': json.dumps({'tool': 'bogus'})}, 'invalid_response'),
])
def test_bad_replies_consume_a_call_and_are_classified(kwargs, kind):
    wire = Wire(**kwargs)
    budget = CallBudget(max_calls=1)
    client = make(wire)
    with pytest.raises(LLMUnavailable):
        client.generate(ToolSelection, {}, 'KnowledgeAgent', budget)
    assert budget.events[0]['failure_kind'] == kind
    assert client.last_call_status == 'unavailable'
    with pytest.raises(BudgetExhausted):
        client.generate(ToolSelection, {}, 'KnowledgeAgent', budget)
    assert len(wire.requests) == 1


def test_transport_errors_do_not_leak_details():
    class ReadTimeout(Exception):
        pass

    class ConnectError(Exception):
        pass

    for error, kind in [(ReadTimeout('SECRET'), 'timeout'), (ConnectError('SECRET'), 'connection'),
                        (RuntimeError('SECRET'), 'provider_error')]:
        budget = CallBudget(max_calls=1)
        with pytest.raises(LLMUnavailable) as caught:
            make(Wire(error=error)).generate(ToolSelection, {}, 'KnowledgeAgent', budget)
        assert 'SECRET' not in str(caught.value)
        assert budget.events[0]['failure_kind'] == kind
        assert budget.provider_failure == kind


def test_expired_deadline_does_not_send_a_request():
    clock = [0.]
    budget = CallBudget(deadline_seconds=1, clock=lambda: clock[0])
    clock[0] = 2.
    wire = Wire()
    with pytest.raises(BudgetExhausted):
        make(wire).generate(ToolSelection, {}, 'KnowledgeAgent', budget)
    assert wire.requests == []


def test_missing_key_and_bad_mode_are_rejected():
    with pytest.raises(LLMUnavailable):
        GroqClient(api_key='')
    with pytest.raises(ValueError):
        GroqClient(client=Wire(), mode='other')
