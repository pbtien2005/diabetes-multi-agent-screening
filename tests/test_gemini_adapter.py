import json
from types import SimpleNamespace

import pytest

from src.agents.contracts import ToolSelection
from src.llm.gemini import CallBudget, BudgetExhausted, GeminiClient, LLMUnavailable


class Wire:
    def __init__(self,output=None,error=None):
        self.requests=[];self.output=output;self.error=error

    def create(self,**kwargs):
        self.requests.append(kwargs)
        if self.error:raise self.error
        return SimpleNamespace(status='completed',output_text=self.output or json.dumps({'tool':'finish','query':''}),
                               usage=SimpleNamespace(total_input_tokens=100,total_output_tokens=10,total_thought_tokens=0),
                               model='gemini-3.8-flash')


def test_sdk_requests_are_stateless_structured_and_bounded():
    wire=Wire();client=GeminiClient(client=SimpleNamespace(interactions=wire))
    budget=CallBudget(max_calls=2)
    result=client.generate(ToolSelection,{'question':'diabetes'},'KnowledgeAgent',budget)
    assert result.tool=='finish'
    request=wire.requests[0]
    assert request['store'] is False and request['automatic_continuation'] is False
    assert request['stream'] is False
    assert request['response_format'][0]['mime_type']=='application/json'
    assert 'tools' not in request
    assert 0<request['timeout']<=20
    assert budget.calls==1 and budget.events[0]['input_tokens']==100
    assert 'question' not in budget.events[0]


def test_bad_json_and_provider_error_still_consume_a_call():
    for wire in [Wire(output='not json'),Wire(error=RuntimeError('SECRET_PROVIDER_DETAIL'))]:
        budget=CallBudget(max_calls=1)
        client=GeminiClient(client=SimpleNamespace(interactions=wire))
        with pytest.raises(LLMUnavailable) as caught:
            client.generate(ToolSelection,{},'KnowledgeAgent',budget)
        assert 'SECRET_PROVIDER_DETAIL' not in str(caught.value)
        assert budget.calls==1
        with pytest.raises(BudgetExhausted):
            client.generate(ToolSelection,{},'KnowledgeAgent',budget)
        assert len(wire.requests)==1


def test_expired_deadline_does_not_send_a_request():
    clock=[0.]
    budget=CallBudget(deadline_seconds=1,clock=lambda:clock[0]);clock[0]=2.
    wire=Wire()
    with pytest.raises(BudgetExhausted):
        GeminiClient(client=SimpleNamespace(interactions=wire)).generate(ToolSelection,{},'KnowledgeAgent',budget)
    assert wire.requests==[]


def test_missing_key_is_not_an_attempt_to_call_gemini():
    with pytest.raises(LLMUnavailable):GeminiClient(api_key='')


@pytest.mark.parametrize('status',[200,429,500])
def test_real_sdk_serializes_schema_and_never_retries(monkeypatch,status):
    import httpx
    from google import genai
    original=genai.Client;requests=[]
    def handler(request):
        requests.append(json.loads(request.content))
        if status!=200:return httpx.Response(status,json={'error':{'message':'TEST ONLY'}})
        return httpx.Response(200,json={'status':'completed','model':'gemini-3.8-flash',
            'steps':[{'type':'model_output','content':[{'type':'text','text':'{"tool":"finish","query":""}'}]}]})
    def factory(**kwargs):
        assert kwargs['http_options'].retry_options.attempts==0
        kwargs['http_options'].httpx_client=httpx.Client(transport=httpx.MockTransport(handler))
        return original(**kwargs)
    monkeypatch.setattr(genai,'Client',factory)
    adapter=GeminiClient(api_key='TEST_ONLY_NOT_A_REAL_KEY')
    try:
        if status==200:
            assert adapter.generate(ToolSelection,{},'KnowledgeAgent',CallBudget()).tool=='finish'
        else:
            with pytest.raises(LLMUnavailable):adapter.generate(ToolSelection,{},'KnowledgeAgent',CallBudget())
        assert len(requests)==1
        assert requests[0]['response_format'][0]['schema']['properties']['tool']['enum']
        assert requests[0]['store'] is False
    finally:adapter.client.close()
