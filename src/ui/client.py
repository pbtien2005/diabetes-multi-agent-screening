from urllib.parse import urlsplit

import httpx
from urllib.parse import quote, urlencode
from pydantic import ValidationError

from src.contracts import PredictionResult
from src.data.profile import SCHEMAS, validate_profile
from src.factors import FactorNote
from src.screening import Recommendation


class APIResponseError(RuntimeError):
    pass


class SessionExpired(APIResponseError):
    """The API no longer remembers the report or the conversation that the request names."""


def validate_api_url(url, local_port=8000):
    parsed=urlsplit(url)
    expected_port = 8000 if parsed.hostname == "api" else local_port
    if (parsed.scheme!='http' or parsed.hostname not in {'localhost','127.0.0.1','api'}
            or not 1 <= expected_port <= 65535 or parsed.port!=expected_port or parsed.username or parsed.password
            or parsed.path not in {'','/'} or parsed.query or parsed.fragment):
        raise ValueError('API URL must point to the local demo')
    return url.rstrip('/')


class LocalAPIClient:
    def __init__(self,base_url,transport=None,*,local_port=8000):
        self.client=httpx.Client(base_url=validate_api_url(base_url, local_port),
            timeout=httpx.Timeout(100,connect=3,write=5,pool=3),follow_redirects=False,
            transport=transport)

    def close(self):
        self.client.close()

    def _request(self,method,path,body=None):
        try:
            response=self.client.request(method,path,json=body)
            if response.status_code==404:
                raise SessionExpired('Phiên làm việc đã hết hạn.')
            if response.status_code!=200:
                raise APIResponseError('API chưa xử lý được yêu cầu; hãy kiểm tra trạng thái dịch vụ.')
            return response.json()
        except (httpx.HTTPError,ValueError):
            raise APIResponseError('Không kết nối được API local hoặc phản hồi không hợp lệ.') from None

    def health(self):
        return self._request('GET','/health')

    def model(self):
        result=self._request('GET','/v1/model')
        if tuple(result.get('manifest',{}).get('features',[])) not in {features for features, _ in SCHEMAS.values()}:
            raise APIResponseError('Schema mô hình không khớp biểu mẫu sức khỏe.')
        return result

    def knowledge_graph(self, query="", predicate=None):
        params = {"query": query}
        if predicate:
            params["predicate"] = predicate
        return self._request("GET", "/v1/knowledge/graph?" + urlencode(params))

    def assess(self,profile,question=None,answers=None):
        checked=validate_profile(profile)
        body={'profile':checked.values,'question':question}
        if answers is not None:
            body['answers']=answers.model_dump()
        result=self._request('POST','/v1/assessments',body)
        try:
            if result.get('prediction') is not None:
                PredictionResult.model_validate(result['prediction'])
        except ValidationError:
            raise APIResponseError('Kết quả mô hình không đạt kiểm tra tính nhất quán.') from None
        try:
            if result.get('recommendation') is not None:
                Recommendation.model_validate(result['recommendation'])
        except ValidationError:
            raise APIResponseError('Khuyến nghị xét nghiệm không đúng định dạng.') from None
        try:
            for item in result.get('factors') or []:
                FactorNote.model_validate(item)
        except (ValidationError,TypeError):
            raise APIResponseError('Danh sách yếu tố không đúng định dạng.') from None
        return result

    def summary(self,assessment_id):
        result=self._request('POST','/v1/assessments/'+quote(assessment_id,safe='')+'/summary')
        claims=result.get('claims') if isinstance(result,dict) else None
        if (not isinstance(claims,list) or result.get('status') not in {'complete','partial','unavailable'}
                or not all(isinstance(claim,dict) and isinstance(claim.get('statement'),str)
                           and isinstance(claim.get('citation_ids'),list) for claim in claims)):
            raise APIResponseError('Đoạn tóm tắt không đúng định dạng.')
        return result

    def question(self,question,assessment_id=None,conversation_id=None):
        body = {'question':question,'assessment_id':assessment_id}
        if conversation_id:
            body["conversation_id"] = conversation_id
        return self._request('POST','/v1/questions',body)
