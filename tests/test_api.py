import json
from types import SimpleNamespace

import httpx
from fastapi.testclient import TestClient
import pytest

from app.api import create_app
from src.contracts import PredictionResult
from src.screening import Recommendation, ScreeningAnswers
from src.ui.client import APIResponseError, LocalAPIClient


class TestPredictor:
    __test__ = False

    def __init__(self):
        self.calls = 0
        self.manifest = SimpleNamespace(model_dump=lambda **kw: {
            "model_id":"test_clinical12", "model_version":"1", "status":"provisional",
            "features":["_AGE80","BMI","SEXVAR","GENHLTH","BPHIGH6","TOLDHI3",
                        "CHCKDNY2","CHECKUP1","EXERANY2","CVDINFR4","DIFFWALK","MENTHLTH"],
        })

    def predict(self, profile):
        self.calls += 1
        return PredictionResult(model_id="test_clinical12",model_version="1",model_score=.6,
                                threshold=.5,flagged=True,calibrated_score=.2,
                                score_type="calibrated_survey_label_score")


@pytest.fixture
def setup():
    predictor = TestPredictor()
    with TestClient(create_app(predictor=predictor)) as client:
        yield client, predictor


def complete_profile():
    return {"_AGE80":52,"BMI":29.4,"SEXVAR":1,"GENHLTH":3,"BPHIGH6":1,"TOLDHI3":1,
            "CHCKDNY2":2,"CHECKUP1":1,"EXERANY2":2,"CVDINFR4":2,"DIFFWALK":2,"MENTHLTH":0,
            "ALC_DAYS":4,"BLIND":2,"EMPLOY1":1,"CHCCOPD3":2,"HAVARTH":2,"_SMOKER3":3,"CVDCRHD4":2}


def test_health_reports_missing_components_honestly(setup):
    client, _ = setup
    response=client.get("/health")
    assert response.status_code==200
    assert response.json()["components"]["model"] == "ready"
    assert response.json()["components"]["knowledge"] == "unavailable"


def test_model_endpoint_lists_the_nineteen_form_fields(setup):
    client,_=setup
    data=client.get("/v1/model").json()
    assert len(data["feature_schema"])==19 and data["minimum_known_features"]==16
    assert "INCOME3" not in data["feature_schema"]


def test_assessment_preserves_model_and_marks_partial(setup):
    client,predictor=setup
    response=client.post("/v1/assessments",json={"profile":complete_profile()})
    assert response.status_code==200
    report=response.json()
    assert report["status"]=="partial"
    assert report["prediction"]["model_score"]==.6
    assert report["prediction"]["flagged"] is True
    assert predictor.calls==1
    assert report["evidence"]==[]
    assert "profile" not in report


def test_incomplete_profile_never_calls_prediction(setup):
    client,predictor=setup
    report=client.post("/v1/assessments",json={"profile":{"_AGE80":52,"BMI":29.4}}).json()
    assert report["status"]=="needs_input"
    assert report["prediction"] is None
    assert predictor.calls==0
    assert report["missing_features"]


@pytest.mark.parametrize("body", [
    {"profile":{**complete_profile(),"target":1}},
    {"profile":{**complete_profile(),"BMI":-1}},
    {"profile":{**complete_profile(),"SEXVAR":True}},
    {"profile":complete_profile(),"question":"x"*2001},
    {"profile":complete_profile(),"answers":{"diagnosed":"PRIVATE"}},
    {"profile":complete_profile(),"answers":{"diagnosed":1}},
    {"profile":complete_profile(),"answers":{"glucose_test":"PRIVATE"}},
    {"profile":complete_profile(),"answers":{"unknown_field":"PRIVATE"}},
])
def test_bad_input_is_rejected_without_echoing_profile(setup,body):
    client,predictor=setup
    response=client.post("/v1/assessments",json=body)
    assert response.status_code==422
    assert predictor.calls==0
    assert "input" not in str(response.json())
    assert "PRIVATE" not in response.text and set(response.json())=={"error","fields"}


def test_no_key_does_not_generate_fake_qa(setup):
    client,_=setup
    response=client.post("/v1/questions",json={"question":"Vì sao cần kiểm tra đường huyết?"})
    assert response.status_code==200
    assert response.json()["status"]=="insufficient_evidence"
    assert response.json()["evidence"]==[]


def test_invalid_session_is_not_treated_as_personal_context(setup):
    client,_=setup
    response=client.post("/v1/questions",json={"question":"Giải thích kết quả", "assessment_id":"unknown"})
    assert response.status_code==404


def test_request_without_answers_keeps_its_result_and_gains_a_recommendation(setup):
    client,_=setup
    reports=[client.post("/v1/assessments",json={"profile":complete_profile(),**extra}).json()
             for extra in ({},{"answers":None},{"answers":{}})]
    for report in reports:
        assert report["status"]=="partial" and report["prediction"]["model_score"]==.6
        assert report["recommendation"]==reports[0]["recommendation"]
        assert "answers" not in report
    Recommendation.model_validate(reports[0]["recommendation"])


def test_flagged_profile_that_meets_the_criteria_should_test_soon(setup):
    client,_=setup
    report=client.post("/v1/assessments",json={"profile":complete_profile(),"answers":{
        "diagnosed":False,"relative_diabetes":True,"glucose_test":"never"}}).json()
    assert report["recommendation"]["level"]=="test_soon"
    assert report["recommendation"]["criteria_met"] is True


def test_incomplete_profile_still_has_a_recommendation(setup):
    client,predictor=setup
    report=client.post("/v1/assessments",json={"profile":{"_AGE80":52,"BMI":29.4}}).json()
    assert report["status"]=="needs_input" and report["prediction"] is None
    assert report["recommendation"]["level"]=="test_routine"
    assert predictor.calls==0


def test_diagnosed_person_gets_no_score_and_no_stored_report(setup):
    client,predictor=setup
    response=client.post("/v1/assessments",json={"profile":complete_profile(),"answers":{"diagnosed":True}})
    report=response.json()
    assert response.status_code==200 and report["status"]=="not_applicable"
    assert report["prediction"] is None and predictor.calls==0
    assert report["recommendation"]["level"]=="already_diagnosed"
    followup=client.post("/v1/questions",json={"question":"Giải thích kết quả","assessment_id":report["assessment_id"]})
    assert followup.status_code==404


def test_client_sends_answers_only_when_given_and_checks_the_recommendation(setup):
    api,_=setup
    recommendation=api.post("/v1/assessments",json={"profile":complete_profile()}).json()["recommendation"]
    bodies=[];data={"prediction":None,"recommendation":recommendation}
    def handle(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200,json=data)
    client=LocalAPIClient("http://127.0.0.1:8000",transport=httpx.MockTransport(handle))
    assert client.assess(complete_profile())==data
    client.assess(complete_profile(),answers=ScreeningAnswers(diagnosed=False,glucose_test="never"))
    assert set(bodies[0])=={"profile","question"}
    assert bodies[1]["answers"]=={"diagnosed":False,"relative_diabetes":None,
                                  "gestational_diabetes":None,"glucose_test":"never"}
    data={"prediction":None}
    assert client.assess(complete_profile())==data
    data={"prediction":None,"recommendation":{**recommendation,"level":"invented"}}
    with pytest.raises(APIResponseError):client.assess(complete_profile())
    client.close()


def test_summary_endpoint_needs_a_live_report_and_reports_a_missing_service(setup):
    client,_=setup
    report=client.post("/v1/assessments",json={"profile":complete_profile()}).json()
    assert [item["id"] for item in report["factors"]][:2]==["bmi","inactivity"]
    path="/v1/assessments/"+report["assessment_id"]+"/summary"
    response=client.post(path)
    assert response.status_code==200
    assert response.json()["status"]=="unavailable" and response.json()["claims"]==[]
    assert client.post("/v1/assessments/unknown/summary").status_code==404
    assert client.post("/v1/assessments/"+"x"*101+"/summary").status_code==422


def test_client_checks_the_factor_list_and_the_summary(setup):
    api,_=setup
    factors=api.post("/v1/assessments",json={"profile":complete_profile()}).json()["factors"]
    paths=[];data={"prediction":None,"factors":factors}
    def handle(request):
        paths.append(request.url.raw_path.decode())
        return httpx.Response(200,json=data)
    client=LocalAPIClient("http://127.0.0.1:8000",transport=httpx.MockTransport(handle))
    assert client.assess(complete_profile())==data
    data={"prediction":None,"factors":[{**factors[0],"group":"invented"}]}
    with pytest.raises(APIResponseError):client.assess(complete_profile())
    data={"status":"complete","claims":[{"statement":"a","citation_ids":["b"]}]}
    assert client.summary("a/b")==data and paths[-1]=="/v1/assessments/a%2Fb/summary"
    for data in ({"status":"complete"},{"status":"other","claims":[]},{"status":"complete","claims":[{"statement":1}]},[]):
        with pytest.raises(APIResponseError):client.summary("a")
    client.close()
