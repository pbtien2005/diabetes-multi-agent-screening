from fastapi.testclient import TestClient

from app.api import create_app
from src.service import AssessmentService


def test_actual_chunked_body_is_limited_even_without_content_length():
    with TestClient(create_app(service=AssessmentService())) as client:
        response=client.post('/v1/questions',content=iter([b'x'*9000,b'x'*9000]),
                             headers={'content-type':'application/json'})
        assert response.status_code==413
        assert response.json()=={'error':'request_too_large'}


def test_forged_short_content_length_cannot_bypass_body_limit():
    with TestClient(create_app(service=AssessmentService())) as client:
        response=client.post('/v1/questions',content=b'x'*17000,
                             headers={'content-type':'application/json','content-length':'1'})
        assert response.status_code==413


def test_cross_origin_and_host_boundaries_are_enforced():
    with TestClient(create_app(service=AssessmentService())) as client:
        assert client.get('/health',headers={'origin':'https://external.example'}).status_code==403
        assert client.get('/health',headers={'host':'external.example'}).status_code==400


def test_deadline_returns_a_bounded_error_for_a_stalled_workflow():
    from threading import Event
    from time import monotonic

    release = Event()

    class StalledService(AssessmentService):
        def answer(self, *args):
            release.wait(3)
            return {}

    try:
        with TestClient(create_app(service=StalledService(), request_timeout_seconds=.08)) as client:
            started = monotonic()
            response = client.post('/v1/questions', json={'question': 'A1C là gì?'})
            assert response.status_code == 504
            assert response.json() == {'error': 'assessment_deadline_exceeded'}
            assert monotonic() - started < 1
    finally:
        release.set()
