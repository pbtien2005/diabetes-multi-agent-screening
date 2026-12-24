"""Prove a real Neo4j outage leaves the Docker assessment score intact."""
import json
from pathlib import Path
import subprocess
from time import perf_counter

import httpx

ROOT = Path(__file__).resolve().parents[1]
API = 'http://127.0.0.1:8000'


def docker(*args):
    subprocess.run(['docker', 'compose', *args], cwd=ROOT, check=True,
                   capture_output=True, text=True, timeout=150)


def main():
    profile = json.loads((ROOT / 'examples/demo_profiles.json').read_text(
        encoding='utf-8'))['profiles'][0]['profile']
    with httpx.Client(base_url=API, timeout=100) as client:
        health = client.get('/health').raise_for_status().json()
        if health['components']['neo4j'] != 'ready' or health['components']['gemini'] != 'unavailable':
            raise RuntimeError('fault experiment expects the offline demo with Neo4j up')
        before = client.post('/v1/assessments', json={'profile': profile}).raise_for_status().json()
        assert before['evidence'] and before['prediction']
        try:
            docker('stop', 'neo4j')
            started = perf_counter()
            failed = client.post('/v1/assessments', json={'profile': profile}).raise_for_status().json()
            elapsed = perf_counter() - started
            assert failed['status'] == 'partial' and failed['knowledge_status'] == 'failed'
            assert failed['prediction'] == before['prediction']
            assert failed['evidence'] == [] and failed['claims'] == []
            assert client.get('/health').raise_for_status().json()['components']['neo4j'] == 'unavailable'
        finally:
            docker('up', '-d', '--wait', '--wait-timeout', '110', 'neo4j')
        recovered = client.post('/v1/assessments', json={'profile': profile}).raise_for_status().json()
        assert recovered['prediction'] == before['prediction'] and recovered['evidence']
        assert client.get('/health').raise_for_status().json()['components']['neo4j'] == 'ready'
    report = {'status': 'passed', 'scenario': 'actual Docker Neo4j stop and recovery',
              'before_evidence': len(before['evidence']), 'outage_evidence': len(failed['evidence']),
              'recovered_evidence': len(recovered['evidence']), 'outage_status': failed['status'],
              'prediction_unchanged': True, 'recovered_without_api_restart': True,
              'outage_request_seconds': elapsed}
    path = ROOT / 'reports/e2e/database_fault.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
