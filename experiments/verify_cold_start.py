"""Check an isolated API container can boot and score when Neo4j is unreachable."""
import json
from pathlib import Path
import re
import subprocess
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
CHECK = """
import json
from pathlib import Path
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import Request, urlopen

base = 'http://127.0.0.1:8000'
deadline = monotonic() + 110
while True:
    try:
        with urlopen(base + '/health', timeout=4) as response:
            health = json.load(response)
        break
    except (URLError, TimeoutError):
        if monotonic() >= deadline:
            raise
        sleep(1)

assert health['components']['model'] == 'ready'
assert health['components']['knowledge'] == 'ready'
assert health['components']['neo4j'] == 'unavailable'
assert health['components']['gemini'] == 'unavailable'
profile = json.loads(Path('examples/demo_profiles.json').read_text(encoding='utf-8'))['profiles'][0]['profile']
request = Request(base + '/v1/assessments', json.dumps({'profile':profile}).encode(),
                  headers={'Content-Type':'application/json'}, method='POST')
with urlopen(request, timeout=95) as response:
    assessment = json.load(response)
prediction = assessment['prediction']
assert prediction['flagged'] == (prediction['model_score'] >= prediction['threshold'])
assert assessment['status'] == 'partial' and assessment['evidence']
assert all(item['backend'] == 'local' for item in assessment['evidence'])
print(json.dumps({'status':'passed','scenario':'fresh API process without Neo4j',
                  'components':health['components'],'assessment_status':assessment['status'],
                  'model_id':prediction['model_id'],'numeric_contract':True,
                  'evidence_backend':'local','evidence_count':len(assessment['evidence'])}))
"""


def docker(*args, input_text=None, timeout=150):
    return subprocess.run(['docker', *args], cwd=ROOT, input=input_text, text=True,
                          encoding='utf-8', capture_output=True, check=True, timeout=timeout).stdout.strip()


def main():
    name = f'diabetes-api-cold-check-{uuid4().hex[:10]}'
    container_id = docker('compose', 'run', '-d', '--rm', '--no-deps', '--name', name,
                          '-e', 'NEO4J_URI=bolt://127.0.0.1:7687', '-e', 'GEMINI_API_KEY=', 'api')
    if not re.fullmatch(r'[0-9a-f]{64}', container_id):
        raise RuntimeError('expected the ID of the isolated API container')
    if docker('inspect', '--format', '{{.Name}}', container_id) != '/' + name:
        raise RuntimeError('unexpected container identity')
    try:
        assert docker('port', container_id) == ''
        result = json.loads(docker('exec', '-i', container_id, 'python', '-', input_text=CHECK))
        result['published_ports'] = []
        result['existing_stack_restarted'] = False
    finally:
        docker('stop', container_id, timeout=25)
    destination = ROOT / 'reports/e2e/database_cold_start.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
