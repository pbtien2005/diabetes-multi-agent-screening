"""Record non-secret evidence about the running three-service demo stack."""
import json
from pathlib import Path
import subprocess

import httpx

ROOT=Path(__file__).resolve().parents[1]


def command(args):
    return subprocess.run(args,cwd=ROOT,check=True,capture_output=True,text=True,encoding='utf-8').stdout.strip()


def main():
    command(['docker','compose','config','--quiet'])
    raw=command(['docker','compose','ps','--format','json'])
    services=[json.loads(line) for line in raw.splitlines() if line]
    assert {row['Service'] for row in services}=={'api','ui','neo4j'}
    public=[]
    for row in services:
        assert row['State']=='running'
        assert row.get('Health','') in {'','healthy'}
        ports=row.get('Publishers') or []
        assert all(port['URL']=='127.0.0.1' for port in ports)
        public.append({'service':row['Service'],'state':row['State'],'health':row.get('Health'),
                       'published_ports':ports})
    health=httpx.get('http://127.0.0.1:8000/health',timeout=15).json()
    assert all(health['components'][name]=='ready' for name in ['model','knowledge','neo4j'])
    assert httpx.get('http://127.0.0.1:8501/_stcore/health',timeout=10).status_code==200
    check=command(['docker','compose','exec','-T','api','python','-m','pip','check'])
    assert 'No broken requirements found' in check
    script="""import json,os,platform,importlib.metadata as m
from pathlib import Path
print(json.dumps({'python':platform.python_version(),'uid':os.getuid(),'env_file_in_image':Path('/app/.env').exists(),
'versions':{name:m.version(name) for name in ['numpy','scikit-learn','torch','transformers','sentence-transformers','google-genai','langgraph','neo4j','fastapi','streamlit']}}))"""
    runtime=json.loads(command(['docker','compose','exec','-T','api','python','-c',script]))
    assert runtime['uid']==10001 and runtime['env_file_in_image'] is False
    report={'status':'passed','scope':'running local Docker stack built from project Dockerfile',
            'services':public,'api_health':health,'runtime':runtime,'pip_check':check,
            'image_id':command(['docker','image','inspect','diabetes-screening-demo:local','--format','{{.Id}}']),
            'e2e_report':'reports/e2e/verification.json','gemini_live_status':'not_verified_by_this_check'}
    (ROOT/'reports/docker_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'status':report['status'],'services':len(services),'api_health':health,
                      'pip_check':check,'python':runtime['python']}))


if __name__=='__main__':main()
