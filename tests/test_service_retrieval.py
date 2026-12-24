from src.contracts import PredictionResult
from src.service import AssessmentService


PROFILE={'_AGE80':52,'BMI':29.4,'SEXVAR':1,'GENHLTH':3,'BPHIGH6':1,'TOLDHI3':1,
         'CHCKDNY2':2,'CHECKUP1':1,'EXERANY2':2,'CVDINFR4':2,'DIFFWALK':2,'MENTHLTH':0,
         'ALC_DAYS':4,'BLIND':2,'EMPLOY1':1,'CHCCOPD3':2,'HAVARTH':2,'_SMOKER3':3,'CVDCRHD4':2}


class Predictor:
    def predict(self,profile):
        return PredictionResult(model_id='test',model_version='1',model_score=.6,threshold=.5,
                                flagged=True,calibrated_score=.2,score_type='calibrated_survey_label_score')


class Knowledge:
    backend='local'
    def search(self,query,k=8,mode='hybrid_kg'):
        return [{'chunk_id':'niddk:1','source_id':'niddk','title':'Diabetes testing',
                 'heading':'Blood tests','text':'Blood tests are used to diagnose diabetes.',
                 'url':'https://www.niddk.nih.gov/health-information/diabetes/overview/tests-diagnosis',
                 'graph_paths':[],'backend':'local'}]


def test_local_evidence_is_used_without_pretending_gemini_ran():
    report=AssessmentService(Predictor(),Knowledge()).assess(PROFILE,'Cần xét nghiệm nào?')
    assert report['status']=='partial'
    assert report['prediction']['model_score']==.6
    assert report['evidence'][0]['chunk_id']=='niddk:1'
    assert report['claims'][0]['citation_ids']==['niddk:1']
    assert report['claims'][0]['statement'] in report['evidence'][0]['text']
    assert any(t['agent']=='KnowledgeAgent' and t['status']=='ready' for t in report['trace'])


def test_retrieval_failure_preserves_frozen_prediction():
    class Broken(Knowledge):
        def search(self,*a,**kw):raise RuntimeError('private debug detail')
    report=AssessmentService(Predictor(),Broken()).assess(PROFILE,'Cần xét nghiệm nào?')
    assert report['prediction']['flagged'] is True
    assert report['status']=='partial' and report['evidence']==[]
    assert 'private debug detail' not in str(report)


def test_qa_returns_real_source_excerpts_in_degraded_mode():
    answer=AssessmentService(Predictor(),Knowledge()).answer('Cần xét nghiệm nào?')
    assert answer['status']=='partial'
    assert answer['evidence'][0]['source_id']=='niddk'
    assert answer['claims'][0]['citation_ids']==['niddk:1']
