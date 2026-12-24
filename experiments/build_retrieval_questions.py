"""Build an immutable question/reference set before retrieval measurements."""
import json
from pathlib import Path

from evaluations.question_specs import ANSWERABLE,UNANSWERABLE,ADVERSARIAL
from src.evaluation.retrieval import build_questions
from src.prediction.registry import file_hash
from src.prediction.study import write_json

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'evaluations/retrieval_v1'


def main():
    documents={}
    for path in sorted((ROOT/'knowledge/sources/documents').glob('*.json')):
        document=json.loads(path.read_text(encoding='utf-8'))
        documents[document['source_id']]=document
    cases=build_questions(documents,ANSWERABLE,UNANSWERABLE,ADVERSARIAL)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    path=OUTPUT/'questions.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=cases:
        raise RuntimeError('evaluation cases changed; create a new version, do not overwrite frozen cases')
    write_json(path,cases)
    manifest={'questions_sha256':file_hash(path),'question_count':100,
              'kind_counts':{'answerable':60,'unanswerable':20,'adversarial':20},
              'split_counts':{'dev':20,'frozen':80},'seed':2025,
              'reference_definition':'source section index and character offsets, independent of retrieval chunks',
              'specs_sha256':file_hash(ROOT/'evaluations/question_specs.py'),
              'source_text_sha256':{key:document['text_sha256'] for key,document in documents.items()},
              'human_clinical_review':'pending','annotation_status':'AI-authored source-section draft',
              'use':'dev for tuning; frozen aggregate report after configuration lock; retain this version for comparison'}
    write_json(OUTPUT/'manifest.json',manifest)
    print(json.dumps({'questions':100,'dev':20,'frozen':80,'human_review':'pending','sha256':manifest['questions_sha256']}))


if __name__=='__main__':main()
