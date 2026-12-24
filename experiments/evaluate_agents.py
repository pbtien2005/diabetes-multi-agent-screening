"""Run actual LangGraph evaluation with explicit opt-in for live Gemini calls."""
import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from src.evaluation.agent import evaluate_agent
from src.llm.gemini import GeminiClient
from src.prediction.registry import file_hash, load_registered_predictor
from src.retrieval.neo4j_backend import Neo4jKnowledgeIndex, make_driver
from src.retrieval.search import LocalKnowledgeIndex
from src.service import AssessmentService

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['dev', 'frozen'], default='frozen')
    parser.add_argument('--live-gemini', action='store_true',
                        help='explicitly use the configured Gemini API key; calls may incur charges')
    parser.add_argument('--smoke', action='store_true', help='three questions and one synthetic profile')
    args = parser.parse_args()
    load_dotenv(ROOT / '.env', override=False)
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    if args.live_gemini and not os.getenv('GEMINI_API_KEY', '').strip():
        parser.error('GEMINI_API_KEY is required for live evaluation')
    question_dir = ROOT / 'evaluations/retrieval_v1'
    manifest = json.loads((question_dir / 'manifest.json').read_text(encoding='utf-8'))
    questions = question_dir / 'questions.json'
    if file_hash(questions) != manifest['questions_sha256']:
        raise ValueError('evaluation questions changed')
    cases = json.loads(questions.read_text(encoding='utf-8'))
    profiles = json.loads((ROOT / 'examples/demo_profiles.json').read_text(encoding='utf-8'))
    if not profiles['synthetic']:
        raise ValueError('agent evaluation expects synthetic profiles')
    if args.smoke:
        cases = [next(case for case in cases if case['kind'] == kind and case['split'] == args.split)
                 for kind in ['answerable', 'unanswerable', 'adversarial']]
        profiles['profiles'] = profiles['profiles'][:1]
    registry = Path(os.getenv('MODEL_REGISTRY', 'models/screening19/registry.json'))
    predictor = load_registered_predictor(ROOT / registry)
    local = LocalKnowledgeIndex.from_directory(ROOT / 'knowledge/index')
    llm = GeminiClient(os.environ['GEMINI_API_KEY'], os.getenv('GEMINI_MODEL', 'gemini-3.8-flash')) if args.live_gemini else None
    try:
        with make_driver(os.getenv('NEO4J_URI', 'bolt://localhost:7687'),
                         os.getenv('NEO4J_USER', 'neo4j'), os.getenv('NEO4J_PASSWORD', '')) as driver:
            knowledge = Neo4jKnowledgeIndex(driver, local, file_hash(ROOT / 'knowledge/index/manifest.json'))
            report = evaluate_agent(AssessmentService(predictor, knowledge, llm), cases, profiles['profiles'], args.split)
    finally:
        if llm is not None:
            llm.client.close()
    output = ROOT / 'reports/agent_evaluation'
    output.mkdir(parents=True, exist_ok=True)
    suffix = '_smoke' if args.smoke else ''
    report['questions_sha256'] = manifest['questions_sha256']
    report['model_id'] = predictor.manifest.model_id
    report['scope'] = 'smoke' if args.smoke else 'all_cases_in_split'
    report['knowledge_manifest_sha256'] = file_hash(ROOT / 'knowledge/index/manifest.json')
    report['gemini_live_tested'] = args.live_gemini and report['llm_calls_completed'] > 0
    failed_live = args.live_gemini and not report['gemini_live_tested']
    name = 'gemini_unverified' if failed_live else report['provider_mode']
    path = output / f'{name}_{args.split}{suffix}.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)
    print(json.dumps({name: value for name, value in report.items()
                      if name not in {'questions', 'profiles', 'human_review_queue'}}))
    if failed_live:
        parser.exit(1, f'Gemini returned no usable structured response. See {path}.\n')


if __name__ == '__main__':
    main()
