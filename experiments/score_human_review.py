"""Prepare or score a human claim review for the frozen live Gemini run."""
import argparse
import json
from pathlib import Path

from src.evaluation.human_review import review_template, score_review
from src.prediction.registry import file_hash


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports/agent_evaluation'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['template', 'score'])
    args = parser.parse_args()
    source = REPORTS / 'gemini_live_frozen.json'
    review_path = REPORTS / 'human_review_frozen.json'
    if not source.exists():
        parser.error('first run the complete frozen evaluation with Gemini')
    report = json.loads(source.read_text(encoding='utf-8'))
    if report.get('scope') != 'all_cases_in_split' or report.get('split') != 'frozen':
        parser.error('the full frozen run is required')
    digest = file_hash(source)
    if args.action == 'template':
        template = review_template(report, digest)
        with review_path.open('x', encoding='utf-8') as handle:
            json.dump(template, handle, ensure_ascii=False, indent=2)
        print(review_path)
    else:
        review = json.loads(review_path.read_text(encoding='utf-8'))
        result = score_review(report, review, digest)
        output = REPORTS / 'human_review_metrics.json'
        temporary = output.with_suffix('.tmp')
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(output)
        print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
