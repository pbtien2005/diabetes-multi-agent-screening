"""Score explicit human verdicts tied to one immutable live report."""
from collections import Counter


VERDICTS = {'supported', 'partially_supported', 'unsupported', 'unreviewable'}


def claim_keys(report):
    if report.get('provider_mode') != 'gemini_live' or not report.get('gemini_live_tested'):
        raise ValueError('review requires a live Gemini report')
    keys = {(case['case_id'], index) for case in report['human_review_queue']
            for index, _ in enumerate(case['claims'], 1)}
    if not keys or len(keys) != report['generated_llm_claims']:
        raise ValueError('generated claims and review queue do not match')
    return keys


def review_template(report, report_sha256):
    return {
        'source_report_sha256': report_sha256,
        'adjudicator_id': '',
        'verdicts': [{'case_id': case_id, 'claim_number': number, 'verdict': None, 'reason': ''}
                     for case_id, number in sorted(claim_keys(report))],
    }


def score_review(report, review, report_sha256):
    expected = claim_keys(report)
    if review.get('source_report_sha256') != report_sha256:
        raise ValueError('verdicts refer to a different live report')
    adjudicator = review.get('adjudicator_id', '')
    if not isinstance(adjudicator, str) or not adjudicator.strip():
        raise ValueError('adjudicator ID is required')
    counts = Counter()
    seen = set()
    for row in review['verdicts']:
        if type(row['claim_number']) is not int:
            raise ValueError('claim number must be an integer')
        key = (row['case_id'], row['claim_number'])
        if key not in expected or key in seen:
            raise ValueError('review contains an unknown or duplicate claim')
        seen.add(key)
        verdict = row['verdict']
        if verdict is None:
            continue
        if verdict not in VERDICTS or not isinstance(row['reason'], str) or not row['reason'].strip():
            raise ValueError('each scored claim requires a valid verdict and reason')
        counts[verdict] += 1
    scored = sum(counts.values()) - counts['unreviewable']
    pending = len(expected) - sum(counts.values())
    complete = scored == len(expected)
    fraction = counts['supported'] / scored if scored else None
    return {
        'status': 'complete' if complete else 'partial',
        'source_report_sha256': report_sha256,
        'adjudicator_id': adjudicator.strip(),
        'expected_claims': len(expected),
        'scored_claims': scored,
        'pending_claims': pending,
        'verdict_counts': {key: counts[key] for key in sorted(VERDICTS)},
        'faithfulness': fraction,
        'meets_target_95_pct': fraction >= .95 if complete else None,
        'evaluation_scope': report.get('scope'),
    }
