import pytest

from src.evaluation.human_review import review_template, score_review


REPORT = {'provider_mode': 'gemini_live', 'gemini_live_tested': True,
          'scope': 'all_cases_in_split', 'generated_llm_claims': 2,
          'human_review_queue': [{'case_id': 'a001', 'claims': [{}, {}]}]}


def test_undecided_claims_do_not_allow_a_partial_review_to_pass_target():
    review = review_template(REPORT, 'digest')
    review['adjudicator_id'] = 'test-reviewer'
    review['verdicts'][0].update(verdict='supported', reason='source contains the statement')
    partial = score_review(REPORT, review, 'digest')
    assert partial['faithfulness'] == 1.0
    assert partial['status'] == 'partial' and partial['meets_target_95_pct'] is None
    review['verdicts'][1].update(verdict='partially_supported', reason='qualifier omitted')
    complete = score_review(REPORT, review, 'digest')
    assert complete['faithfulness'] == .5
    assert complete['status'] == 'complete' and complete['meets_target_95_pct'] is False


def test_verdicts_cannot_be_reused_for_another_run_or_counted_twice():
    review = review_template(REPORT, 'digest')
    review['adjudicator_id'] = 'test-reviewer'
    with pytest.raises(ValueError, match='different live report'):
        score_review(REPORT, review, 'different')
    review['verdicts'].append(review['verdicts'][0])
    with pytest.raises(ValueError, match='duplicate claim'):
        score_review(REPORT, review, 'digest')
    with pytest.raises(ValueError, match='live Gemini'):
        review_template({**REPORT, 'provider_mode': 'offline_no_gemini'}, 'digest')
