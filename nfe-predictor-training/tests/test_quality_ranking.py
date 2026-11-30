"""Descriptive quality ranking must not gain credit from unknown/self controls."""
import pytest

from quality_audit.summarize import ranking_auc


def test_ranking_excludes_unknowns_and_fixed_reference_self_comparisons():
    rows = [{'nfe': 4, 'quality_pass': True, 'diagnostics': {'error': .5}},
            {'nfe': 8, 'quality_pass': False, 'diagnostics': {'error': .4}},
            {'nfe': 32, 'quality_pass': True, 'diagnostics': {'error': 0}},
            {'nfe': 16, 'quality_pass': None, 'diagnostics': {'error': 100}}]
    result = ranking_auc(rows, 'error')
    assert result['posthoc_failure_ranking_auroc'] == 0
    assert result['known_noncontrol_observations'] == 2
    assert not result['independent_validation'] and not result['threshold_selected']


def test_ranking_ties_receive_half_credit_and_missing_pitch_is_not_zero():
    rows = [{'nfe': 4, 'quality_pass': True, 'diagnostics': {'pitch': 1.}},
            {'nfe': 8, 'quality_pass': False, 'diagnostics': {'pitch': 1.}},
            {'nfe': 16, 'quality_pass': True, 'diagnostics': {'pitch': None}}]
    result = ranking_auc(rows, 'pitch')
    assert result['posthoc_failure_ranking_auroc'] == pytest.approx(.5)
    assert result['known_noncontrol_observations'] == 2
    assert ranking_auc(rows[:1], 'pitch')['posthoc_failure_ranking_auroc'] is None
