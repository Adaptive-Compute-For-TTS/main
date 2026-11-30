"""Coverage-aware reporting must expose missing decision diversity and labels."""
from pathlib import Path

import numpy as np
import pytest

from experiments.selector_deliverables import summarize_decisions, target_audit
from training.predictor_bundle import choose_nfe
from training.targets import read_observations, build_targets


def test_real_reviewed_targets_do_not_teach_when_to_raise_budget():
    source = Path(__file__).resolve().parents[1] / 'datasets/patch_pilot_v1/initial_handoff/observations.training_v2.jsonl'
    examples = [e for e in build_targets(read_observations(source)) if any(e.mask)]
    report = target_audit(examples)
    assert report['minimum_observed_passing_nfe_counts'] == {'4': 9}
    assert report['contexts_where_4_fails_and_higher_budget_passes'] == 0
    assert report['contexts_with_any_reviewed_failure'] == 1


def test_unknown_quality_produces_bounds_instead_of_fake_passes():
    base = {'nfe': 4, 'seen_in_training': False, 'seen_family_in_training': False,
            'fixed_32_quality_pass': None, 'reference_emitted_nfe': 512,
            'selected_emitted_nfe': 484, 'reference_screen_usable': False}
    report = summarize_decisions([{**base, 'quality_pass': True}, {**base, 'quality_pass': None}])
    assert report['known_pass'] == 1 and report['unknown'] == 1
    assert report['possible_full_cohort_failure_rate_bounds'] == [0., .5]
    assert report['bounds_are_not_confidence_intervals']
    assert report['mean_tts_naturalness_delta_candidate_minus_reference'] is None
    assert report['isolated_intervention_nfe_saved_fraction'] == pytest.approx(28 / 512)


def test_threshold_sensitivity_respects_budget_order_for_random_nonmonotone_scores():
    rng = np.random.default_rng(42)
    for _ in range(200):
        scores = {str(b): float(p) for b, p in zip((4, 6, 8, 16, 20, 32), rng.random(6))}
        budgets = [choose_nfe(scores, (4, 8, 16, 32), threshold=float(t), experimental=True)['nfe']
                   for t in np.linspace(.01, 1., 21)]
        assert budgets == sorted(budgets)
        assert set(budgets) <= {4, 8, 16, 32}  # no untrained 6/20 head
