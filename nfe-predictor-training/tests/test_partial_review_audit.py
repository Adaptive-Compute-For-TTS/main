"""Cost accounting includes changed trajectory length and preserves unknowns."""
import numpy as np
import pytest

from experiments.partial_review_audit import cost_summary, signal_metrics


def test_actual_emitted_cost_can_increase_despite_lower_target_budget():
    rows = [{'nfe': 4, 'quality_pass': None,
             'reference_emitted_nfe': 32 * 16, 'candidate_emitted_nfe': 4 + 32 * 16},
            {'nfe': 4, 'quality_pass': False,
             'reference_emitted_nfe': 32 * 16, 'candidate_emitted_nfe': 4 + 32 * 15}]
    group = cost_summary(rows)['4']
    assert group['human_pass'] == 0 and group['human_fail'] == 1 and group['human_unknown'] == 1
    assert group['aggregate_emitted_nfe_saved_fraction'] == pytest.approx(24 / 1024)
    assert group['target_patch_budget_saved_fraction'] == .875
    assert rows[0]['quality_pass'] is None


def test_signal_metrics_measure_tail_and_clipping_without_claiming_quality():
    samples = np.r_[np.ones(160), np.zeros(160)].astype(np.float32)
    measured = signal_metrics(samples, 1000)
    assert measured['duration_s'] == .32
    assert measured['tail_160ms_rms'] == 0
    assert measured['clipped_fraction'] == .5
    assert 'quality_pass' not in measured
    with pytest.raises(ValueError, match='Finite'):
        signal_metrics(np.array([np.nan]), 1000)
