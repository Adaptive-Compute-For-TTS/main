import pytest
from experiments.state_diagnostics import metrics


def test_quality_metrics_match_hand_counted_failures_and_ranks():
    result=metrics([{'quality_pass':y,'pass_probability':p} for y,p in
                    [(True,.9),(True,.2),(False,.8),(False,.1)]])
    assert result['brier']==pytest.approx(.325)
    assert result['failure_auroc']==.75
    assert result['failures_detected_at_0_5']==1
    assert result['failures_missed_at_0_5']==1
    assert result['passes_rejected_at_0_5']==1


def test_unknowns_cannot_be_counted_as_pass_and_single_class_auc_is_absent():
    with pytest.raises(ValueError):metrics([{'quality_pass':None,'pass_probability':.9}])
    with pytest.raises(ValueError):metrics([])
    assert metrics([{'quality_pass':True,'pass_probability':.8}])['failure_auroc'] is None
