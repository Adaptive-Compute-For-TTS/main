import numpy as np
import pytest

from nfe_calibration.policy import (
    DIT_COST, RTF_COST, choose, evaluate, fixed_choice, label_at, oracle_choice, running_max,
)

BUDGETS = (4, 8, 16, 32)


def test_choose_smallest_budget_reaching_threshold():
    q = np.array([[0.95, 0.99, 0.99, 0.99],   # 4 reaches 0.9
                  [0.50, 0.92, 0.99, 0.99],   # 8
                  [0.50, 0.60, 0.70, 0.80],   # none -> fallback
                  [0.10, 0.95, 0.20, 0.99]])  # 8 (non-monotone input)
    chosen, fell = choose(q, [0.9] * 4, BUDGETS, 32)
    assert chosen.tolist() == [4, 8, 32, 8]
    assert fell.tolist() == [False, False, True, False]


def test_choose_per_budget_thresholds_and_threshold_equality():
    q = np.array([[0.80, 0.90, 0.95, 1.0]])
    assert choose(q, [0.8, 0.9, 0.9, 0.9], BUDGETS, 32)[0].tolist() == [4]   # p >= t counts
    assert choose(q, [0.81, 0.95, 0.9, 0.9], BUDGETS, 16)[0].tolist() == [16]


def test_choose_rejects_bad_fallback():
    with pytest.raises(ValueError):
        choose(np.zeros((1, 4)), [0.9] * 4, BUDGETS, 10)


def test_running_max_never_changes_shared_threshold_decision():
    rng = np.random.default_rng(0)
    q = rng.random((500, 4))
    for tau in np.linspace(0.05, 0.99, 30):
        a = choose(q, [tau] * 4, BUDGETS, 32)[0]
        b = choose(running_max(q), [tau] * 4, BUDGETS, 32)[0]
        np.testing.assert_array_equal(a, b)
    assert np.all(np.diff(running_max(q), axis=1) >= 0)


def test_evaluate_counts_and_savings():
    y = np.array([[1, 1, 1, 1], [0, 1, 1, 1], [0, 0, 0, 0], [0, 0, 1, 1]])
    chosen = np.array([4, 4, 32, 16])
    ev = evaluate(chosen, np.array([False, False, True, False]), y, BUDGETS, baseline_nfe=32)
    assert ev["failure_rate"] == pytest.approx(0.5)  # row 1 fails at 4, row 2 fails everywhere
    assert ev["fallback_rate"] == pytest.approx(0.25)
    assert ev["mean_nfe"] == pytest.approx(14.0)
    assert ev["saved_nfe"] == pytest.approx(1 - 56 / 128)
    rtf = RTF_COST(chosen).sum() / RTF_COST(np.full(4, 32)).sum()
    assert ev["saved_rtf_eager"] == pytest.approx(1 - rtf)


def test_oracle_and_fixed():
    y = np.array([[0, 1, 1, 1], [0, 0, 0, 0], [1, 1, 1, 1]])
    chosen, fell = oracle_choice(y, BUDGETS, 32)
    assert chosen.tolist() == [8, 32, 4] and fell.tolist() == [False, True, False]
    assert label_at(y, BUDGETS, chosen).tolist() == [1, 0, 1]
    c, f = fixed_choice(3, 16)
    assert c.tolist() == [16, 16, 16] and not f.any()
    assert DIT_COST(16) == 16
