import itertools

import numpy as np
import pytest

from nfe_calibration.data import Predictions
from nfe_calibration.policy import (
    choose, evaluate, label_at, make_schedule, oracle_levels, required_levels, running_max, schedule_cost,
    schedule_dp, schedule_lookahead,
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
    idx, _ = required_levels(q, [0.9] * 4, BUDGETS, 16)
    assert idx.tolist() == [0, 1, 2, 1]


def test_choose_rejects_bad_fallback():
    with pytest.raises(ValueError):
        choose(np.zeros((1, 4)), [0.9] * 4, BUDGETS, 10)


def test_running_max_never_changes_shared_threshold_decision():
    rng = np.random.default_rng(0)
    q = rng.random((500, 4))
    for tau in np.linspace(0.05, 0.99, 30):
        np.testing.assert_array_equal(choose(q, [tau] * 4, BUDGETS, 32)[0],
                                      choose(running_max(q), [tau] * 4, BUDGETS, 32)[0])
    assert np.all(np.diff(running_max(q), axis=1) >= 0)


# --- schedules ----------------------------------------------------------------------------------

def test_lookahead_one_is_independent():
    rng = np.random.default_rng(1)
    for _ in range(50):
        req = rng.integers(0, 4, size=rng.integers(1, 30))
        np.testing.assert_array_equal(schedule_lookahead(req, 1), req)


def test_lookahead_meets_requirement_and_limits_switches():
    rng = np.random.default_rng(2)
    for k in (2, 3, 5):
        for _ in range(100):
            req = rng.integers(0, 4, size=rng.integers(1, 40))
            out = schedule_lookahead(req, k)
            assert np.all(out >= req)
            assert np.sum(out[1:] != out[:-1]) <= np.sum(req[1:] != req[:-1])
            # After a drop, no rise for k patches: the new level covers what they need.
            for i in np.flatnonzero(out[1:] < out[:-1]) + 1:
                assert np.all(req[i:i + k] <= out[i])
                assert np.all(np.diff(out[i:i + k]) <= 0)


def test_lookahead_examples():
    # Never drops into a flip; at the end of the data the window is short, so it drops on the last patch.
    assert schedule_lookahead([3, 0, 3, 0, 3, 0], 2).tolist() == [3, 3, 3, 3, 3, 0]
    # Rises only when a patch needs it (no early rise).
    assert schedule_lookahead([3, 0, 0, 0, 0, 3], 2).tolist() == [3, 0, 0, 0, 0, 3]
    assert schedule_lookahead([0, 0, 2, 0, 0], 3).tolist() == [2, 2, 2, 0, 0]
    with pytest.raises(ValueError):
        schedule_lookahead([0], 0)


def _brute(req, budgets, sf):
    best = None
    for levels in itertools.product(range(len(budgets)), repeat=len(req)):
        if any(l < r for l, r in zip(levels, req)):
            continue
        c = schedule_cost([budgets[l] for l in levels], sf)
        if best is None or c < best - 1e-12:
            best = c
    return best


def test_dp_is_optimal_against_brute_force():
    rng = np.random.default_rng(3)
    for sf in (0.0, 1.0, 8.0):
        for _ in range(40):
            req = rng.integers(0, 4, size=rng.integers(1, 7))
            out = schedule_dp(req, BUDGETS, sf)
            assert np.all(out >= req)
            assert schedule_cost([BUDGETS[l] for l in out], sf) == pytest.approx(_brute(req, BUDGETS, sf))


def test_dp_without_switch_cost_is_independent():
    req = np.array([3, 0, 2, 0, 1])
    np.testing.assert_array_equal(schedule_dp(req, BUDGETS, 0.0), req)


def test_schedule_cost():
    assert schedule_cost([32, 32, 8, 8, 32], 0.0) == 112
    assert schedule_cost([32, 32, 8, 8, 32], 8.0) == 112 + 8 * 8 + 8 * 32
    assert schedule_cost([], 8.0) == 0.0


# --- evaluation ---------------------------------------------------------------------------------

def _two_utterances():
    keys = tuple(("f", "u1", "", 1, i) for i in range(3)) + (("g", "u2", "", 1, 0),)
    y = np.array([[0, 1, 1, 1], [1, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 1]])
    mask = np.ones_like(y, dtype=bool)
    mask[1, 0] = False
    y = np.where(mask, y, 0)
    return Predictions(keys, BUDGETS, np.full(y.shape, 0.5), y, mask)


def test_evaluate_counts_mask_and_switch_cost():
    preds = _two_utterances()
    chosen = np.array([0, 0, 2, 3])  # u1: 4, 4(unknown), 16 ; u2: 32
    ev = evaluate(preds, chosen, np.array([False, False, False, True]), baseline_nfe=32, switch_factor=8.0)
    assert ev["patches"] == 4 and ev["utterances"] == 2
    assert ev["coverage"] == pytest.approx(0.75)
    assert ev["failures"] == 1 and ev["failure_rate"] == pytest.approx(1 / 3)  # patch 0 fails at 4
    assert ev["new_failures"] == 1  # passes at 32
    assert ev["utterance_failure_rate"] == pytest.approx(0.5)
    assert ev["switches_per_utterance"] == pytest.approx(0.5)
    assert ev["saved_eager"] == pytest.approx(1 - (4 + 4 + 16 + 32) / 128)
    assert ev["saved_optimized"] == pytest.approx(1 - (4 + 4 + 16 + 8 * 16 + 32) / 128)


def test_make_schedule_runs_per_utterance():
    preds = _two_utterances()
    req = np.array([3, 0, 3, 0])
    assert make_schedule(preds, req, "lookahead", lookahead=2).tolist() == [3, 3, 3, 0]
    assert make_schedule(preds, req, "independent").tolist() == [3, 0, 3, 0]
    with pytest.raises(ValueError):
        make_schedule(preds, req, "greedy")


def test_oracle_uses_known_passes_only():
    preds = _two_utterances()
    assert oracle_levels(preds, 32).tolist() == [1, 1, 2, 3]  # patch 1: NFE 4 unknown, so 8


def test_label_at():
    y = np.array([[0, 1, 1, 1], [1, 1, 1, 1]])
    assert label_at(y, BUDGETS, np.array([4, 4])).tolist() == [0, 1]
