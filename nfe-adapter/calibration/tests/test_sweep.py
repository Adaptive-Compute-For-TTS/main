import numpy as np
import pytest

from nfe_calibration import metrics as M
from nfe_calibration.sweep import SweepResult, crossfit, group_folds, pareto, recommend, sweep


def test_group_folds_keep_families_together(patch_preds):
    folds = group_folds(patch_preds.groups, 5, seed=0)
    for g in set(patch_preds.groups.tolist()):
        assert len(set(folds[patch_preds.groups == g].tolist())) == 1
    assert set(folds.tolist()) == set(range(5))
    with pytest.raises(ValueError):
        group_folds(patch_preds.groups, 1, 0)


@pytest.mark.parametrize("fixture", ["preds", "patch_preds"])
def test_crossfit_improves_overconfident_model(fixture, request):
    preds = request.getfixturevalue(fixture)
    q, cal = crossfit(preds, "platt", "per_budget", k=5, seed=0)
    m = preds.mask
    assert q.shape == preds.p.shape
    assert M.brier(q[m], preds.y[m]) < M.brier(preds.p[m], preds.y[m])
    assert M.ece(q[m], preds.y[m]) < M.ece(preds.p[m], preds.y[m])


def test_sweep_patch_level_is_deterministic_and_consistent(patch_preds):
    q, _ = crossfit(patch_preds, "platt", "shared", k=5, seed=0)
    kw = dict(grid=(0.6, 0.8, 0.95), lookaheads=(1, 3), switch_factor=8.0, n_boot=300, seed=4)
    a = sweep(q, patch_preds, 32, 32, **kw)
    b = sweep(q, patch_preds, 32, 32, **kw)
    assert a.rows == b.rows
    assert {(r["rule"], r["lookahead"]) for r in a.rows} == {("independent", 1), ("lookahead", 3)}
    assert a.reference["saved_eager"] == pytest.approx(0.0) and a.reference["new_failures"] == 0
    for r in a.rows:
        assert r["failure_lo"] <= r["failure_rate"] <= r["failure_hi"]
        assert r["saved_optimized_lo"] <= r["saved_optimized"] <= r["saved_optimized_hi"]
        assert r["saved_optimized"] <= r["saved_eager"] + 1e-12  # switch cost only subtracts
        assert sum(r["nfe_counts"].values()) == len(patch_preds.keys)
    by = {(r["lookahead"], r["tau"]): r for r in a.rows}
    for tau in (0.6, 0.8, 0.95):
        # Lookahead never switches more, and never runs a patch below its requirement (so no extra cost-free savings).
        assert by[(3, tau)]["switches_per_utterance"] <= by[(1, tau)]["switches_per_utterance"]
        assert by[(3, tau)]["saved_eager"] <= by[(1, tau)]["saved_eager"] + 1e-12


def test_lookahead_beats_independent_with_high_switch_cost(patch_preds):
    q, _ = crossfit(patch_preds, "platt", "shared", k=5, seed=0)
    res = sweep(q, patch_preds, 32, 32, grid=(0.7,), lookaheads=(1, 4), switch_factor=8.0, n_boot=50)
    indep, look = res.rows
    assert look["saved_optimized"] > indep["saved_optimized"]


def test_request_level_sweeps_only_independent(preds):
    q, _ = crossfit(preds, "platt", "shared", k=5, seed=0)
    res = sweep(q, preds, 32, 32, grid=(0.9,), lookaheads=(1, 4), n_boot=50)
    assert [r["lookahead"] for r in res.rows] == [1]
    assert res.rows[0]["switches_per_utterance"] == 0
    assert res.rows[0]["saved_optimized"] == pytest.approx(res.rows[0]["saved_eager"])


def test_weak_fallback_is_not_safe(preds):
    """New failures are measured against the fixed baseline, so falling back to a weak budget counts."""
    q, _ = crossfit(preds, "platt", "shared", k=5, seed=0)
    res = sweep(q, preds, fallback_nfe=4, baseline_nfe=32, grid=(0.999,), n_boot=200, seed=0)
    row = res.rows[0]
    assert row["fallback_rate"] > 0.5
    assert row["new_failures"] > 0.1 * len(preds.keys)
    with pytest.raises(ValueError, match="baseline"):
        sweep(q, preds, fallback_nfe=4, baseline_nfe=10, grid=(0.9,), n_boot=10)


def _row(tau, fail, saved, ub, k=1):
    return {"tau": tau, "lookahead": k, "failure_rate": fail, "saved_optimized": saved, "saved_eager": saved,
            "new_failure_ub": ub}


def test_recommend_maximizes_savings_under_constraint():
    res = SweepResult([_row(0.6, 0.20, 0.7, 0.15), _row(0.8, 0.08, 0.5, 0.019), _row(0.9, 0.05, 0.5, 0.01),
                       _row(0.9, 0.05, 0.5, 0.01, k=3), _row(0.99, 0.04, 0.1, 0.0)], {}, 10)
    best = recommend(res, 0.02)
    assert (best["tau"], best["lookahead"]) == (0.9, 1)  # ties: safer tau, then smaller k
    assert recommend(res, 0.2)["tau"] == 0.6
    assert recommend(SweepResult([_row(0.9, 0.3, 0.5, 0.3)], {}, 10), 0.02) is None
    with pytest.raises(ValueError):
        recommend(res, 0.02, objective="speed")


def test_pareto():
    rows = [_row(0.6, 0.2, 0.7, 0), _row(0.7, 0.2, 0.6, 0), _row(0.8, 0.1, 0.5, 0), _row(0.9, 0.1, 0.5, 0)]
    assert [r["tau"] for r in pareto(rows)] == [0.6, 0.8, 0.9]


def test_patch_bound_is_floored_and_selectable(patch_preds):
    from nfe_calibration.stats import clopper_pearson_upper
    q, _ = crossfit(patch_preds, "platt", "shared", k=5, seed=0)
    res = sweep(q, patch_preds, 32, 32, grid=(0.5, 0.999), lookaheads=(1,), n_boot=200)
    floor = clopper_pearson_upper(0, patch_preds.n_groups)
    for r in res.rows:
        assert r["new_patch_ub"] >= floor - 1e-12
        assert r["new_patch_ub"] >= r["new_failure_rate"] - 1e-12
        assert r["new_patch_ub"] <= r["new_failure_ub"] + 1e-12 or r["new_failures"] == 0
    with pytest.raises(ValueError):
        recommend(res, 0.1, bound="utterance")


def test_recommend_needs_positive_savings_and_uses_chosen_bound():
    rows = [{**_row(0.9, 0.0, 0.0, 0.0), "new_patch_ub": 0.0},          # saves nothing
            {**_row(0.8, 0.1, -0.2, 0.0, k=3), "new_patch_ub": 0.0},    # costs more
            {**_row(0.7, 0.1, 0.3, 0.5), "new_patch_ub": 0.04}]         # fails family bar, passes patch bar
    res = SweepResult(rows, {}, 10)
    assert recommend(res, 0.05, bound="family") is None
    assert recommend(res, 0.05, bound="patch")["tau"] == 0.7
