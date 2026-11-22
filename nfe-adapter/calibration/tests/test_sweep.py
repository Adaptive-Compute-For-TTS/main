import numpy as np
import pytest

from nfe_calibration import metrics as M
from nfe_calibration.sweep import SweepResult, crossfit, group_folds, pareto, recommend, sweep


def test_group_folds_keep_prompts_together(preds):
    folds = group_folds(preds.groups, 5, seed=0)
    for g in set(preds.groups.tolist()):
        assert len(set(folds[preds.groups == g].tolist())) == 1
    assert set(folds.tolist()) == set(range(5))
    with pytest.raises(ValueError):
        group_folds(preds.groups, 1, 0)


def test_crossfit_improves_overconfident_model(preds):
    q, cal = crossfit(preds, "platt", "per_budget", k=5, seed=0)
    assert q.shape == preds.p.shape
    assert M.brier(q, preds.y) < M.brier(preds.p, preds.y)
    assert M.ece(q, preds.y) < M.ece(preds.p, preds.y)
    assert cal.scope == "per_budget"


def test_sweep_is_deterministic_and_bounded(preds):
    q, _ = crossfit(preds, "platt", "shared", k=5, seed=0)
    a = sweep(q, preds, 32, 32, grid=(0.6, 0.8, 0.95), n_boot=300, seed=4)
    b = sweep(q, preds, 32, 32, grid=(0.6, 0.8, 0.95), n_boot=300, seed=4)
    assert a.rows == b.rows
    for r in a.rows:
        assert r["failure_lo"] <= r["failure_rate"] <= r["failure_hi"]
        assert r["harmed_prompts"] <= r["new_failures"] and r["new_failure_ub"] >= r["new_failure_rate"]
        assert r["saved_nfe_lo"] <= r["saved_nfe"] <= r["saved_nfe_hi"]
        assert sum(r["nfe_counts"].values()) == len(preds.keys)
    # Higher tau -> more fallback, less saved.
    fb = [r["fallback_rate"] for r in a.rows]
    sv = [r["saved_nfe"] for r in a.rows]
    assert fb == sorted(fb) and sv == sorted(sv, reverse=True)


def test_weak_fallback_is_not_safe(preds):
    """Excess failure is measured against the fixed baseline, so falling back to a weak budget counts."""
    q, _ = crossfit(preds, "platt", "shared", k=5, seed=0)
    res = sweep(q, preds, fallback_nfe=4, baseline_nfe=32, grid=(0.999,), n_boot=200, seed=0)
    row = res.rows[0]
    assert row["fallback_rate"] > 0.5
    ref = 1 - preds.y[:, preds.budgets.index(32)].mean()
    assert res.reference_failure_rate == pytest.approx(ref)
    assert row["excess_failure"] == pytest.approx(row["failure_rate"] - ref)
    assert row["excess_failure"] > 0.1
    with pytest.raises(ValueError, match="baseline"):
        sweep(q, preds, fallback_nfe=4, baseline_nfe=10, grid=(0.9,), n_boot=10)


def _row(tau, fail, saved, hi):
    return {"tau": tau, "failure_rate": fail, "saved_nfe": saved, "new_failure_ub": hi}


def test_recommend_maximizes_savings_under_constraint():
    res = SweepResult([_row(0.6, 0.20, 0.7, 0.15), _row(0.8, 0.08, 0.5, 0.019), _row(0.9, 0.05, 0.5, 0.01),
                       _row(0.99, 0.04, 0.1, 0.0)], 0.04)
    assert recommend(res, 0.02)["tau"] == 0.9  # ties on savings go to the safer tau
    assert recommend(res, 0.2)["tau"] == 0.6
    assert recommend(SweepResult([_row(0.9, 0.3, 0.5, 0.3)], 0.0), 0.02) is None


def test_pareto():
    rows = [_row(0.6, 0.2, 0.7, 0), _row(0.7, 0.2, 0.6, 0), _row(0.8, 0.1, 0.5, 0), _row(0.9, 0.1, 0.5, 0)]
    taus = [r["tau"] for r in pareto(rows)]
    assert taus == [0.6, 0.8, 0.9]
