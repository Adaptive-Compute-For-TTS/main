import numpy as np
import pytest

from nfe_calibration.calibrators import (
    ALWAYS, NEVER, CalibrationError, Constant, Isotonic, Platt, Temperature, fit_budget_calibration,
    fit_calibrator, make_calibrator,
)


def _brute_pav(x, y):
    """Reference isotonic fit: least squares over non-decreasing sequences, by repeated pooling."""
    order = np.argsort(x, kind="mergesort")
    vals = [[float(v)] for v in np.asarray(y, float)[order]]
    changed = True
    while changed:
        changed = False
        for i in range(len(vals) - 1):
            if np.mean(vals[i]) >= np.mean(vals[i + 1]):
                vals[i] = vals[i] + vals.pop(i + 1)
                changed = True
                break
    return [np.mean(v) for v in vals]


def test_isotonic_matches_reference():
    rng = np.random.default_rng(3)
    x = rng.random(60)
    y = (rng.random(60) < x).astype(int)
    cal = Isotonic().fit(x, y)
    assert cal.values == pytest.approx(_brute_pav(x, y))
    assert all(a < b for a, b in zip(cal.values, cal.values[1:]))  # strictly increasing blocks


def test_isotonic_merges_tied_scores():
    cal = Isotonic().fit(np.array([0.5, 0.5, 0.5, 0.9]), np.array([1, 0, 0, 1]))
    assert cal.transform(np.array([0.5]))[0] == pytest.approx(1 / 3)
    assert cal.transform(np.array([0.95]))[0] == pytest.approx(1.0)


@pytest.mark.parametrize("method", ["identity", "temperature", "platt", "isotonic"])
def test_raw_threshold_is_exact_inverse(method):
    """x >= raw_threshold(tau)  <=>  transform(x) >= tau, for interior raw scores."""
    rng = np.random.default_rng(7)
    s = rng.random(200) * 0.98 + 0.01
    y = (rng.random(200) < s ** 2).astype(int)
    cal = fit_calibrator(method, s, y)
    xs = rng.random(5000) * 0.98 + 0.01
    q = cal.transform(xs)
    for tau in [0.05, 0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.99, 1.0]:
        r = cal.raw_threshold(tau)
        assert 0 < r <= 1
        np.testing.assert_array_equal(xs >= r, q >= tau, err_msg=f"{method} tau={tau} r={r}")


def test_monotone():
    rng = np.random.default_rng(1)
    s = rng.random(100)
    y = (rng.random(100) < s).astype(int)
    xs = np.linspace(0, 1, 501)
    for m in ["temperature", "platt", "isotonic"]:
        q = fit_calibrator(m, s, y).transform(xs)
        assert np.all(np.diff(q) >= -1e-12), m


def test_platt_recovers_known_map():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, 20000)
    p_raw = 1 / (1 + np.exp(-z))
    y = (rng.random(z.size) < 1 / (1 + np.exp(-(0.5 * z - 0.4)))).astype(int)
    cal = Platt(l2=0.0).fit(p_raw, y)
    assert cal.a == pytest.approx(0.5, abs=0.05)
    assert cal.c == pytest.approx(-0.4, abs=0.06)


def test_temperature_recovers_known_T():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 3, 20000)
    y = (rng.random(z.size) < 1 / (1 + np.exp(-z / 2.0))).astype(int)
    cal = Temperature().fit(1 / (1 + np.exp(-z)), y)
    assert cal.T == pytest.approx(2.0, rel=0.08)


def test_platt_backwards_ranking_is_clamped():
    s = np.linspace(0.05, 0.95, 50)
    y = (s < 0.5).astype(int)  # higher raw score -> fails
    cal = Platt().fit(s, y)
    assert cal.a > 0 and cal.warning
    assert np.all(np.diff(cal.transform(np.linspace(0.01, 0.99, 50))) >= 0)


def test_one_class_labels_give_constant():
    cal = fit_calibrator("platt", np.array([0.2, 0.7, 0.9]), np.array([1, 1, 1]))
    assert isinstance(cal, Constant)
    assert cal.value == pytest.approx(4 / 5)
    assert cal.raw_threshold(0.7) == ALWAYS
    assert cal.raw_threshold(0.9) == NEVER


def test_bad_inputs():
    with pytest.raises(CalibrationError):
        fit_calibrator("platt", np.array([0.2, 1.5]), np.array([0, 1]))
    with pytest.raises(CalibrationError):
        fit_calibrator("platt", np.array([0.2, 0.5]), np.array([0, 2]))
    with pytest.raises(CalibrationError):
        make_calibrator("nope")
    with pytest.raises(CalibrationError):
        Isotonic().fit(np.array([0.1, 0.9]), np.array([0, 1])).raw_threshold(0.0)


def test_budget_calibration_scopes(preds):
    shared = fit_budget_calibration("platt", "shared", preds.budgets, preds.p, preds.y)
    per = fit_budget_calibration("platt", "per_budget", preds.budgets, preds.p, preds.y)
    assert len(set(map(id, shared.calibrators))) == 1
    assert len(set(map(id, per.calibrators))) == len(preds.budgets)
    assert set(per.params()) == {str(b) for b in preds.budgets}
    assert shared.transform(preds.p).shape == preds.p.shape
    with pytest.raises(CalibrationError):
        fit_budget_calibration("platt", "global", preds.budgets, preds.p, preds.y)


def test_fit_uses_known_labels_only(patch_preds):
    """Unknown cells (stored as 0) must not pull the fit toward failure."""
    m = patch_preds.mask
    with_mask = fit_budget_calibration("platt", "shared", patch_preds.budgets, patch_preds.p, patch_preds.y, m)
    ref = fit_calibrator("platt", patch_preds.p[m], patch_preds.y[m])
    assert with_mask.calibrators[0].params() == pytest.approx(ref.params())
    no_mask = fit_budget_calibration("platt", "shared", patch_preds.budgets, patch_preds.p, patch_preds.y)
    assert no_mask.calibrators[0].params()["c"] < with_mask.calibrators[0].params()["c"]


def test_budget_with_no_known_label_is_identity(patch_preds):
    m = patch_preds.mask.copy()
    m[:, 0] = False
    y = patch_preds.y * m
    cal = fit_budget_calibration("platt", "per_budget", patch_preds.budgets, patch_preds.p, y, m)
    assert cal.calibrators[0].name == "identity"
    with pytest.raises(CalibrationError, match="no known labels"):
        fit_budget_calibration("platt", "shared", patch_preds.budgets, patch_preds.p, y * 0, m & False)
