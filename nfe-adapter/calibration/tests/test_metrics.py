import numpy as np
import pytest

from nfe_calibration import metrics as M


def test_brier_and_log_loss_known_values():
    p, y = np.array([0.9, 0.2, 0.5]), np.array([1, 0, 1])
    assert M.brier(p, y) == pytest.approx((0.01 + 0.04 + 0.25) / 3)
    assert M.log_loss(p, y) == pytest.approx(-(np.log(0.9) + np.log(0.8) + np.log(0.5)) / 3)


def test_reliability_table_bins_and_edges():
    p = np.array([0.0, 0.05, 0.15, 1.0, 1.0])
    y = np.array([0, 1, 0, 1, 1])
    rows = M.reliability_table(p, y, n_bins=10)
    assert [r["n"] for r in rows] == [2, 1, 0, 0, 0, 0, 0, 0, 0, 2]
    assert rows[0]["pass_rate"] == 0.5 and rows[2]["mean_p"] is None


def test_ece_zero_when_calibrated_within_bins():
    p = np.array([0.25] * 4 + [0.75] * 4)
    y = np.array([1, 0, 0, 0, 1, 1, 1, 0])
    assert M.ece(p, y) == pytest.approx(0.0)


def test_ece_for_overconfidence():
    p = np.full(10, 0.95)
    y = np.array([1] * 5 + [0] * 5)
    assert M.ece(p, y) == pytest.approx(0.45)


def test_summary_keys():
    s = M.summary(np.array([0.2, 0.8]), np.array([0, 1]))
    assert set(s) == {"n", "pass_rate", "mean_p", "brier", "log_loss", "ece"}
