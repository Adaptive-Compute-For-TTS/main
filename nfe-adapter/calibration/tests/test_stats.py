import math

import pytest

from nfe_calibration.stats import _binom_cdf, clopper_pearson_upper, prompts_needed


def test_zero_events_closed_form():
    assert clopper_pearson_upper(0, 36) == pytest.approx(1 - 0.05 ** (1 / 36))
    assert clopper_pearson_upper(0, 36) == pytest.approx(0.0799, abs=1e-4)


@pytest.mark.parametrize("k, n", [(1, 10), (3, 36), (5, 100), (9, 10)])
def test_bound_solves_the_tail_equation(k, n):
    ub = clopper_pearson_upper(k, n)
    assert k / n < ub < 1
    assert _binom_cdf(k, n, ub) == pytest.approx(0.05, abs=1e-9)


def test_known_value():
    # Exact one-sided 95% upper bound for 1 event in 10 trials (Beta(2, 9) 0.95 quantile): 0.3942
    assert clopper_pearson_upper(1, 10) == pytest.approx(0.3942, abs=1e-4)


def test_edges_and_errors():
    assert clopper_pearson_upper(10, 10) == 1.0
    with pytest.raises(ValueError):
        clopper_pearson_upper(3, 2)
    with pytest.raises(ValueError):
        clopper_pearson_upper(0, 0)


def test_prompts_needed():
    assert prompts_needed(0.02) == 149
    assert clopper_pearson_upper(0, 149) <= 0.02 < clopper_pearson_upper(0, 148)
    assert prompts_needed(0.05) == math.ceil(math.log(0.05) / math.log(0.95))
