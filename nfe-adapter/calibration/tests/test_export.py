import json

import numpy as np
import pytest

from nfe_calibration.calibrators import fit_budget_calibration
from nfe_calibration.export import ExportError, make_policy, validate_policy, write_json
from nfe_calibration.policy import choose


def test_patch_policy_selection_block():
    pol = make_policy("v", [4, 8], [0.5, 0.6], 8, lookahead=3)
    assert pol["selection"] == {"rule": "lookahead", "lookahead_patches": 3}
    assert make_policy("v", [4, 8], [0.5, 0.6], 8, lookahead=1)["selection"]["rule"] == "independent"


def test_make_policy_matches_predictor_schema(tmp_path):
    pol = make_policy("calib-v0", [4, 8, 16, 32], [0.5, 0.6, 0.7, 1.0], 32)
    assert list(pol) == ["policy_version", "budgets", "thresholds", "fallback_nfe", "max_text_chars"]
    write_json(tmp_path / "policy.json", pol)
    assert json.loads((tmp_path / "policy.json").read_text()) == pol


@pytest.mark.parametrize("kw, match", [
    (dict(budgets=[8, 4]), "ascending"),
    (dict(budgets=[4, 4]), "ascending"),
    (dict(thresholds=[0.0, 0.5, 0.5, 0.5]), "threshold"),
    (dict(thresholds=[0.5, 0.5, 0.5]), "threshold"),
    (dict(fallback_nfe=10), "fallback"),
    (dict(max_text_chars=0), "max_text_chars"),
    (dict(selection={"rule": "greedy", "lookahead_patches": 2}), "selection.rule"),
    (dict(selection={"rule": "lookahead", "lookahead_patches": 0}), "lookahead_patches"),
    (dict(selection={"rule": "independent", "lookahead_patches": 3}), "independent"),
])
def test_validate_policy_rejects(kw, match):
    pol = {"policy_version": "v", "budgets": [4, 8, 16, 32], "thresholds": [0.5, 0.5, 0.5, 0.5],
           "fallback_nfe": 32, "max_text_chars": 1000}
    pol.update(kw)
    with pytest.raises(ExportError, match=match):
        validate_policy(pol)


@pytest.mark.parametrize("method", ["identity", "temperature", "platt", "isotonic"])
def test_raw_space_policy_equals_calibrated_policy(preds, method):
    """The exported raw thresholds make the same decisions as tau on calibrated probabilities."""
    cal = fit_budget_calibration(method, "per_budget", preds.budgets, preds.p, preds.y)
    q = cal.transform(preds.p)
    for tau in (0.5, 0.8, 0.9, 0.97):
        a = choose(q, [tau] * len(preds.budgets), preds.budgets, 32)[0]
        b = choose(preds.p, cal.raw_thresholds(tau), preds.budgets, 32)[0]
        np.testing.assert_array_equal(a, b)


def test_policy_loads_in_predictor_package(preds):
    """Cross-check with nfe-adapter/predictor when it is installed (branch nfe-predictor-inference)."""
    policy_mod = pytest.importorskip("nfe_predictor.policy")
    cal = fit_budget_calibration("platt", "per_budget", preds.budgets, preds.p, preds.y)
    pol = make_policy("calib-test", preds.budgets, cal.raw_thresholds(0.9), 32, lookahead=3)  # extra block ignored
    theirs = policy_mod.Policy(policy_version=pol["policy_version"], budgets=tuple(pol["budgets"]),
                               thresholds=tuple(pol["thresholds"]), fallback_nfe=pol["fallback_nfe"],
                               max_text_chars=pol["max_text_chars"])
    ours = choose(preds.p, pol["thresholds"], pol["budgets"], 32)[0]
    for i in range(len(preds.keys)):
        assert theirs.choose(preds.p[i].tolist())[0] == ours[i]
