import json

import pytest

from nfe_calibration.__main__ import main
from nfe_calibration.data import write_predictions
from nfe_calibration.export import validate_policy

COMMON = ["--n-boot", "100", "--folds", "4"]


def test_patch_level_end_to_end(tmp_path, patch_preds):
    pred_path = tmp_path / "preds.csv"
    write_predictions(pred_path, patch_preds)
    out = tmp_path / "run"
    assert main(["run", "--predictions", str(pred_path), "--out", str(out), *COMMON,
                 "--lookaheads", "1,3", "--max-new-failure", "0.5"]) == 0
    for f in ["policy.json", "calibration.json", "report.md", "summary.csv", "baselines.csv", "data_summary.json",
              "platt__per_budget/sweep.csv", "isotonic__shared/reliability.csv", "identity__shared/metrics.json"]:
        assert (out / f).is_file(), f
    pol = json.loads((out / "policy.json").read_text())
    validate_policy(pol)
    rec = json.loads((out / "calibration.json").read_text())
    assert rec["unit"] == "audio_patch" and rec["decision"] == "adaptive"
    assert pol["selection"] == {"rule": rec["rule"], "lookahead_patches": rec["lookahead_patches"]}
    assert rec["raw_thresholds"] == pol["thresholds"]
    base = (out / "baselines.csv").read_text()
    assert "oracle" in base and "dp_reference_tau_" in base
    report = (out / "report.md").read_text()
    assert "## Selected policy" in report and "counterfactual" in report
    data = json.loads((out / "data_summary.json").read_text())
    assert 0 < data["label_coverage_by_nfe"]["4"] < 1  # masked labels survive the round trip


def test_request_level_has_no_selection_block(tmp_path, preds):
    pred_path = tmp_path / "preds.csv"
    write_predictions(pred_path, preds)
    out = tmp_path / "run"
    main(["run", "--predictions", str(pred_path), "--out", str(out), *COMMON, "--max-new-failure", "0.5"])
    pol = json.loads((out / "policy.json").read_text())
    assert "selection" not in pol
    assert json.loads((out / "calibration.json").read_text())["unit"] == "request"


def test_impossible_target_gives_always_fallback(tmp_path, patch_preds):
    pred_path = tmp_path / "preds.csv"
    write_predictions(pred_path, patch_preds)
    out = tmp_path / "run"
    main(["run", "--predictions", str(pred_path), "--out", str(out), *COMMON, "--max-new-failure", "0.02",
          "--methods", "platt", "--scopes", "shared", "--fallback", "8"])
    pol = json.loads((out / "policy.json").read_text())
    rec = json.loads((out / "calibration.json").read_text())
    assert rec["decision"] == "always_fallback"
    assert pol["thresholds"] == [1.0] * len(pol["budgets"])
    assert pol["fallback_nfe"] == 32 and rec["fallback_nfe_requested"] == 8  # raised to the baseline
    assert pol["selection"]["lookahead_patches"] == 1


def test_bad_fallback(tmp_path, preds):
    pred_path = tmp_path / "preds.csv"
    write_predictions(pred_path, preds)
    with pytest.raises(ValueError, match="fallback"):
        main(["run", "--predictions", str(pred_path), "--out", str(tmp_path / "r"), *COMMON, "--fallback", "10"])
