import json

from nfe_calibration.__main__ import main
from nfe_calibration.data import write_predictions
from nfe_calibration.export import validate_policy


def test_run_end_to_end(tmp_path, preds):
    pred_path = tmp_path / "preds.csv"
    write_predictions(pred_path, preds)
    out = tmp_path / "run"
    assert main(["run", "--predictions", str(pred_path), "--out", str(out), "--n-boot", "200",
                 "--folds", "4", "--max-new-failure", "0.5"]) == 0
    for f in ["policy.json", "calibration.json", "report.md", "summary.csv", "baselines.csv", "data_summary.json",
              "platt__per_budget/sweep.csv", "isotonic__shared/reliability.csv", "identity__shared/metrics.json"]:
        assert (out / f).is_file(), f
    assert not (out / "identity__per_budget").exists()
    pol = json.loads((out / "policy.json").read_text())
    validate_policy(pol)
    rec = json.loads((out / "calibration.json").read_text())
    assert rec["decision"] == "adaptive"
    assert rec["expected"]["new_failure_ub"] <= 0.5
    assert rec["raw_thresholds"] == pol["thresholds"]
    assert "## Selected policy" in (out / "report.md").read_text()


def test_impossible_target_gives_always_fallback(tmp_path, preds):
    pred_path = tmp_path / "preds.csv"
    write_predictions(pred_path, preds)
    out = tmp_path / "run"
    main(["run", "--predictions", str(pred_path), "--out", str(out), "--n-boot", "100", "--folds", "4",
          "--max-new-failure", "0.02", "--methods", "platt", "--scopes", "shared", "--fallback", "8"])
    pol = json.loads((out / "policy.json").read_text())
    rec = json.loads((out / "calibration.json").read_text())
    assert rec["decision"] == "always_fallback"
    assert pol["thresholds"] == [1.0] * len(pol["budgets"])
    assert pol["fallback_nfe"] == 32 and rec["fallback_nfe_requested"] == 8  # raised to the baseline
