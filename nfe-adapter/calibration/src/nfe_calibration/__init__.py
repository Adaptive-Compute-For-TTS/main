"""Calibration of the NFE predictor's confidence and its fallback thresholds.

    predictions CSV (raw p_pass + label per utterance x budget)
      -> cross-fitted calibrators (identity / temperature / Platt / isotonic; shared or per budget)
      -> sweep of (switch-aware schedule, threshold) with family-level bootstrap
      -> policy.json for nfe-adapter/predictor, plus calibration.json and report.md
"""

from nfe_calibration.calibrators import METHODS, SCOPES, fit_budget_calibration, fit_calibrator
from nfe_calibration.data import DataError, Predictions, load_predictions, write_predictions
from nfe_calibration.export import make_policy, validate_policy
from nfe_calibration.policy import (
    choose, evaluate, make_schedule, required_levels, running_max, schedule_dp, schedule_lookahead,
)
from nfe_calibration.runner import RunConfig, run
from nfe_calibration.sweep import crossfit, recommend, sweep

__all__ = [
    "METHODS", "SCOPES", "fit_budget_calibration", "fit_calibrator",
    "DataError", "Predictions", "load_predictions", "write_predictions",
    "make_policy", "validate_policy",
    "choose", "evaluate", "make_schedule", "required_levels", "running_max", "schedule_dp", "schedule_lookahead",
    "RunConfig", "run",
    "crossfit", "recommend", "sweep",
]
