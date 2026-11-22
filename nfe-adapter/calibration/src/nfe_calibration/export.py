"""Write the calibration result in the predictor bundle's format.

- `policy.json`: exactly the schema nfe-adapter/predictor reads (see its README). Thresholds are in the
  model's raw output space, so the predictor needs no calibration stage.
- `calibration.json`: the record behind it (method, parameters, calibrated-space tau, data and label
  versions, metrics). The predictor ignores it; it is for review and for reproducing the policy.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Union

POLICY_KEYS = ("policy_version", "budgets", "thresholds", "fallback_nfe", "max_text_chars")


class ExportError(ValueError):
    pass


def validate_policy(policy: dict) -> None:
    """The same checks nfe-adapter/predictor applies at load time (policy.py, bundle.py)."""
    missing = [k for k in POLICY_KEYS if k not in policy]
    if missing:
        raise ExportError(f"policy is missing {missing}")
    b = policy["budgets"]
    if not b or any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in b):
        raise ExportError(f"budgets must be positive ints, got {b!r}")
    if list(b) != sorted(set(b)):
        raise ExportError(f"budgets must be strictly ascending, got {b!r}")
    t = policy["thresholds"]
    if len(t) != len(b) or not all(isinstance(x, float) and 0 < x <= 1 for x in t):
        raise ExportError(f"need one float threshold in (0, 1] per budget, got {t!r}")
    if policy["fallback_nfe"] not in b:
        raise ExportError(f"fallback_nfe {policy['fallback_nfe']} is not one of the budgets {b!r}")
    if not isinstance(policy["max_text_chars"], int) or policy["max_text_chars"] < 1:
        raise ExportError("max_text_chars must be a positive int")


def make_policy(policy_version: str, budgets, raw_thresholds, fallback_nfe: int, max_text_chars: int = 1000) -> dict:
    policy = {
        "policy_version": str(policy_version),
        "budgets": [int(x) for x in budgets],
        "thresholds": [float(x) for x in raw_thresholds],
        "fallback_nfe": int(fallback_nfe),
        "max_text_chars": int(max_text_chars),
    }
    validate_policy(policy)
    return policy


def write_json(path: Union[str, Path], obj: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
