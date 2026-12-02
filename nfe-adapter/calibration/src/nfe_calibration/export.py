"""Write the calibration result in the predictor bundle's format.

- `policy.json`: the schema nfe-adapter/predictor reads (see its README). Thresholds are in the model's
  raw output space, so the predictor needs no calibration stage. For patch-level policies it adds an
  optional `selection` block (the switch-aware schedule). The predictor's loader reads only the keys it
  knows, so today it ignores the block and applies the per-patch rule; using it needs a predictor change.
- `calibration.json`: the record behind it (method, parameters, calibrated-space tau, data and label
  versions, metrics). The predictor ignores it; it is for review and for reproducing the policy.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Union

POLICY_KEYS = ("policy_version", "budgets", "thresholds", "fallback_nfe", "max_text_chars")
SELECTION_RULES = ("independent", "lookahead")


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
    sel = policy.get("selection")
    if sel is not None:
        if not isinstance(sel, dict) or sel.get("rule") not in SELECTION_RULES:
            raise ExportError(f"selection.rule must be one of {SELECTION_RULES}, got {sel!r}")
        k = sel.get("lookahead_patches")
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ExportError(f"selection.lookahead_patches must be an int >= 1, got {k!r}")
        if sel["rule"] == "independent" and k != 1:
            raise ExportError("the independent rule has lookahead_patches 1")


def make_policy(policy_version: str, budgets, raw_thresholds, fallback_nfe: int, max_text_chars: int = 1000,
                lookahead: Optional[int] = None) -> dict:
    """`lookahead` None: request-level policy (no selection block). An int: patch-level policy with
    the switch-aware schedule (1 = the independent per-patch rule)."""
    policy = {
        "policy_version": str(policy_version),
        "budgets": [int(x) for x in budgets],
        "thresholds": [float(x) for x in raw_thresholds],
        "fallback_nfe": int(fallback_nfe),
        "max_text_chars": int(max_text_chars),
    }
    if lookahead is not None:
        policy["selection"] = {"rule": "independent" if int(lookahead) == 1 else "lookahead",
                               "lookahead_patches": int(lookahead)}
    validate_policy(policy)
    return policy


def write_json(path: Union[str, Path], obj: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
