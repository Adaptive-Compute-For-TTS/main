"""The decision rule and its offline evaluation.

The rule is the one in nfe-adapter/predictor (`Policy.choose`): run the smallest budget whose pass
probability reaches its threshold; if none does, run the fallback budget.

Offline, every utterance has a label at every budget, so a policy is scored exactly: look up the label
at the budget it chose.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Eager-path cost fit from quality-evals/speaker_sim/PHASE2_RESULTS.md (x-vector RTX 4090 sweep,
# R^2 0.97): RTF = 0.35 + 0.117 * NFE. The optimized path (torch.compile + KV cache) has a different
# fit, so treat RTF savings as eager-path numbers.
RTF_INTERCEPT = 0.35
RTF_SLOPE = 0.117


@dataclass(frozen=True)
class CostModel:
    """Cost of one utterance at a given NFE: intercept + slope * NFE."""

    intercept: float = 0.0
    slope: float = 1.0
    name: str = "nfe"

    def __call__(self, nfe) -> np.ndarray:
        return self.intercept + self.slope * np.asarray(nfe, dtype=np.float64)


DIT_COST = CostModel(0.0, 1.0, "nfe")  # DiT evaluations per patch, which scale with NFE
RTF_COST = CostModel(RTF_INTERCEPT, RTF_SLOPE, "rtf_eager")


def choose(q: np.ndarray, thresholds, budgets, fallback_nfe: int) -> tuple[np.ndarray, np.ndarray]:
    """Per utterance: (chosen NFE, used_fallback). `q` is (n, n_budgets)."""
    q = np.asarray(q, dtype=np.float64)
    t = np.asarray(thresholds, dtype=np.float64)
    budgets = np.asarray(budgets, dtype=np.int64)
    if q.ndim != 2 or q.shape[1] != budgets.size or t.shape != (budgets.size,):
        raise ValueError(f"q must be (n, {budgets.size}) and thresholds ({budgets.size},)")
    if fallback_nfe not in budgets:
        raise ValueError(f"fallback_nfe {fallback_nfe} is not one of the budgets {budgets.tolist()}")
    ok = q >= t[None, :]
    any_ok = ok.any(axis=1)
    first = np.argmax(ok, axis=1)
    chosen = np.where(any_ok, budgets[first], fallback_nfe)
    return chosen, ~any_ok


def running_max(q: np.ndarray) -> np.ndarray:
    """Make pass probabilities non-decreasing in NFE: q'[b] = max(q[b'] for b' <= b).

    With one shared threshold this never changes the decision: the first budget where q' reaches the
    threshold is the first budget where q does. It only changes reported probabilities.
    """
    return np.maximum.accumulate(np.asarray(q, dtype=np.float64), axis=1)


def label_at(y: np.ndarray, budgets, chosen: np.ndarray) -> np.ndarray:
    budgets = list(int(b) for b in budgets)
    idx = np.array([budgets.index(int(c)) for c in chosen], dtype=np.int64)
    return np.asarray(y)[np.arange(len(idx)), idx]


def evaluate(chosen: np.ndarray, used_fallback: np.ndarray, y: np.ndarray, budgets, baseline_nfe: int,
             costs=(DIT_COST, RTF_COST)) -> dict:
    """Score one policy's choices.

    - failure_rate: share of utterances whose chosen budget fails the quality label.
    - fallback_rate: share that used the fallback.
    - mean_nfe: average chosen NFE.
    - saved_<cost>: 1 - total cost / total cost of running every utterance at `baseline_nfe`.
    """
    chosen = np.asarray(chosen)
    passed = label_at(y, budgets, chosen)
    out = {
        "n": int(chosen.size),
        "failure_rate": float(1.0 - passed.mean()),
        "fallback_rate": float(np.mean(used_fallback)),
        "mean_nfe": float(chosen.mean()),
    }
    for c in costs:
        out[f"saved_{c.name}"] = float(1.0 - c(chosen).sum() / c(np.full(chosen.shape, baseline_nfe)).sum())
    return out


def fixed_choice(n: int, nfe: int) -> tuple[np.ndarray, np.ndarray]:
    return np.full(n, nfe, dtype=np.int64), np.zeros(n, dtype=bool)


def oracle_choice(y: np.ndarray, budgets, fallback_nfe: int) -> tuple[np.ndarray, np.ndarray]:
    """The smallest passing budget per utterance, else the fallback. The best any predictor can do."""
    budgets = np.asarray(budgets, dtype=np.int64)
    ok = np.asarray(y).astype(bool)
    any_ok = ok.any(axis=1)
    return np.where(any_ok, budgets[np.argmax(ok, axis=1)], fallback_nfe), ~any_ok
