"""Decision rules (schedules) and their offline evaluation, per patch.

**The per-patch requirement.** For one patch, the predictor's rule (nfe-adapter/predictor
`Policy.choose`) is: the smallest budget whose pass probability reaches its threshold, else the
fallback. Here that budget is the patch's *required level*. Every schedule below runs each patch at
its required level or higher.

**Why a schedule needs more than the per-patch rule.** On the optimized path, changing NFE between
patches is expensive: the DiT KV cache holds one K/V copy per ODE step, so a new NFE needs a new cache
and a prefill of the whole history at every step (about 8x a normal patch on an RTX 5060; see
gpu-executor/docs/design/mixed-nfe-kv-cache.md). A schedule that flips NFE every patch was slower than
fixed NFE 32. On the eager path, switching is free.

**Schedules.**
- `independent`: the required level for every patch. Many switches.
- `lookahead` (k): switch *down* only to a level that is safe for the next k patches, and when forced
  *up*, go to the level the next k patches need. With k = 1 this is `independent`. It is online: the
  patch-level model's inputs are the text and the patch index, so the predictor can score patches
  i..i+k-1 before patch i runs. Offline, the window stops at the last measured patch.
- `dp_reference`: the cheapest schedule that meets every requirement, by dynamic programming over the
  whole utterance. It needs the patch count in advance, which generation does not know (EOS), so it is
  a reference bound for the online rule, not a deployable rule.

**Cost**, in DiT steps: a patch at NFE b costs b, and a switch into NFE b costs `switch_factor * b`
(the prefill runs every ODE step of the new NFE). `switch_factor` = 0 models the eager path, about 8
the optimized path.

**Offline evaluation and its limit.** Each patch label is counterfactual: it was measured from a fixed
preceding state (the training side's controlled comparison), changing only that patch's NFE. So the
evaluation scores each patch's chosen budget on its own, and cannot see how earlier choices change
later audio.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from nfe_calibration.data import Predictions

DEFAULT_SWITCH_FACTOR = 8.0  # optimized path, RTX 5060 measurement (mixed-nfe-kv-cache.md)
RULES = ("independent", "lookahead", "dp_reference")


# --- per-patch requirement ----------------------------------------------------------------------

def required_levels(q: np.ndarray, thresholds, budgets, fallback_nfe: int) -> tuple[np.ndarray, np.ndarray]:
    """Per patch: (index of the required budget, used_fallback). Same rule as the predictor's Policy."""
    q = np.asarray(q, dtype=np.float64)
    t = np.asarray(thresholds, dtype=np.float64)
    budgets = list(int(b) for b in budgets)
    if q.ndim != 2 or q.shape[1] != len(budgets) or t.shape != (len(budgets),):
        raise ValueError(f"q must be (n, {len(budgets)}) and thresholds ({len(budgets)},)")
    if fallback_nfe not in budgets:
        raise ValueError(f"fallback_nfe {fallback_nfe} is not one of the budgets {budgets}")
    ok = q >= t[None, :]
    any_ok = ok.any(axis=1)
    return np.where(any_ok, np.argmax(ok, axis=1), budgets.index(fallback_nfe)), ~any_ok


def choose(q: np.ndarray, thresholds, budgets, fallback_nfe: int) -> tuple[np.ndarray, np.ndarray]:
    """Per patch: (chosen NFE, used_fallback) with the independent rule."""
    idx, fell = required_levels(q, thresholds, budgets, fallback_nfe)
    return np.asarray(budgets, dtype=np.int64)[idx], fell


def running_max(q: np.ndarray) -> np.ndarray:
    """Make pass probabilities non-decreasing in NFE: q'[b] = max(q[b'] for b' <= b).

    With one shared threshold this never changes the required level: the first budget where q' reaches
    the threshold is the first budget where q does. It only changes reported probabilities.
    """
    return np.maximum.accumulate(np.asarray(q, dtype=np.float64), axis=1)


# --- schedules over one utterance (indices into budgets) ---------------------------------------

def schedule_lookahead(req: Sequence[int], k: int) -> np.ndarray:
    """Online switch-aware schedule. Every output level is >= its required level."""
    if k < 1:
        raise ValueError(f"lookahead must be >= 1, got {k}")
    req = np.asarray(req, dtype=np.int64)
    out = np.empty_like(req)
    cur = None
    for i in range(req.size):
        need = int(req[i:i + k].max())  # what the next k patches need
        if cur is None or cur < req[i] or need < cur:
            cur = need  # first patch, forced up, or safe to drop for k patches
        out[i] = cur
    return out


def schedule_dp(req: Sequence[int], budgets, switch_factor: float) -> np.ndarray:
    """Cheapest schedule with level[i] >= req[i], for cost sum(b) + switch_factor * sum(b at each switch)."""
    req = np.asarray(req, dtype=np.int64)
    b = np.asarray(budgets, dtype=np.float64)
    n, m = req.size, b.size
    if n == 0:
        return req.copy()
    inf = np.inf
    cost = np.full((n, m), inf)
    back = np.zeros((n, m), dtype=np.int64)
    cost[0, req[0]:] = b[req[0]:]
    for i in range(1, n):
        for j in range(req[i], m):
            stay = cost[i - 1, j]
            prev = cost[i - 1].copy()
            prev[j] = inf
            k = int(np.argmin(prev))
            switch = prev[k] + switch_factor * b[j]
            if stay <= switch:
                cost[i, j], back[i, j] = stay + b[j], j
            else:
                cost[i, j], back[i, j] = switch + b[j], k
    out = np.empty(n, dtype=np.int64)
    out[-1] = int(np.argmin(cost[-1]))
    for i in range(n - 1, 0, -1):
        out[i - 1] = back[i, out[i]]
    return out


def make_schedule(preds: Predictions, req: np.ndarray, rule: str, *, lookahead: int = 1,
                  switch_factor: float = DEFAULT_SWITCH_FACTOR) -> np.ndarray:
    """Chosen budget index for every patch, schedule applied per utterance."""
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; known: {list(RULES)}")
    out = np.empty_like(np.asarray(req, dtype=np.int64))
    for u in preds.utterances():
        if rule == "independent":
            out[u] = req[u]
        elif rule == "lookahead":
            out[u] = schedule_lookahead(req[u], lookahead)
        else:
            out[u] = schedule_dp(req[u], preds.budgets, switch_factor)
    return out


# --- cost and evaluation ------------------------------------------------------------------------

def schedule_cost(levels_nfe: Sequence[int], switch_factor: float) -> float:
    """DiT steps for one utterance: sum of NFEs, plus switch_factor * NFE at every switch."""
    x = np.asarray(levels_nfe, dtype=np.float64)
    if x.size == 0:
        return 0.0
    switches = np.flatnonzero(x[1:] != x[:-1]) + 1
    return float(x.sum() + switch_factor * x[switches].sum())


def evaluate(preds: Predictions, chosen_idx: np.ndarray, used_fallback: np.ndarray, baseline_nfe: int,
             switch_factor: float = DEFAULT_SWITCH_FACTOR) -> dict:
    """Score one schedule. Patches whose chosen label is unknown are left out of quality metrics
    (`coverage` says how many were scored); cost covers every patch.

    - failure_rate: scored patches that fail at their chosen budget
    - new_failures: patches that fail at the chosen budget but pass at the baseline (both known)
    - utterance_failure_rate: utterances with at least one scored failure
    - saved_eager / saved_optimized: 1 - cost / cost of every patch at the baseline NFE (no switches),
      with switch_factor 0 and `switch_factor`
    """
    budgets = list(preds.budgets)
    if baseline_nfe not in budgets:
        raise ValueError(f"baseline NFE {baseline_nfe} is not one of the budgets {budgets}")
    chosen_idx = np.asarray(chosen_idx, dtype=np.int64)
    rows = np.arange(chosen_idx.size)
    base = budgets.index(baseline_nfe)
    nfe = np.asarray(budgets)[chosen_idx]

    scored = preds.mask[rows, chosen_idx]
    fail = scored & (preds.y[rows, chosen_idx] == 0)
    paired = scored & preds.mask[:, base]
    new = paired & fail & (preds.y[:, base] == 1)

    utts = preds.utterances()
    switches = [int(np.sum(nfe[u][1:] != nfe[u][:-1])) for u in utts]
    cost0 = sum(schedule_cost(nfe[u], 0.0) for u in utts)
    costk = sum(schedule_cost(nfe[u], switch_factor) for u in utts)
    base_cost = float(baseline_nfe * chosen_idx.size)
    n_scored = int(scored.sum())
    return {
        "patches": int(chosen_idx.size),
        "utterances": len(utts),
        "coverage": float(scored.mean()),
        "failure_rate": float(fail.sum() / n_scored) if n_scored else None,
        "failures": int(fail.sum()),
        "new_failures": int(new.sum()),
        "new_failure_rate": float(new.sum() / paired.sum()) if paired.any() else None,
        "utterance_failure_rate": float(np.mean([fail[u].any() for u in utts])),
        "fallback_rate": float(np.mean(used_fallback)),
        "mean_nfe": float(nfe.mean()),
        "switches_per_utterance": float(np.mean(switches)),
        "saved_eager": float(1.0 - cost0 / base_cost),
        "saved_optimized": float(1.0 - costk / base_cost),
        "switch_factor": float(switch_factor),
    }


def oracle_levels(preds: Predictions, baseline_nfe: int) -> np.ndarray:
    """Smallest budget with a known pass per patch, else the baseline. The best a per-patch predictor
    could do on these labels (with no switch cost)."""
    ok = preds.mask & (preds.y == 1)
    any_ok = ok.any(axis=1)
    return np.where(any_ok, np.argmax(ok, axis=1), list(preds.budgets).index(baseline_nfe))


def label_at(y: np.ndarray, budgets, chosen_nfe: np.ndarray) -> np.ndarray:
    budgets = list(int(b) for b in budgets)
    idx = np.array([budgets.index(int(c)) for c in chosen_nfe], dtype=np.int64)
    return np.asarray(y)[np.arange(len(idx)), idx]
