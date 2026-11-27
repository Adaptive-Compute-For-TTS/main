"""Cross-fitted calibration, the (threshold x schedule) sweep with family-level bootstrap, and the pick."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from nfe_calibration.calibrators import BudgetCalibration, fit_budget_calibration
from nfe_calibration.data import Predictions
from nfe_calibration.policy import DEFAULT_SWITCH_FACTOR, evaluate, make_schedule, required_levels
from nfe_calibration.stats import clopper_pearson_upper

DEFAULT_GRID = tuple(np.round(np.concatenate([np.arange(0.50, 0.99, 0.01), [0.99, 0.995, 0.999]]), 4))
DEFAULT_LOOKAHEADS = (1, 2, 3, 4, 6, 8)  # lookahead 1 == the independent per-patch rule
OBJECTIVES = ("saved_optimized", "saved_eager")
BOUNDS = {"family": "new_failure_ub", "patch": "new_patch_ub"}


def group_folds(groups: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Fold index per row; every row of one group (prompt family) lands in the same fold."""
    uniq = np.array(sorted(set(groups.tolist())))
    if k < 2 or k > uniq.size:
        raise ValueError(f"need 2 <= folds <= number of groups ({uniq.size}), got {k}")
    perm = np.random.default_rng(seed).permutation(uniq.size)
    fold_of = {uniq[i]: r % k for r, i in enumerate(perm)}
    return np.array([fold_of[g] for g in groups.tolist()], dtype=np.int64)


def crossfit(preds: Predictions, method: str, scope: str, k: int, seed: int) -> tuple[np.ndarray, BudgetCalibration]:
    """Out-of-fold calibrated probabilities (for honest scoring) and the calibration fitted on all rows
    (the one to export). Fits use known labels only."""
    folds = group_folds(preds.groups, k, seed)
    q = np.empty_like(preds.p)
    for f in range(k):
        test = folds == f
        cal = fit_budget_calibration(method, scope, preds.budgets, preds.p[~test], preds.y[~test], preds.mask[~test])
        q[test] = cal.transform(preds.p[test])
    return q, fit_budget_calibration(method, scope, preds.budgets, preds.p, preds.y, preds.mask)


@dataclass(frozen=True)
class SweepResult:
    rows: list  # one dict per (rule, lookahead, tau)
    reference: dict  # every patch at the baseline NFE
    n_groups: int


def _boot_counts(n_groups: int, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), size=n_boot).astype(np.float64)


def group_index(preds: Predictions) -> np.ndarray:
    return np.unique(preds.groups, return_inverse=True)[1]


def score_schedule(preds: Predictions, chosen: np.ndarray, fell: np.ndarray, baseline_nfe: int,
                   switch_factor: float, g_idx: np.ndarray, counts: np.ndarray) -> dict:
    """evaluate() plus family-level bootstrap intervals and the exact bound on new failures."""
    G = counts.shape[1]
    ev = evaluate(preds, chosen, fell, baseline_nfe, switch_factor)
    budgets = list(preds.budgets)
    rows = np.arange(chosen.size)
    base = budgets.index(baseline_nfe)
    scored = preds.mask[rows, chosen]
    fail = scored & (preds.y[rows, chosen] == 0)
    new = scored & preds.mask[:, base] & fail & (preds.y[:, base] == 1)

    def per_group(v):
        return np.bincount(g_idx, weights=np.asarray(v, dtype=np.float64), minlength=G)

    nfe = np.asarray(budgets, dtype=np.float64)[chosen]
    switch_cost = np.zeros(chosen.size)  # charged to the patch that switches
    for u in preds.utterances():
        x = nfe[u]
        sw = np.flatnonzero(x[1:] != x[:-1]) + 1
        switch_cost[u[sw]] = switch_factor * x[sw]
    s_n, s_f = counts @ per_group(scored), counts @ per_group(fail)
    c_k = counts @ per_group(nfe + switch_cost)
    c_base = counts @ per_group(np.full(chosen.size, float(baseline_nfe)))
    with np.errstate(invalid="ignore", divide="ignore"):
        fail_boot = s_f / s_n
    saved_boot = 1.0 - c_k / c_base
    harmed = int(np.sum(per_group(new) > 0))
    ok = np.isfinite(fail_boot)
    paired = scored & preds.mask[:, base]
    with np.errstate(invalid="ignore", divide="ignore"):
        new_boot = (counts @ per_group(new)) / (counts @ per_group(paired))
    new_ok = np.isfinite(new_boot)
    zero_floor = clopper_pearson_upper(0, G)
    return {
        **ev,
        "failure_lo": float(np.quantile(fail_boot[ok], 0.025)) if ok.any() else None,
        "failure_hi": float(np.quantile(fail_boot[ok], 0.975)) if ok.any() else None,
        "saved_optimized_lo": float(np.quantile(saved_boot, 0.025)),
        "saved_optimized_hi": float(np.quantile(saved_boot, 0.975)),
        "harmed_groups": harmed,
        # Strict: share of families with any new failure (exact).
        "new_failure_ub": float(clopper_pearson_upper(harmed, G)),
        # Patch level: share of patches with a new failure. 95% family-bootstrap bound, never below the
        # exact zero-failure bound for G families (the effective sample size if patches in a family were
        # fully correlated), so it is not 0 on small data.
        "new_patch_ub": float(max(np.quantile(new_boot[new_ok], 0.95) if new_ok.any() else 1.0, zero_floor)),
        "nfe_counts": {int(b): int(np.sum(chosen == j)) for j, b in enumerate(budgets)},
    }


def sweep(q: np.ndarray, preds: Predictions, fallback_nfe: int, baseline_nfe: int, grid=DEFAULT_GRID,
          lookaheads: Sequence[int] = DEFAULT_LOOKAHEADS, switch_factor: float = DEFAULT_SWITCH_FACTOR,
          n_boot: int = 2000, seed: int = 0) -> SweepResult:
    """Score every (lookahead k, shared threshold tau) with 95% family-level bootstrap intervals.

    `new_failure_ub` is an exact one-sided 95% Clopper-Pearson bound on the share of prompt *families*
    with at least one new failure (fails at the chosen NFE, passes at the baseline NFE). Counting
    families keeps the bound valid when one family has many patches, seeds and speakers. Unlike the
    bootstrap, it is not 0 when no failure is seen: zero new failures in 36 families still only bounds
    the rate at 8.0%.
    """
    if baseline_nfe not in preds.budgets:
        raise ValueError(f"baseline NFE {baseline_nfe} is not one of the budgets {list(preds.budgets)}")
    if any(int(k) < 1 for k in lookaheads):
        raise ValueError("lookaheads must be >= 1")
    g_idx = group_index(preds)
    G = int(g_idx.max()) + 1
    counts = _boot_counts(G, n_boot, seed)
    base_idx = np.full(len(preds.keys), list(preds.budgets).index(baseline_nfe))
    reference = score_schedule(preds, base_idx, np.zeros(base_idx.size, bool), baseline_nfe, switch_factor,
                               g_idx, counts)
    lookaheads = sorted(set(int(k) for k in lookaheads))
    if not preds.is_patch_level:
        lookaheads = [1]  # one decision per utterance: nothing to switch
    rows = []
    for k in lookaheads:
        rule = "independent" if k == 1 else "lookahead"
        for tau in grid:
            tau = float(tau)
            req, fell = required_levels(q, [tau] * len(preds.budgets), preds.budgets, fallback_nfe)
            chosen = make_schedule(preds, req, rule, lookahead=k, switch_factor=switch_factor)
            rows.append({"rule": rule, "lookahead": k, "tau": tau,
                         **score_schedule(preds, chosen, fell, baseline_nfe, switch_factor, g_idx, counts)})
    return SweepResult(rows, reference, G)


def recommend(result: SweepResult, max_new_failure: float, objective: str = "saved_optimized",
              bound: str = "family") -> Optional[dict]:
    """The (k, tau) that saves the most under `objective` (and saves something: > 0), while the 95% bound
    on new failures stays at or below `max_new_failure`.

    bound "family": exact bound on the share of families with any new failure (strict; right for
    request-level data, where a family's patches are its utterances).
    bound "patch": bound on the share of patches with a new failure (see score_schedule).

    Ties go to the higher (safer) tau, then the smaller k. None if nothing qualifies."""
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}")
    if bound not in BOUNDS:
        raise ValueError(f"bound must be one of {list(BOUNDS)}")
    key = BOUNDS[bound]
    ok = [r for r in result.rows if r[key] <= max_new_failure and r[objective] > 1e-12]
    if not ok:
        return None
    return max(ok, key=lambda r: (round(r[objective], 12), r["tau"], -r["lookahead"]))


def pareto(rows: list, objective: str = "saved_optimized") -> list:
    """Rows not dominated on (lower failure_rate, higher objective)."""
    def fr(r):
        return 1.0 if r["failure_rate"] is None else r["failure_rate"]
    out = []
    for r in rows:
        dominated = any(
            fr(o) <= fr(r) and o[objective] >= r[objective] and (fr(o) < fr(r) or o[objective] > r[objective])
            for o in rows
        )
        if not dominated:
            out.append(r)
    return out
