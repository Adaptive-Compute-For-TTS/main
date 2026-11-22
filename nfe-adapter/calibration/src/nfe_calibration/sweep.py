"""Cross-fitted calibration, the threshold sweep with prompt-level bootstrap, and the recommendation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from nfe_calibration.calibrators import BudgetCalibration, fit_budget_calibration
from nfe_calibration.data import Predictions
from nfe_calibration.policy import DIT_COST, RTF_COST, choose, evaluate, label_at
from nfe_calibration.stats import clopper_pearson_upper

DEFAULT_GRID = tuple(np.round(np.concatenate([np.arange(0.50, 0.99, 0.01), [0.99, 0.995, 0.999]]), 4))


def group_folds(groups: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Fold index per row; every row of one prompt lands in the same fold."""
    uniq = np.array(sorted(set(groups.tolist())))
    if k < 2 or k > uniq.size:
        raise ValueError(f"need 2 <= folds <= number of prompts ({uniq.size}), got {k}")
    perm = np.random.default_rng(seed).permutation(uniq.size)
    fold_of = {uniq[i]: r % k for r, i in enumerate(perm)}
    return np.array([fold_of[g] for g in groups.tolist()], dtype=np.int64)


def crossfit(preds: Predictions, method: str, scope: str, k: int, seed: int) -> tuple[np.ndarray, BudgetCalibration]:
    """Out-of-fold calibrated probabilities (for honest scoring) and the calibration fitted on all rows
    (the one to export)."""
    folds = group_folds(preds.groups, k, seed)
    q = np.empty_like(preds.p)
    for f in range(k):
        test = folds == f
        cal = fit_budget_calibration(method, scope, preds.budgets, preds.p[~test], preds.y[~test])
        q[test] = cal.transform(preds.p[test])
    return q, fit_budget_calibration(method, scope, preds.budgets, preds.p, preds.y)


@dataclass(frozen=True)
class SweepResult:
    rows: list  # one dict per tau
    reference_failure_rate: float  # failure rate of running every utterance at the baseline NFE


def sweep(q: np.ndarray, preds: Predictions, fallback_nfe: int, baseline_nfe: int, grid=DEFAULT_GRID,
          n_boot: int = 2000, seed: int = 0) -> SweepResult:
    """Score the policy at every shared threshold tau, with 95% prompt-level bootstrap intervals.

    `baseline_nfe` is the fixed budget that runs today without a predictor. Savings and quality are both
    measured against it: `excess_failure` = policy failure rate - failure rate of running every
    utterance at `baseline_nfe`, on the same resample. It is the quality cost of adapting. (Measuring
    against the fallback instead would let a weak fallback look safe.)

    `new_failures` counts utterances that fail at the chosen budget but pass at the baseline: the harm
    of adapting, not offset by lucky fixes. `new_failure_ub` is an exact one-sided 95% Clopper-Pearson
    bound on the share of *prompts* with at least one new failure. Counting prompts, not clips, keeps
    the bound valid when one prompt has several seeds. Unlike the bootstrap, it is not 0 when no failure
    is seen: zero new failures in 36 prompts still only bounds the rate at 8.0%.
    """
    if baseline_nfe not in preds.budgets:
        raise ValueError(f"baseline NFE {baseline_nfe} is not one of the budgets {list(preds.budgets)}")
    y, budgets = preds.y, preds.budgets
    groups = preds.groups
    uniq, g_idx = np.unique(groups, return_inverse=True)
    G = uniq.size
    n_per_g = np.bincount(g_idx, minlength=G).astype(np.float64)
    ref_fail = 1.0 - label_at(y, budgets, np.full(len(groups), baseline_nfe))
    ref_fail_g = np.bincount(g_idx, weights=ref_fail, minlength=G)
    ref_pass = ref_fail == 0

    rng = np.random.default_rng(seed)
    counts = rng.multinomial(G, np.full(G, 1.0 / G), size=n_boot).astype(np.float64)  # (n_boot, G)
    n_boot_tot = counts @ n_per_g
    ref_rate_boot = (counts @ ref_fail_g) / n_boot_tot

    rows = []
    for tau in grid:
        tau = float(tau)
        chosen, fell = choose(q, [tau] * len(budgets), budgets, fallback_nfe)
        ev = evaluate(chosen, fell, y, budgets, baseline_nfe)
        fail = 1.0 - label_at(y, budgets, chosen)
        fail_g = np.bincount(g_idx, weights=fail, minlength=G)
        fail_boot = (counts @ fail_g) / n_boot_tot
        saved_g = np.bincount(g_idx, weights=DIT_COST(chosen), minlength=G)
        saved_boot = 1.0 - (counts @ saved_g) / (n_boot_tot * DIT_COST(baseline_nfe))
        excess_boot = fail_boot - ref_rate_boot
        new = (fail == 1) & ref_pass
        harmed = int(np.sum(np.bincount(g_idx, weights=new.astype(float), minlength=G) > 0))
        rows.append({
            "tau": tau,
            **ev,
            "failure_lo": float(np.quantile(fail_boot, 0.025)),
            "failure_hi": float(np.quantile(fail_boot, 0.975)),
            "excess_failure": float(ev["failure_rate"] - ref_fail.mean()),
            "excess_failure_hi": float(np.quantile(excess_boot, 0.95)),  # one-sided 95% bootstrap bound
            "new_failures": int(new.sum()),
            "new_failure_rate": float(new.mean()),
            "harmed_prompts": harmed,
            "new_failure_ub": float(clopper_pearson_upper(harmed, G)),
            "saved_nfe_lo": float(np.quantile(saved_boot, 0.025)),
            "saved_nfe_hi": float(np.quantile(saved_boot, 0.975)),
            "nfe_counts": {int(b): int(np.sum(chosen == b)) for b in budgets},
        })
    return SweepResult(rows, float(ref_fail.mean()))


def recommend(result: SweepResult, max_new_failure: float) -> Optional[dict]:
    """The threshold that saves the most compute while the exact one-sided 95% upper bound on new
    failures (`new_failure_ub`) stays at or below `max_new_failure`. Ties go to the higher (safer) tau.
    None if no tau qualifies."""
    ok = [r for r in result.rows if r["new_failure_ub"] <= max_new_failure]
    if not ok:
        return None
    return max(ok, key=lambda r: (round(r["saved_nfe"], 12), r["tau"]))


def pareto(rows: list) -> list:
    """Rows not dominated on (lower failure_rate, higher saved_nfe)."""
    out = []
    for r in rows:
        dominated = any(
            (o["failure_rate"] <= r["failure_rate"] and o["saved_nfe"] >= r["saved_nfe"])
            and (o["failure_rate"] < r["failure_rate"] or o["saved_nfe"] > r["saved_nfe"])
            for o in rows
        )
        if not dominated:
            out.append(r)
    return out


__all__ = ["DEFAULT_GRID", "group_folds", "crossfit", "SweepResult", "sweep", "recommend", "pareto",
           "RTF_COST", "DIT_COST"]
