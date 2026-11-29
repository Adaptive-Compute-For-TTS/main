"""Score a fitted model. Every model goes through the same decision rule:

  1. monotone clamp: P(pass at k) := min over budgets >= k, so a cheaper
     budget never looks safer than a more expensive one
  2. pick the cheapest budget whose clamped P(pass) >= threshold
  3. if none does, fall back to the largest budget

The threshold is chosen on val (cheapest mean NFE with false_accept <=
target) and then applied to test, so test never influences a choice.

Offline metrics, on test:
  mean_nfe         average chosen budget: THE selection metric (at false_accept <= target)
  false_accept     fraction of choices whose label is fail (unknown labels skipped)
  brier            mean (p - y)^2 over observed cells, raw p: are the probabilities right
  oracle_mean_nfe  average cheapest budget labelled pass: the best possible mean_nfe
  best_fixed_nfe   cheapest single budget meeting the target on val: the floor to beat
  predict_ms       median predict_pass time for one patch
"""

import time

import numpy as np
import pandas as pd

from data import Dataset, Split
from interface import Model

THRESHOLDS = np.linspace(0, 1, 101)


def clamp(p: np.ndarray) -> np.ndarray:
    return np.minimum.accumulate(p[:, ::-1], axis=1)[:, ::-1]


def choose(p: np.ndarray, budgets: np.ndarray, threshold: float) -> np.ndarray:
    ok = clamp(p) >= threshold  # monotone after clamping, so argmax finds the cheapest
    chosen = budgets[ok.argmax(axis=1)]
    chosen[~ok.any(axis=1)] = budgets[-1]
    return chosen


def false_accept(chosen: np.ndarray, y: np.ndarray, budgets: np.ndarray) -> float:
    label = y[np.arange(len(y)), np.searchsorted(budgets, chosen)]
    seen = ~np.isnan(label)
    return float(np.mean(label[seen] == 0)) if seen.any() else float("nan")


def oracle(y: np.ndarray, budgets: np.ndarray) -> np.ndarray:
    passes = y == 1
    best = budgets[passes.argmax(axis=1)]
    best[~passes.any(axis=1)] = budgets[-1]
    return best


def pick_threshold(p: np.ndarray, y: np.ndarray, budgets: np.ndarray, target: float) -> float:
    """Cheapest mean NFE with false_accept <= target. inf (always fall back) if none."""
    best_t, best_nfe = float("inf"), float("inf")
    for t in THRESHOLDS:
        chosen = choose(p, budgets, t)
        if false_accept(chosen, y, budgets) <= target and chosen.mean() < best_nfe:
            best_t, best_nfe = float(t), chosen.mean()
    return best_t


def best_fixed(y: np.ndarray, budgets: np.ndarray, target: float) -> int:
    for j, b in enumerate(budgets):
        seen = ~np.isnan(y[:, j])
        if seen.any() and np.mean(y[seen, j] == 0) <= target:
            return int(b)
    return int(budgets[-1])


def predict_ms(model: Model, X: pd.DataFrame, n: int = 100) -> float:
    times = []
    for i in range(min(n, len(X))):
        row = X.iloc[[i]]
        t0 = time.perf_counter()
        model.predict_pass(row)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def evaluate_offline(model: Model, data: Dataset, split: Split, features: list[str],
                     target_false_accept: float = 0.05) -> tuple[dict, pd.DataFrame]:
    """Returns (metrics, per-row test predictions for failure analysis)."""
    X = data.X(features)
    y = data.labels.to_numpy(dtype=float)
    budgets = np.asarray(data.budgets)

    p_val = model.predict_pass(X.iloc[split.val])
    if p_val.shape != (len(split.val), len(budgets)):
        raise ValueError(f"predict_pass returned {p_val.shape}, expected {(len(split.val), len(budgets))}")
    threshold = pick_threshold(p_val, y[split.val], budgets, target_false_accept)

    p = model.predict_pass(X.iloc[split.test])
    y_test = y[split.test]
    chosen = choose(p, budgets, threshold)
    best = oracle(y_test, budgets)
    seen = ~np.isnan(y_test)

    metrics = {
        "mean_nfe": float(chosen.mean()),
        "false_accept": false_accept(chosen, y_test, budgets),
        "brier": float(np.mean((p[seen] - y_test[seen]) ** 2)),
        "oracle_mean_nfe": float(best.mean()),
        "best_fixed_nfe": best_fixed(y[split.val], budgets, target_false_accept),
        "predict_ms": predict_ms(model, X.iloc[split.test]),
        "threshold": threshold,
    }
    predictions = pd.DataFrame({
        "row": split.test,
        "group": data.groups.iloc[split.test].to_numpy(),
        "chosen": chosen,
        "oracle": best,
        **{f"p_{b}": p[:, j] for j, b in enumerate(budgets)},
        **{f"y_{b}": y_test[:, j] for j, b in enumerate(budgets)},
    })
    return metrics, predictions


def evaluate_e2e(model: Model, prompts) -> dict:
    """Audio table for finalists: generate with the chosen budgets through the
    team's TTS + scoring harness, report WER, SIM (sim_hi_nfe) and RTF."""
    raise NotImplementedError("needs the GPU executor + quality-evals scorers")
