import numpy as np
import pytest

from nfe_calibration.data import Predictions

BUDGETS = (4, 8, 16, 32)


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def synthetic(n_prompts: int = 40, seeds=(1, 2), budgets=BUDGETS, rng_seed: int = 0, miscal: float = 2.5) -> Predictions:
    """Request level: one decision per utterance (patch_index 0).

    Hidden difficulty d: pass prob rises with the budget and falls with d. The 'model' sees d with noise
    and is overconfident (logits scaled by `miscal`), so calibration has something to fix.
    """
    rng = np.random.default_rng(rng_seed)
    keys, P, Y = [], [], []
    lb = np.log2(np.asarray(budgets, dtype=float))
    for i in range(n_prompts):
        d = rng.normal()
        for s in seeds:
            true_logit = 1.5 * (lb - lb[0]) - 1.2 * d + 0.3
            seen = true_logit + rng.normal(0, 0.5)
            P.append(_sigmoid(miscal * seen))
            Y.append((rng.random(len(budgets)) < _sigmoid(true_logit)).astype(int))
            keys.append((f"p{i:03d}", f"p{i:03d}", "", s, 0))
    return Predictions(tuple(keys), tuple(budgets), np.array(P), np.array(Y))


def synthetic_patches(n_families: int = 30, prompts_per_family: int = 2, patches=(6, 14), budgets=BUDGETS,
                      rng_seed: int = 0, miscal: float = 2.0, unknown_rate: float = 0.1) -> Predictions:
    """Patch level. Difficulty drifts smoothly along an utterance (AR(1)), so easy and hard runs exist.
    A share `unknown_rate` of labels is masked (not measured)."""
    rng = np.random.default_rng(rng_seed)
    keys, P, Y, Mk = [], [], [], []
    lb = np.log2(np.asarray(budgets, dtype=float))
    for f in range(n_families):
        for j in range(prompts_per_family):
            pid = f"f{f:02d}p{j}"
            n = int(rng.integers(patches[0], patches[1] + 1))
            d = rng.normal()
            for i in range(n):
                d = 0.8 * d + 0.6 * rng.normal()
                true_logit = 1.4 * (lb - lb[0]) - 1.5 * d + 0.5
                seen = true_logit + rng.normal(0, 0.6)
                P.append(_sigmoid(miscal * seen))
                y = (rng.random(len(budgets)) < _sigmoid(true_logit)).astype(int)
                m = rng.random(len(budgets)) >= unknown_rate
                Y.append(np.where(m, y, 0))
                Mk.append(m)
                keys.append((f"fam{f:02d}", pid, "spk0", 42, i))
    return Predictions(tuple(keys), tuple(budgets), np.array(P), np.array(Y), np.array(Mk))


@pytest.fixture
def preds():
    return synthetic()


@pytest.fixture
def patch_preds():
    return synthetic_patches()
