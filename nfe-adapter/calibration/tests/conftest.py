import numpy as np
import pytest

from nfe_calibration.data import Predictions

BUDGETS = (4, 8, 16, 32)


def synthetic(n_prompts: int = 40, seeds=(1, 2), budgets=BUDGETS, rng_seed: int = 0, miscal: float = 2.5) -> Predictions:
    """Utterances with a hidden difficulty d: pass prob at budget b rises with b and falls with d.

    The 'model' sees d with noise and is overconfident (logits scaled by `miscal`), so calibration has
    something to fix.
    """
    rng = np.random.default_rng(rng_seed)
    keys, P, Y = [], [], []
    lb = np.log2(np.asarray(budgets, dtype=float))
    for i in range(n_prompts):
        d = rng.normal()
        for s in seeds:
            true_logit = 1.5 * (lb - lb[0]) - 1.2 * d + 0.3
            true_p = 1 / (1 + np.exp(-true_logit))
            seen = true_logit + rng.normal(0, 0.5)
            P.append(1 / (1 + np.exp(-miscal * seen)))
            Y.append((rng.random(len(budgets)) < true_p).astype(int))
            keys.append((f"p{i:03d}", s))
    return Predictions(tuple(keys), tuple(budgets), np.array(P), np.array(Y))


@pytest.fixture
def preds():
    return synthetic()
