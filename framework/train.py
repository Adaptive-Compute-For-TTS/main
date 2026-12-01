"""Train one experiment on one split. The model owns its training loop
(`fit`); this owns everything that must be identical across models."""

import time
from typing import TYPE_CHECKING

from data import Dataset, Split
from interface import Model

if TYPE_CHECKING:
    from ablations import Exp


def train(exp: "Exp", data: Dataset, split: Split, seed: int) -> tuple[Model, float]:
    """Build the model from the experiment, fit it, return (model, fit seconds)."""
    X = data.X(exp.features)
    y = data.labels
    model = exp.model(seed=seed, **exp.params)
    if not isinstance(model, Model):
        raise TypeError(f"{exp.model.__name__} does not implement interface.Model")
    t0 = time.perf_counter()
    model.fit(X.iloc[split.train], y.iloc[split.train], X.iloc[split.val], y.iloc[split.val])
    return model, time.perf_counter() - t0
