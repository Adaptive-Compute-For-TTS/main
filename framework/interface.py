"""The contract every predictor implements. Nothing else in the framework
needs to know what a model is inside.

Shapes
------
X : pd.DataFrame, one row per patch, one column per feature. The framework
    hands the model only the columns of the experiment's feature set, so
    ablations need no model changes.
y : pd.DataFrame, same rows as X, one column per candidate NFE budget in
    ascending order (e.g. [4, 8, 16, 32]). Values: 1.0 pass, 0.0 fail,
    NaN unknown. Unknown means "not measured", never "failed": skip it
    in the loss (it is the mask).

The model predicts P(pass) per budget. It does not pick a budget: the
threshold, the monotone clamp and the fallback live in evaluate.py, so
every model is compared under the same decision rule.
"""

from pathlib import Path
from typing import Protocol, Self, runtime_checkable

import numpy as np
import pandas as pd


@runtime_checkable
class Model(Protocol):
    def __init__(self, seed: int, **params) -> None:
        """`params` are whatever this model needs (architecture and training
        hyperparameters alike). They come straight from the experiment's
        `params`, so the framework never interprets them. Use `seed` for
        every source of randomness."""
        ...

    def fit(self, X_train: pd.DataFrame, y_train: pd.DataFrame,
            X_val: pd.DataFrame, y_val: pd.DataFrame) -> None:
        """Train. Use the val split only for early stopping or checkpoint
        selection, never as extra training data. Fit anything learned from
        data (normalization, PCA) on X_train only."""
        ...

    def predict_pass(self, X: pd.DataFrame) -> np.ndarray:
        """Shape (len(X), n_budgets): P(pass) per budget, columns in the
        same order as y_train.columns. Values in [0, 1]."""
        ...

    def save(self, path: Path) -> None:
        """Write everything needed to reload the model into directory `path`."""
        ...

    @classmethod
    def load(cls, path: Path) -> Self:
        ...
