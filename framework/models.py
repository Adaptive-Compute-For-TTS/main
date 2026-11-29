"""Baseline models. LGBMBaseline is the reference for implementing interface.Model."""

from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd


class PassRate:
    """Floor: each budget's training pass rate, the same for every patch.
    Ignores features. Any real model has to beat this."""

    def __init__(self, seed: int, **params):
        self.rate: np.ndarray | None = None

    def fit(self, X_train, y_train, X_val, y_val):
        self.rate = np.nanmean(y_train.to_numpy(dtype=float), axis=0)

    def predict_pass(self, X):
        return np.tile(self.rate, (len(X), 1))

    def save(self, path: Path):
        joblib.dump(self.rate, path / "model.joblib")

    @classmethod
    def load(cls, path: Path):
        model = cls(seed=0)
        model.rate = joblib.load(path / "model.joblib")
        return model


class LGBMBaseline:
    """One LightGBM classifier over (features, nfe) rows instead of one head
    per budget:

    - unknown labels are simply absent rows, so no mask is needed
    - P(pass) is constrained to rise with nfe, so a cheaper budget can never
      look safer than a more expensive one
    """

    DEFAULTS = {"n_estimators": 2000, "learning_rate": 0.05, "num_leaves": 31}

    def __init__(self, seed: int, early_stopping: int = 50, **params):
        self.seed = seed
        self.early_stopping = early_stopping
        self.params = {**self.DEFAULTS, **params}
        self.model: lgb.LGBMClassifier | None = None
        self.budgets: list[int] = []
        self.columns: list[str] = []

    @staticmethod
    def _long(X: pd.DataFrame, y: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """Wide (patch x budget) -> long: one row per observed (patch, budget)."""
        xs, ys = [], []
        for b in y.columns:
            seen = y[b].notna().to_numpy()
            xs.append(X[seen].assign(nfe=float(b)))
            ys.append(y[b].to_numpy()[seen])
        return pd.concat(xs, ignore_index=True), np.concatenate(ys).astype(int)

    def fit(self, X_train, y_train, X_val, y_val):
        self.budgets = list(y_train.columns)
        self.columns = list(X_train.columns)
        Xt, yt = self._long(X_train, y_train)
        Xv, yv = self._long(X_val, y_val)
        self.model = lgb.LGBMClassifier(
            random_state=self.seed, verbose=-1,
            monotone_constraints=[0] * len(self.columns) + [1],  # +1 on nfe
            **self.params,
        )
        self.model.fit(Xt, yt, eval_X=(Xv,), eval_y=(yv,),
                       callbacks=[lgb.early_stopping(self.early_stopping, verbose=False)])

    def predict_pass(self, X):
        X = X[self.columns]
        out = np.empty((len(X), len(self.budgets)))
        for j, b in enumerate(self.budgets):
            out[:, j] = self.model.predict_proba(X.assign(nfe=float(b)))[:, 1]
        return out

    def save(self, path: Path):
        joblib.dump({"model": self.model, "budgets": self.budgets, "columns": self.columns,
                     "seed": self.seed, "params": self.params}, path / "model.joblib")

    @classmethod
    def load(cls, path: Path):
        state = joblib.load(path / "model.joblib")
        model = cls(seed=state["seed"], **state["params"])
        model.model, model.budgets, model.columns = state["model"], state["budgets"], state["columns"]
        return model
