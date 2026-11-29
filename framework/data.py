"""Data: one Dataset shape, whatever the source.

The real data source is not decided yet (label protocol and collection are
still open), so `load` is a stub and `synthetic` stands in with the same
shape. When real data lands, only the loader changes.

    features  DataFrame, one row per patch, every candidate feature column
    labels    DataFrame, same rows, one column per NFE budget (ascending):
              1.0 pass, 0.0 fail, NaN unknown (never "fail")
    groups    Series, same rows: what must never straddle splits
              (prompt family), so patches of one family stay together
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# group name -> columns. An experiment picks groups; ablations drop them.
FEATURE_GROUPS: dict[str, list[str]] = {
    "text5": ["character_count", "word_count", "punctuation_count", "digit_count",
              "average_word_length"],
    "patch": ["patch_index"],
    "hidden": ["hidden_proxy"],       # synthetic stand-in for an llm_hidden summary
    "noise": ["noise_a", "noise_b"],  # synthetic controls: should never matter
}


@dataclass
class Dataset:
    name: str
    features: pd.DataFrame
    labels: pd.DataFrame
    groups: pd.Series
    synthetic: bool = False

    def __post_init__(self):
        n = len(self.features)
        if len(self.labels) != n or len(self.groups) != n:
            raise ValueError("features, labels and groups must have the same rows")
        if list(self.labels.columns) != sorted(self.labels.columns):
            raise ValueError("label columns must be NFE budgets in ascending order")
        values = self.labels.to_numpy(dtype=float)
        if not (np.isnan(values) | (values == 0) | (values == 1)).all():
            raise ValueError("labels must be 1.0 (pass), 0.0 (fail) or NaN (unknown)")
        # positional indexing everywhere: splits are arrays of row numbers
        self.features = self.features.reset_index(drop=True)
        self.labels = self.labels.reset_index(drop=True)
        self.groups = self.groups.reset_index(drop=True)

    @property
    def budgets(self) -> list[int]:
        return list(self.labels.columns)

    def X(self, groups: list[str]) -> pd.DataFrame:
        """Just the columns of these feature groups."""
        unknown = [g for g in groups if g not in FEATURE_GROUPS]
        if unknown:
            raise ValueError(f"unknown feature groups {unknown}, have {sorted(FEATURE_GROUPS)}")
        cols = [c for g in groups for c in FEATURE_GROUPS[g]]
        missing = [c for c in cols if c not in self.features.columns]
        if missing:
            raise ValueError(f"dataset {self.name!r} has no columns {missing}")
        return self.features[cols]


@dataclass(frozen=True)
class Split:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def split(ds: Dataset, seed: int, val_frac: float = 0.15, test_frac: float = 0.15) -> Split:
    """Grouped train/val/test. Same seed -> same split for every model."""
    idx = np.arange(len(ds.groups))
    outer = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    trainval, test = next(outer.split(idx, groups=ds.groups))
    inner = GroupShuffleSplit(n_splits=1, test_size=val_frac / (1 - test_frac), random_state=seed)
    train, val = next(inner.split(trainval, groups=ds.groups.iloc[trainval]))
    sp = Split(train=trainval[train], val=trainval[val], test=test)

    g = ds.groups.to_numpy()
    tr, va, te = set(g[sp.train]), set(g[sp.val]), set(g[sp.test])
    if tr & va or tr & te or va & te:
        raise AssertionError("a group landed in two splits")
    return sp


def load(path: str | Path) -> Dataset:
    raise NotImplementedError(
        "real data format not decided yet: build a Dataset with the shape in this module's docstring"
    )


def synthetic(n_families: int = 60, prompts_per_family: int = 3,
              budgets: tuple[int, ...] = (4, 8, 16, 32), unknown_frac: float = 0.05,
              seed: int = 0) -> Dataset:
    """Fake data with the real shape. Its numbers mean nothing.

    Each patch has a hidden difficulty from prompt-level text (text5 sees
    it), a per-patch part (only `hidden_proxy` sees it, noisily) and noise.
    It needs the cheapest budget above its difficulty. The noise_* columns
    carry no signal, so an ablation that says they matter means a bug.
    """
    rng = np.random.default_rng(seed)
    cuts = np.linspace(1.0, 2.6, len(budgets) - 1)  # difficulty -> needed budget index
    feats, labels, groups = [], [], []
    for fam in range(n_families):
        for _ in range(prompts_per_family):
            words = int(rng.integers(4, 40))
            punct = int(rng.poisson(words / 6))
            digits = int(rng.poisson(2)) * int(rng.integers(0, 2))
            avg_len = float(np.clip(rng.normal(4.7, 0.6), 2.5, 9))
            chars = int(words * (avg_len + 1)) + punct + digits
            prompt_hard = 0.02 * words + 0.25 * digits + 0.05 * punct

            n = int(words * 2.5) + int(rng.integers(1, 6))
            local = rng.gamma(2.0, 0.5, n)
            difficulty = 0.6 * prompt_hard + local + rng.normal(0, 0.3, n)
            needed = np.searchsorted(cuts, difficulty)
            y = (np.arange(len(budgets))[None, :] >= needed[:, None]).astype(float)
            flip = rng.random(y.shape) < 0.03
            y[flip] = 1 - y[flip]
            y[rng.random(y.shape) < unknown_frac] = np.nan

            feats.append(pd.DataFrame({
                "character_count": float(chars), "word_count": float(words),
                "punctuation_count": float(punct), "digit_count": float(digits),
                "average_word_length": avg_len,
                "patch_index": np.arange(n, dtype=float),
                "hidden_proxy": local + rng.normal(0, 0.3, n),
                "noise_a": rng.normal(0, 1, n), "noise_b": rng.normal(0, 1, n),
            }))
            labels.append(pd.DataFrame(y, columns=list(budgets)))
            groups.append(pd.Series([f"family{fam:03d}"] * n))
    return Dataset(
        name="synthetic",
        features=pd.concat(feats, ignore_index=True),
        labels=pd.concat(labels, ignore_index=True),
        groups=pd.concat(groups, ignore_index=True),
        synthetic=True,
    )
