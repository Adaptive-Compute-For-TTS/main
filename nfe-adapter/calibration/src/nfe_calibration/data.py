"""Validation predictions: the input contract between the predictor's training side and calibration.

One CSV row per (utterance, budget):

    prompt_id,seed,nfe,p_pass,label
    p001,42,4,0.83,1
    p001,42,8,0.91,1
    ...

- `prompt_id`, `seed`: the utterance. Splits and bootstrap resampling group by `prompt_id`, so the same
  prompt never sits on both sides of a split.
- `nfe`: the budget. Every utterance must have exactly one row for every budget.
- `p_pass`: the model's raw (uncalibrated) probability that the utterance passes at this budget.
- `label`: 1 = pass, 0 = fail, from the agreed quality labels.

Other columns are ignored.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import numpy as np

REQUIRED_COLUMNS = ("prompt_id", "seed", "nfe", "p_pass", "label")


class DataError(ValueError):
    """The predictions file breaks the input contract."""


@dataclass(frozen=True)
class Predictions:
    """A complete utterance x budget grid of raw probabilities and labels."""

    keys: tuple[tuple[str, int], ...]  # (prompt_id, seed), one per row of p and y
    budgets: tuple[int, ...]  # ascending
    p: np.ndarray  # (n_utterances, n_budgets), raw pass probability
    y: np.ndarray  # (n_utterances, n_budgets), 1 = pass, 0 = fail

    def __post_init__(self) -> None:
        n, b = len(self.keys), len(self.budgets)
        if self.p.shape != (n, b) or self.y.shape != (n, b):
            raise DataError(f"p and y must be {(n, b)}, got {self.p.shape} and {self.y.shape}")
        if list(self.budgets) != sorted(set(self.budgets)):
            raise DataError(f"budgets must be strictly ascending, got {self.budgets}")

    @property
    def groups(self) -> np.ndarray:
        """The prompt ID of each utterance (the unit for splits and bootstrap)."""
        return np.array([k[0] for k in self.keys])

    @property
    def n_prompts(self) -> int:
        return len(set(self.groups.tolist()))

    def rows(self, idx: Union[np.ndarray, Sequence[int]]) -> "Predictions":
        idx = np.asarray(idx, dtype=int)
        return Predictions(tuple(self.keys[i] for i in idx), self.budgets, self.p[idx], self.y[idx])

    def with_budgets(self, budgets: Iterable[int]) -> "Predictions":
        budgets = tuple(sorted(set(int(x) for x in budgets)))
        missing = [x for x in budgets if x not in self.budgets]
        if missing:
            raise DataError(f"budgets {missing} are not in the data (have {list(self.budgets)})")
        cols = [self.budgets.index(x) for x in budgets]
        return Predictions(self.keys, budgets, self.p[:, cols], self.y[:, cols])


def _parse_int(value: str, column: str, line: int) -> int:
    try:
        f = float(value)
    except ValueError:
        raise DataError(f"line {line}: {column} {value!r} is not a number") from None
    if not f.is_integer():
        raise DataError(f"line {line}: {column} {value!r} is not an integer")
    return int(f)


def load_predictions(path: Union[str, Path], budgets: Optional[Iterable[int]] = None) -> Predictions:
    """Read and check a predictions CSV. With `budgets`, keep only those columns."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise DataError(f"{path.name} is missing columns {missing}")
        cells: dict[tuple[str, int], dict[int, tuple[float, int]]] = {}
        for line, row in enumerate(reader, start=2):
            key = (row["prompt_id"].strip(), _parse_int(row["seed"], "seed", line))
            if not key[0]:
                raise DataError(f"line {line}: empty prompt_id")
            nfe = _parse_int(row["nfe"], "nfe", line)
            try:
                p = float(row["p_pass"])
            except ValueError:
                raise DataError(f"line {line}: p_pass {row['p_pass']!r} is not a number") from None
            if not (np.isfinite(p) and 0.0 <= p <= 1.0):
                raise DataError(f"line {line}: p_pass {p} is outside [0, 1]")
            label = _parse_int(row["label"], "label", line)
            if label not in (0, 1):
                raise DataError(f"line {line}: label {label} must be 0 or 1")
            if nfe in cells.setdefault(key, {}):
                raise DataError(f"line {line}: duplicate row for {key} at NFE {nfe}")
            cells[key][nfe] = (p, label)

    if not cells:
        raise DataError(f"{path.name} has no rows")
    all_budgets = tuple(sorted({nfe for c in cells.values() for nfe in c}))
    for key, c in cells.items():
        if set(c) != set(all_budgets):
            gap = sorted(set(all_budgets) - set(c))
            raise DataError(f"{key} has no row for NFE {gap}: every utterance needs every budget")

    keys = tuple(sorted(cells))
    p = np.array([[cells[k][b][0] for b in all_budgets] for k in keys], dtype=np.float64)
    y = np.array([[cells[k][b][1] for b in all_budgets] for k in keys], dtype=np.int64)
    preds = Predictions(keys, all_budgets, p, y)
    return preds.with_budgets(budgets) if budgets is not None else preds


def write_predictions(path: Union[str, Path], preds: Predictions) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(REQUIRED_COLUMNS)
        for i, (prompt_id, seed) in enumerate(preds.keys):
            for j, nfe in enumerate(preds.budgets):
                w.writerow([prompt_id, seed, nfe, f"{preds.p[i, j]:.6f}", int(preds.y[i, j])])
