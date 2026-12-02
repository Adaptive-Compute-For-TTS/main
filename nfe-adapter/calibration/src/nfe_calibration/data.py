"""Validation predictions: the input contract between the predictor's training side and calibration.

One CSV row per (patch, budget). The training side writes it from the **validation** split, with the
model's raw (uncalibrated) output for every head:

    prompt_family_id,prompt_id,speaker_id,seed,patch_index,nfe,p_pass,label
    fam01,p001,spk0,42,0,4,0.83,1
    fam01,p001,spk0,42,0,8,0.91,1
    fam01,p001,spk0,42,1,4,0.40,

Required: `prompt_id`, `seed`, `nfe`, `p_pass`, `label`.
Optional: `prompt_family_id` (default: `prompt_id`), `speaker_id` (default: ""), `patch_index`
(default: 0, for request-level data where the whole utterance is one decision).

- A **patch** is (prompt_id, speaker_id, seed, patch_index). An **utterance** is the same without
  `patch_index`; its patches, in index order, form the sequence a schedule runs over.
- Every patch needs one row for every budget, because the model gives a probability for every head.
- `p_pass` in [0, 1]. `label` is 1 (pass), 0 (fail), or empty / `null` / `nan` (not measured).
  Unknown labels are masked: they never become a pass or a fail. This matches the training side's
  `PatchTarget.mask`.
- Splits and bootstrap resampling group by `prompt_family_id`, the training side's split unit, so one
  family never sits on both sides of a split.

Other columns are ignored.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import numpy as np

REQUIRED_COLUMNS = ("prompt_id", "seed", "nfe", "p_pass", "label")
OPTIONAL_COLUMNS = ("prompt_family_id", "speaker_id", "patch_index")
UNKNOWN_LABELS = ("", "null", "none", "nan", "na")

# (prompt_family_id, prompt_id, speaker_id, seed, patch_index)
PatchKey = tuple[str, str, str, int, int]


class DataError(ValueError):
    """The predictions file breaks the input contract."""


@dataclass(frozen=True)
class Predictions:
    """A complete patch x budget grid of raw probabilities, labels and the label mask."""

    keys: tuple[PatchKey, ...]  # one per row of p, y, mask; sorted by utterance, then patch_index
    budgets: tuple[int, ...]  # ascending
    p: np.ndarray  # (n_patches, n_budgets), raw pass probability
    y: np.ndarray  # (n_patches, n_budgets), 1 = pass, 0 = fail (0 also where unknown)
    mask: Optional[np.ndarray] = None  # (n_patches, n_budgets) bool, True = label known; None = all known

    def __post_init__(self) -> None:
        n, b = len(self.keys), len(self.budgets)
        if self.mask is None:
            object.__setattr__(self, "mask", np.ones((n, b), dtype=bool))
        if self.p.shape != (n, b) or self.y.shape != (n, b) or self.mask.shape != (n, b):
            raise DataError(f"p, y and mask must be {(n, b)}, got {self.p.shape}, {self.y.shape}, {self.mask.shape}")
        if list(self.budgets) != sorted(set(self.budgets)):
            raise DataError(f"budgets must be strictly ascending, got {self.budgets}")
        if np.any(self.y[~self.mask] != 0):
            raise DataError("unknown labels must be stored as 0 in y")

    # --- grouping -------------------------------------------------------------------------------

    @property
    def groups(self) -> np.ndarray:
        """Prompt family of each patch: the unit for splits and bootstrap."""
        return np.array([k[0] for k in self.keys])

    @property
    def n_groups(self) -> int:
        return len(set(self.groups.tolist()))

    @property
    def n_prompts(self) -> int:  # kept for request-level callers
        return len({k[1] for k in self.keys})

    @property
    def patch_index(self) -> np.ndarray:
        return np.array([k[4] for k in self.keys], dtype=np.int64)

    def utterances(self) -> list[np.ndarray]:
        """Row indices of each utterance, in patch order (keys are sorted that way)."""
        out, start = [], 0
        for i in range(1, len(self.keys) + 1):
            if i == len(self.keys) or self.keys[i][:4] != self.keys[start][:4]:
                out.append(np.arange(start, i))
                start = i
        return out

    @property
    def is_patch_level(self) -> bool:
        return any(len(u) > 1 for u in self.utterances()) or bool(np.any(self.patch_index != 0))

    @property
    def fully_labeled(self) -> np.ndarray:
        """Patches with a known label at every budget."""
        return self.mask.all(axis=1)

    # --- slicing --------------------------------------------------------------------------------

    def rows(self, idx: Union[np.ndarray, Sequence[int]]) -> "Predictions":
        idx = np.asarray(idx, dtype=int)
        return Predictions(tuple(self.keys[i] for i in idx), self.budgets, self.p[idx], self.y[idx], self.mask[idx])

    def with_budgets(self, budgets: Iterable[int]) -> "Predictions":
        budgets = tuple(sorted(set(int(x) for x in budgets)))
        missing = [x for x in budgets if x not in self.budgets]
        if missing:
            raise DataError(f"budgets {missing} are not in the data (have {list(self.budgets)})")
        cols = [self.budgets.index(x) for x in budgets]
        return Predictions(self.keys, budgets, self.p[:, cols], self.y[:, cols], self.mask[:, cols])


def _parse_int(value: str, column: str, line: int) -> int:
    try:
        f = float(value)
    except (TypeError, ValueError):
        raise DataError(f"line {line}: {column} {value!r} is not a number") from None
    if not f.is_integer():
        raise DataError(f"line {line}: {column} {value!r} is not an integer")
    return int(f)


def _parse_label(value: Optional[str], line: int) -> Optional[int]:
    v = (value or "").strip().lower()
    if v in UNKNOWN_LABELS:
        return None
    if v in ("true", "pass"):
        return 1
    if v in ("false", "fail"):
        return 0
    label = _parse_int(v, "label", line)
    if label not in (0, 1):
        raise DataError(f"line {line}: label {label} must be 0, 1 or empty (unknown)")
    return label


def load_predictions(path: Union[str, Path], budgets: Optional[Iterable[int]] = None) -> Predictions:
    """Read and check a predictions CSV. With `budgets`, keep only those columns."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        missing = [c for c in REQUIRED_COLUMNS if c not in cols]
        if missing:
            raise DataError(f"{path.name} is missing columns {missing}")
        cells: dict[PatchKey, dict[int, tuple[float, Optional[int]]]] = {}
        family_of: dict[str, str] = {}
        for line, row in enumerate(reader, start=2):
            prompt_id = (row["prompt_id"] or "").strip()
            if not prompt_id:
                raise DataError(f"line {line}: empty prompt_id")
            family = (row.get("prompt_family_id") or "").strip() or prompt_id
            if family_of.setdefault(prompt_id, family) != family:
                raise DataError(f"line {line}: prompt {prompt_id} is in two families "
                                f"({family_of[prompt_id]!r} and {family!r})")
            speaker = (row.get("speaker_id") or "").strip()
            seed = _parse_int(row["seed"], "seed", line)
            pidx_raw = row.get("patch_index")
            patch_index = 0 if pidx_raw in (None, "") else _parse_int(pidx_raw, "patch_index", line)
            if patch_index < 0:
                raise DataError(f"line {line}: patch_index {patch_index} is negative")
            nfe = _parse_int(row["nfe"], "nfe", line)
            try:
                p = float(row["p_pass"])
            except (TypeError, ValueError):
                raise DataError(f"line {line}: p_pass {row['p_pass']!r} is not a number") from None
            if not (np.isfinite(p) and 0.0 <= p <= 1.0):
                raise DataError(f"line {line}: p_pass {p} is outside [0, 1]")
            label = _parse_label(row["label"], line)
            key = (family, prompt_id, speaker, seed, patch_index)
            if nfe in cells.setdefault(key, {}):
                raise DataError(f"line {line}: duplicate row for {key[1:]} at NFE {nfe}")
            cells[key][nfe] = (p, label)

    if not cells:
        raise DataError(f"{path.name} has no rows")
    all_budgets = tuple(sorted({nfe for c in cells.values() for nfe in c}))
    for key, c in cells.items():
        if set(c) != set(all_budgets):
            gap = sorted(set(all_budgets) - set(c))
            raise DataError(f"{key[1:]} has no row for NFE {gap}: every patch needs a probability for every budget")

    keys = tuple(sorted(cells, key=lambda k: (k[1], k[2], k[3], k[4])))
    p = np.array([[cells[k][b][0] for b in all_budgets] for k in keys], dtype=np.float64)
    lab = [[cells[k][b][1] for b in all_budgets] for k in keys]
    mask = np.array([[v is not None for v in r] for r in lab], dtype=bool)
    y = np.array([[0 if v is None else v for v in r] for r in lab], dtype=np.int64)
    preds = Predictions(keys, all_budgets, p, y, mask)
    return preds.with_budgets(budgets) if budgets is not None else preds


def write_predictions(path: Union[str, Path], preds: Predictions) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("prompt_family_id", "prompt_id", "speaker_id", "seed", "patch_index", "nfe", "p_pass", "label"))
        for i, (family, prompt_id, speaker, seed, pidx) in enumerate(preds.keys):
            for j, nfe in enumerate(preds.budgets):
                label = int(preds.y[i, j]) if preds.mask[i, j] else ""
                w.writerow([family, prompt_id, speaker, seed, pidx, nfe, f"{preds.p[i, j]:.6f}", label])
