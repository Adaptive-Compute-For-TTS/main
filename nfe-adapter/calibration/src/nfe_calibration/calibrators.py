"""Calibrators: raw pass probability -> calibrated pass probability.

Every calibrator here is non-decreasing in the raw score. That gives each one an exact inverse for a
threshold: `raw_threshold(tau)` returns the raw value `r` such that, for every raw score `x`,

    x >= r   <=>   transform(x) >= tau

So a policy that thresholds *calibrated* probabilities at `tau` is the same policy as one that
thresholds the model's *raw* outputs at `raw_threshold(tau)`. That is how calibration reaches the
predictor package (nfe-adapter/predictor) without a new calibration stage there: `policy.json`
carries raw-space thresholds.

Two raw-space values are special, because the predictor package wants thresholds in (0, 1]:
- `ALWAYS` (a tiny positive number): every raw score reaches tau.
- `NEVER` (1.0): no raw score below 1.0 reaches tau, so the budget is effectively off.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

EPS = 1e-6  # clip probabilities into [EPS, 1 - EPS] before taking logits
ALWAYS = 1e-9
NEVER = 1.0


class CalibrationError(ValueError):
    pass


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)
    return np.log(p) - np.log1p(-p)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1.0 + np.exp(-np.abs(z))))


def _nll(q: np.ndarray, y: np.ndarray) -> float:
    q = np.clip(q, EPS, 1.0 - EPS)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def _check(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.float64).ravel()
    if s.shape != y.shape or s.size == 0:
        raise CalibrationError(f"need matching non-empty scores and labels, got {s.shape} and {y.shape}")
    if not np.all(np.isfinite(s)) or np.any((s < 0) | (s > 1)):
        raise CalibrationError("scores must be finite probabilities in [0, 1]")
    if not np.all(np.isin(y, (0.0, 1.0))):
        raise CalibrationError("labels must be 0 or 1")
    return s, y


class Calibrator:
    """Base class. Subclasses set `name` and implement `_fit`, `transform`, `raw_threshold`, `params`."""

    name = "base"

    def fit(self, scores: np.ndarray, labels: np.ndarray) -> "Calibrator":
        s, y = _check(scores, labels)
        self._fit(s, y)
        return self

    def _fit(self, s: np.ndarray, y: np.ndarray) -> None:
        raise NotImplementedError

    def transform(self, scores: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def raw_threshold(self, tau: float) -> float:
        raise NotImplementedError

    def params(self) -> dict:
        raise NotImplementedError


def _logit_space_threshold(tau: float, a: float, c: float) -> float:
    """Inverse of q = sigmoid(a * logit(p) + c) for a > 0, as a raw-space threshold in (0, 1]."""
    if not 0.0 < tau <= 1.0:
        raise CalibrationError(f"tau must be in (0, 1], got {tau}")
    if tau >= 1.0:
        return NEVER
    z = (math.log(tau) - math.log1p(-tau) - c) / a
    # transform() clips p into [EPS, 1 - EPS] before the logit, so raw scores beyond those bounds act
    # like the bounds themselves.
    lo, hi = math.log(EPS) - math.log1p(-EPS), math.log1p(-EPS) - math.log(EPS)
    if z <= lo:
        return ALWAYS
    if z > hi:
        return NEVER
    return float(1.0 / (1.0 + math.exp(-z)))


class Identity(Calibrator):
    """No change: the raw output is used as is. The reference to beat."""

    name = "identity"

    def _fit(self, s: np.ndarray, y: np.ndarray) -> None:
        pass

    def transform(self, scores: np.ndarray) -> np.ndarray:
        return np.asarray(scores, dtype=np.float64).copy()

    def raw_threshold(self, tau: float) -> float:
        if not 0.0 < tau <= 1.0:
            raise CalibrationError(f"tau must be in (0, 1], got {tau}")
        return float(tau)

    def params(self) -> dict:
        return {}


@dataclass
class Constant(Calibrator):
    """Used when every label in the fitting data is the same: Platt/temperature have no finite fit.

    Returns the smoothed pass rate (Laplace: (passes + 1) / (n + 2)) for every input.
    """

    value: float = 0.5
    name: str = field(default="constant", init=False)

    def _fit(self, s: np.ndarray, y: np.ndarray) -> None:
        self.value = float((y.sum() + 1.0) / (y.size + 2.0))

    def transform(self, scores: np.ndarray) -> np.ndarray:
        return np.full(np.asarray(scores).shape, self.value, dtype=np.float64)

    def raw_threshold(self, tau: float) -> float:
        if not 0.0 < tau <= 1.0:
            raise CalibrationError(f"tau must be in (0, 1], got {tau}")
        return ALWAYS if self.value >= tau else NEVER

    def params(self) -> dict:
        return {"value": self.value}


@dataclass
class Temperature(Calibrator):
    """q = sigmoid(logit(p) / T). One parameter, so it cannot move the ranking, only sharpen or soften."""

    T: float = 1.0
    name: str = field(default="temperature", init=False)

    def _fit(self, s: np.ndarray, y: np.ndarray) -> None:
        z = _logit(s)
        # Golden-section search on log T in [log 0.05, log 20]; the NLL is unimodal in T.
        lo, hi = math.log(0.05), math.log(20.0)
        g = (math.sqrt(5) - 1) / 2
        f = lambda lt: _nll(_sigmoid(z / math.exp(lt)), y)  # noqa: E731
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
        fa, fb = f(a), f(b)
        for _ in range(80):
            if fa < fb:
                hi, b, fb = b, a, fa
                a = hi - g * (hi - lo)
                fa = f(a)
            else:
                lo, a, fa = a, b, fb
                b = lo + g * (hi - lo)
                fb = f(b)
        self.T = float(math.exp((lo + hi) / 2))

    def transform(self, scores: np.ndarray) -> np.ndarray:
        return _sigmoid(_logit(scores) / self.T)

    def raw_threshold(self, tau: float) -> float:
        return _logit_space_threshold(tau, 1.0 / self.T, 0.0)

    def params(self) -> dict:
        return {"T": self.T}


@dataclass
class Platt(Calibrator):
    """q = sigmoid(a * logit(p) + c), fitted by Newton's method on log loss with a small L2 penalty.

    `a` is constrained to be positive so the map stays non-decreasing. If the unconstrained fit gives
    a <= 0 (the model's ranking is backwards on this data), the fit falls back to a = `min_slope`
    with the best intercept, and `warning` says so.
    """

    a: float = 1.0
    c: float = 0.0
    l2: float = 1e-3
    min_slope: float = 1e-3
    warning: Optional[str] = None
    name: str = field(default="platt", init=False)

    def _objective(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
        return _nll(_sigmoid(X @ w), y) + 0.5 * self.l2 * ((w[0] - 1.0) ** 2 + w[1] ** 2)

    def _fit(self, s: np.ndarray, y: np.ndarray) -> None:
        z = _logit(s)
        X = np.stack([z, np.ones_like(z)], axis=1)
        w = np.array([1.0, 0.0])
        obj = self._objective(X, y, w)
        for _ in range(200):
            q = _sigmoid(X @ w)
            grad = X.T @ (q - y) / y.size + self.l2 * np.array([w[0] - 1.0, w[1]])
            H = (X * (q * (1 - q))[:, None]).T @ X / y.size + (self.l2 + 1e-9) * np.eye(2)
            step = np.linalg.solve(H, grad)
            # Backtracking: near-separable data makes full Newton steps overshoot and diverge.
            t = 1.0
            while t > 1e-8:
                w_new = w - t * step
                obj_new = self._objective(X, y, w_new)
                if obj_new <= obj - 1e-4 * t * float(grad @ step):
                    break
                t *= 0.5
            else:
                break
            w, done = w_new, abs(obj - obj_new) < 1e-12
            obj = obj_new
            if done or np.max(np.abs(t * step)) < 1e-10:
                break
        self.warning = None
        if w[0] <= self.min_slope:
            self.warning = f"fitted slope {w[0]:.4g} <= 0 (raw ranking does not help); clamped to {self.min_slope}"
            w[0] = self.min_slope
            c = 0.0  # 1-D Newton for the intercept at fixed slope
            for _ in range(100):
                q = _sigmoid(w[0] * z + c)
                g1 = float(np.mean(q - y)) + self.l2 * c
                h1 = float(np.mean(q * (1 - q))) + self.l2
                c -= g1 / h1
                if abs(g1 / h1) < 1e-12:
                    break
            w[1] = c
        self.a, self.c = float(w[0]), float(w[1])

    def transform(self, scores: np.ndarray) -> np.ndarray:
        return _sigmoid(self.a * _logit(scores) + self.c)

    def raw_threshold(self, tau: float) -> float:
        return _logit_space_threshold(tau, self.a, self.c)

    def params(self) -> dict:
        out = {"a": self.a, "c": self.c, "l2": self.l2}
        if self.warning:
            out["warning"] = self.warning
        return out


@dataclass
class Isotonic(Calibrator):
    """Non-decreasing step function fitted by pool-adjacent-violators (PAV).

    Stored as blocks: `edges[k]` is the smallest raw score in block k and `values[k]` its pass rate.
    transform(x) = values[k] for the last block with edges[k] <= x (values[0] below the first edge).
    Flexible, but with a few dozen points per budget it overfits: compare it with Platt out of sample.
    """

    edges: list = field(default_factory=list)
    values: list = field(default_factory=list)
    name: str = field(default="isotonic", init=False)

    def _fit(self, s: np.ndarray, y: np.ndarray) -> None:
        order = np.argsort(s, kind="mergesort")
        s, y = s[order], y[order]
        # Merge equal scores first: PAV needs strictly increasing x.
        xs, inv = np.unique(s, return_inverse=True)
        sums = np.bincount(inv, weights=y)
        counts = np.bincount(inv).astype(np.float64)
        blocks: list[list[float]] = []  # [edge, sum, count]
        for x, sm, n in zip(xs, sums, counts):
            blocks.append([float(x), float(sm), float(n)])
            while len(blocks) > 1 and blocks[-2][1] / blocks[-2][2] >= blocks[-1][1] / blocks[-1][2]:
                e, sm2, n2 = blocks.pop()
                blocks[-1][1] += sm2
                blocks[-1][2] += n2
        self.edges = [b[0] for b in blocks]
        self.values = [b[1] / b[2] for b in blocks]

    def transform(self, scores: np.ndarray) -> np.ndarray:
        if not self.edges:
            raise CalibrationError("isotonic calibrator is not fitted")
        x = np.asarray(scores, dtype=np.float64)
        k = np.searchsorted(np.asarray(self.edges), x, side="right") - 1
        return np.asarray(self.values)[np.clip(k, 0, len(self.values) - 1)]

    def raw_threshold(self, tau: float) -> float:
        if not 0.0 < tau <= 1.0:
            raise CalibrationError(f"tau must be in (0, 1], got {tau}")
        for k, v in enumerate(self.values):
            if v >= tau:
                return ALWAYS if k == 0 else max(float(self.edges[k]), ALWAYS)
        return NEVER

    def params(self) -> dict:
        return {"edges": [float(e) for e in self.edges], "values": [float(v) for v in self.values]}


METHODS = ("identity", "temperature", "platt", "isotonic")


def make_calibrator(method: str) -> Calibrator:
    if method == "identity":
        return Identity()
    if method == "temperature":
        return Temperature()
    if method == "platt":
        return Platt()
    if method == "isotonic":
        return Isotonic()
    raise CalibrationError(f"unknown method {method!r}; known: {list(METHODS)}")


def fit_calibrator(method: str, scores: np.ndarray, labels: np.ndarray) -> Calibrator:
    """Fit `method`, or a Constant when the labels are all one class and the method needs both."""
    s, y = _check(scores, labels)
    if method in ("temperature", "platt") and (y.min() == y.max()):
        return Constant().fit(s, y)
    return make_calibrator(method).fit(s, y)


@dataclass
class BudgetCalibration:
    """Calibrators for every budget column.

    scope "per_budget": one calibrator per budget, fitted on that budget's labels.
    scope "shared": one calibrator fitted on all budgets pooled (more data, less flexible).
    """

    method: str
    scope: str
    budgets: tuple[int, ...]
    calibrators: tuple[Calibrator, ...]

    def transform(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=np.float64)
        return np.stack([c.transform(p[:, j]) for j, c in enumerate(self.calibrators)], axis=1)

    def raw_thresholds(self, tau: float) -> list[float]:
        return [c.raw_threshold(tau) for c in self.calibrators]

    def params(self) -> dict:
        if self.scope == "shared":
            return {"shared": {"type": self.calibrators[0].name, **self.calibrators[0].params()}}
        return {str(b): {"type": c.name, **c.params()} for b, c in zip(self.budgets, self.calibrators)}


SCOPES = ("per_budget", "shared")


def fit_budget_calibration(method: str, scope: str, budgets, p: np.ndarray, y: np.ndarray,
                           mask: Optional[np.ndarray] = None) -> BudgetCalibration:
    """Fit on the known cells only (`mask` True; None = all known). A budget with no known label in
    per-budget scope falls back to Identity, so the raw output passes through unchanged."""
    budgets = tuple(int(b) for b in budgets)
    p, y = np.asarray(p, dtype=np.float64), np.asarray(y)
    mask = np.ones(p.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if p.shape != y.shape or p.shape != mask.shape or p.ndim != 2 or p.shape[1] != len(budgets):
        raise CalibrationError(f"p, y and mask must be (n, {len(budgets)}), got {p.shape}, {y.shape}, {mask.shape}")
    if not mask.any():
        raise CalibrationError("no known labels to fit on")
    if scope == "shared":
        cal = fit_calibrator(method, p[mask], y[mask])
        return BudgetCalibration(method, scope, budgets, tuple(cal for _ in budgets))
    if scope == "per_budget":
        cals = tuple(fit_calibrator(method, p[mask[:, j], j], y[mask[:, j], j]) if mask[:, j].any() else Identity()
                     for j in range(len(budgets)))
        return BudgetCalibration(method, scope, budgets, cals)
    raise CalibrationError(f"unknown scope {scope!r}; known: {list(SCOPES)}")
