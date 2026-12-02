"""Calibration quality: Brier score, log loss, expected calibration error, reliability table."""

from __future__ import annotations

import numpy as np

from nfe_calibration.calibrators import EPS


def _flat(p, y) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(p, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if p.shape != y.shape or p.size == 0:
        raise ValueError(f"need matching non-empty p and y, got {p.shape} and {y.shape}")
    return p, y


def brier(p, y) -> float:
    """Mean squared error between probability and outcome. 0 is perfect; 0.25 is always saying 0.5."""
    p, y = _flat(p, y)
    return float(np.mean((p - y) ** 2))


def log_loss(p, y) -> float:
    p, y = _flat(p, y)
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability_table(p, y, n_bins: int = 10) -> list[dict]:
    """Equal-width bins on [0, 1]. The last bin includes 1.0. Empty bins are kept with n = 0."""
    p, y = _flat(p, y)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    k = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = k == b
        n = int(m.sum())
        rows.append({
            "bin_lo": float(edges[b]),
            "bin_hi": float(edges[b + 1]),
            "n": n,
            "mean_p": float(p[m].mean()) if n else None,
            "pass_rate": float(y[m].mean()) if n else None,
        })
    return rows


def ece(p, y, n_bins: int = 10) -> float:
    """Expected calibration error: bin-size-weighted mean |pass rate - mean probability|."""
    p, _ = _flat(p, y)
    rows = reliability_table(p, y, n_bins)
    return float(sum(r["n"] * abs(r["pass_rate"] - r["mean_p"]) for r in rows if r["n"]) / p.size)


def summary(p, y, n_bins: int = 10, mask=None) -> dict:
    """Metrics over the known cells (`mask` True; None = all)."""
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        p, y = np.asarray(p)[m], np.asarray(y)[m]
    p_, y_ = _flat(p, y)
    return {
        "n": int(p_.size),
        "pass_rate": float(y_.mean()),
        "mean_p": float(p_.mean()),
        "brier": brier(p_, y_),
        "log_loss": log_loss(p_, y_),
        "ece": ece(p_, y_, n_bins),
    }
