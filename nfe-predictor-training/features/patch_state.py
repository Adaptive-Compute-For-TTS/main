"""Versioned causal LLM-state features shared by capture and inference.

No target audio, solver output, sampled target noise, seed or quality score is
an input. NumPy only; the generation hook transfers its current hidden to CPU.
"""
from __future__ import annotations

import numpy as np

STATE_SCHEMA = "prepatch-llm-pool16-delta-v1"
STATE_NAMES = tuple(f"llm_pool_{i:02d}" for i in range(16)) + (
    "llm_mean", "llm_std", "llm_rms", "llm_max_abs",
    "llm_previous_delta_rms", "llm_previous_cosine_distance", "llm_has_previous",
)


def last_hidden(hidden):
    value = np.asarray(hidden)
    if value.ndim not in (1, 2, 3) or value.shape[-1] < 16 or not value.size:
        raise ValueError("Expected a nonempty hidden tensor with at least 16 channels")
    if value.ndim == 3 and value.shape[0] != 1:
        raise ValueError("State feature schema supports one utterance at a time")
    value = value.reshape(-1, value.shape[-1])[-1].astype(np.float64)
    if not np.isfinite(value).all():
        raise ValueError("Hidden state must be finite")
    return value.copy()


def summarize_hidden(hidden, previous=None):
    """Summarize the current causal hidden and immediately preceding patch's hidden.

    The 16 nonoverlapping channel means have fixed boundaries (array_split).
    No fitted projection or RNG is used. Previous state resets per utterance.
    """
    current = last_hidden(hidden)
    values = [float(chunk.mean()) for chunk in np.array_split(current, 16)]
    values += [float(current.mean()), float(current.std()),
               float(np.sqrt(np.mean(current ** 2))), float(np.max(np.abs(current)))]
    if previous is None:
        values += [0., 0., 0.]
    else:
        previous = last_hidden(previous)
        if previous.shape != current.shape:
            raise ValueError("Hidden width changed within an utterance")
        denominator = float(np.linalg.norm(current) * np.linalg.norm(previous))
        cosine = float(np.dot(current, previous) / denominator) if denominator else 0.
        values += [float(np.sqrt(np.mean((current - previous) ** 2))),
                   float(1 - np.clip(cosine, -1, 1)), 1.]
    return dict(zip(STATE_NAMES, values))
