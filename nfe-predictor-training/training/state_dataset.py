"""Strict sidecar joins; existing immutable patch labels are never rewritten."""
from __future__ import annotations

import math
import numpy as np

from features import FEATURE_NAMES, extract_features
from features.patch_state import STATE_NAMES, STATE_SCHEMA

STATE_INPUT_NAMES = (*FEATURE_NAMES, "patch_index", *STATE_NAMES)
IDENTITY_KEYS = ("comparison_id", "prompt_id", "seed", "patch_index", "checkpoint_id",
                 "conditioning_id", "anchor_state_hash", "noise_hash", "reference_audio_sha256")


def bind_states(observations, state_records):
    """Require exact replay evidence for every labeled row before using features."""
    indexed = {}
    for state in state_records:
        key = state["comparison_id"]
        if key in indexed:
            raise ValueError("Duplicate captured state context")
        if (state.get("state_feature_schema") != STATE_SCHEMA
                or state.get("exact_reference_replay") is not True
                or state.get("canonical_equivalence") is not True):
            raise ValueError("Captured state lacks exact replay/equivalence evidence")
        values = state.get("state_features", {})
        if set(values) != set(STATE_NAMES) or any(
            type(v) not in (int, float) or not math.isfinite(v) for v in values.values()
        ):
            raise ValueError("Invalid state feature schema or values")
        indexed[key] = state
    for row in observations:
        if row["quality_pass"] is None:
            continue
        state = indexed.get(row["comparison_id"])
        if state is None:
            raise ValueError("Missing state capture for a reviewed context")
        if any(row.get(k) != state.get(k) for k in IDENTITY_KEYS):
            raise ValueError("Captured state identity differs from the reviewed context")
        if not row.get("prepatch_llm_hidden_hash") or row["prepatch_llm_hidden_hash"] != state.get("llm_hidden_hash"):
            raise ValueError("Captured hidden hash differs from the reviewed context")
    return indexed


def state_vector(text, patch_index, state_features, *, recipe="text+state", hidden=None, projection=None):
    if type(patch_index) is not int or patch_index < 0:
        raise ValueError("Expected a nonnegative patch index")
    text_values = extract_features(text)
    base = [text_values[name] for name in FEATURE_NAMES] + [float(patch_index)]
    if recipe == "text+state":
        base += [state_features[name] for name in STATE_NAMES]
    elif recipe == "text+hidden-pca4":
        if hidden is None or projection is None:
            raise ValueError("PCA-state inference requires the current raw hidden and frozen projection")
        current = np.asarray(hidden, dtype=np.float64)
        mean = np.asarray(projection['mean'], dtype=np.float64)
        components = np.asarray(projection['components'], dtype=np.float64)
        if current.shape != mean.shape or components.shape != (4, len(mean)):
            raise ValueError("Raw hidden or PCA projection shape mismatch")
        base += ((current - mean) @ components.T).tolist()
    elif recipe != "text5":
        raise ValueError("Unknown state experiment recipe")
    value = np.asarray(base, dtype=np.float64)
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite inference inputs")
    return value


def fit_hidden_pca(train_hidden):
    """Four components fitted exclusively on the supplied training contexts."""
    raw = np.asarray(train_hidden, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[0] < 5 or not np.isfinite(raw).all():
        raise ValueError("PCA4 requires five finite training contexts")
    mean = raw.mean(axis=0)
    _, singular, components = np.linalg.svd(raw - mean, full_matrices=False)
    if singular[3] <= 1e-10:
        raise ValueError("Training states do not have four nonzero principal directions")
    components = components[:4].copy()
    for vector in components:
        if vector[np.argmax(np.abs(vector))] < 0:
            vector *= -1
    return {'mean': mean.tolist(), 'components': components.tolist(), 'fit_split': 'train'}
