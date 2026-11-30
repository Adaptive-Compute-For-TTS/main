"""Read-only observer for the existing scheduler's pre-patch causal LLM state."""
from __future__ import annotations

import time
import numpy as np

from features.patch_state import STATE_SCHEMA, last_hidden, summarize_hidden
from training.pilot_capture import tensor_sha256


class StateObserver:
    def __init__(self):
        self.records = []
        self.vectors = []
        self.previous = None

    def __call__(self, info):
        if info.patch_index != len(self.records) or info.llm_hidden is None:
            raise ValueError("Expected consecutive patches with a current LLM hidden")
        started = time.perf_counter_ns()
        # No model forward, RNG draw or in-place tensor operation is performed.
        raw = info.llm_hidden.detach().float().cpu().numpy()
        current = last_hidden(raw)
        features = summarize_hidden(current, self.previous)
        digest = tensor_sha256(info.llm_hidden)
        self.records.append({"patch_index": info.patch_index, "state_feature_schema": STATE_SCHEMA,
                             "state_features": features, "llm_hidden_hash": digest,
                             "hidden_shape": list(info.llm_hidden.shape),
                             "capture_elapsed_ms": (time.perf_counter_ns() - started) / 1e6})
        self.vectors.append(current.astype(np.float32))
        self.previous = current
