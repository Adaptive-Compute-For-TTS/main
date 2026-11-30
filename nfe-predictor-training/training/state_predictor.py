"""NumPy inference for the versioned state-feature research model."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from features.patch_state import STATE_NAMES, STATE_SCHEMA
from training.predictor_bundle import choose_nfe
from training.state_dataset import state_vector,feature_names
from features.solver_probe import PROBE_SCHEMA


class StatePredictor:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        manifest = json.loads((self.directory / 'SHA256.json').read_text(encoding='utf-8'))
        required = {'model.npz', 'metadata.json', 'preprocessing.json'}
        if not required <= set(manifest):
            raise ValueError('Missing model integrity inventory')
        for name, digest in manifest.items():
            path = (self.directory / name).resolve()
            if not path.is_relative_to(self.directory) or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError('State bundle integrity mismatch')
        self.metadata = json.loads((self.directory / 'metadata.json').read_text(encoding='utf-8'))
        prep = json.loads((self.directory / 'preprocessing.json').read_text(encoding='utf-8'))
        if self.metadata.get('state_feature_schema') != STATE_SCHEMA:
            raise ValueError('Wrong state feature version')
        self.recipe = self.metadata['recipe']
        expected_names=feature_names(self.recipe)
        if self.recipe.endswith('+probe') and self.metadata.get('solver_probe_schema')!=PROBE_SCHEMA:
            raise ValueError('Wrong initial-velocity feature version')
        self.projection = prep.get('hidden_projection')
        self.mean, self.std = np.asarray(prep['mean']), np.asarray(prep['std'])
        self.minimum, self.maximum = np.asarray(prep['min']), np.asarray(prep['max'])
        width = len(expected_names)
        if prep['feature_names']!=expected_names:raise ValueError('State model feature order mismatch')
        if (self.mean.shape != (width,) or self.std.shape != (width,)
                or self.minimum.shape != (width,) or self.maximum.shape != (width,)
                or not all(np.isfinite(x).all() for x in (self.mean, self.std, self.minimum, self.maximum))
                or np.any(self.std <= 0)):
            raise ValueError('Invalid state preprocessing')
        self.supported = self.metadata['training_supported_budgets']
        self.ensemble_seeds = self.metadata.get('ensemble_seeds')
        if self.ensemble_seeds is not None and self.ensemble_seeds != [42, 43, 44]:
            raise ValueError('Expected the three predeclared research seeds')
        self.range_policy = self.metadata.get('range_policy', 'reference_fallback')
        if self.range_policy not in ('reference_fallback', 'diagnostic_only'):
            raise ValueError('Unknown feature-range policy')
        dims = (width, *self.metadata.get('hidden_dims', [64,32]), 9)
        with np.load(self.directory / 'model.npz', allow_pickle=False) as arrays:
            self.weights = [(arrays[f'W{i}'].copy(), arrays[f'b{i}'].copy()) for i in range(len(dims)-1)]
        for i, (w, b) in enumerate(self.weights):
            prefix = (3,) if self.ensemble_seeds is not None else ()
            if w.shape != (*prefix, dims[i], dims[i+1]) or b.shape != (*prefix, dims[i+1]) or not np.isfinite(w).all() or not np.isfinite(b).all():
                raise ValueError('Invalid state model weights')

    def score(self, prompt, patch_index, state_features, *, hidden=None,probe_features=None):
        if set(state_features) != set(STATE_NAMES):
            raise ValueError('Supply exactly the versioned pre-patch state features')
        raw = state_vector(prompt, patch_index, state_features, recipe=self.recipe,
                           hidden=hidden, projection=self.projection,probe_features=probe_features)
        value = (raw - self.mean) / self.std
        for i, (w, b) in enumerate(self.weights):
            value = (np.einsum('...i,...ij->...j', value, w) if self.ensemble_seeds is not None else value @ w) + b
            if i < len(self.weights)-1:
                value = np.maximum(value, 0)
        if not np.isfinite(value).all():
            raise ValueError('Nonfinite state model output')
        probabilities = 1 / (1 + np.exp(-np.clip(value, -700, 700)))
        if self.ensemble_seeds is not None:
            probabilities = probabilities.mean(axis=0)
        return {'pass_probabilities': {str(b): float(p) if b in self.supported else None
                                      for b, p in zip(self.metadata['budgets'], probabilities)},
                'outside_training_feature_range': bool(np.any(raw < self.minimum) or np.any(raw > self.maximum)),
                'state_feature_schema': STATE_SCHEMA, 'deployment_ready': False,
                'probability_semantics': 'uncalibrated_pass_estimates',
                'range_policy': self.range_policy,
                'ensemble_seeds': self.ensemble_seeds}

    def recommend(self, prompt, patch_index, state_features, *, hidden=None,probe_features=None, experimental=False, threshold=.95):
        scores = self.score(prompt, patch_index, state_features, hidden=hidden,probe_features=probe_features)
        return {**scores, **choose_nfe(scores['pass_probabilities'], self.supported, threshold=threshold,
                   experimental=experimental, outside_training_feature_range=(
                       scores['outside_training_feature_range'] if self.range_policy == 'reference_fallback' else False))}
