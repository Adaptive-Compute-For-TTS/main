"""Standalone NumPy inference for a frozen canonical NFE predictor bundle.

The packaged copy is named predict.py. No Torch, TTS or GPU is imported.
Unobserved heads are hidden in score(); no unvalidated NFE policy is supplied.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from features import FEATURE_NAMES, extract_features


class PredictorBundle:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        manifest = json.loads((self.directory / 'SHA256.json').read_text(encoding='utf-8'))
        required = {'model.npz', 'metadata.json', 'preprocessing.json', 'predict.py',
                    'features/__init__.py', 'features/basic.py', 'features/extractor.py'}
        if not required <= set(manifest):
            raise ValueError('Bundle manifest is incomplete')
        for relative, digest in manifest.items():
            path = (self.directory / relative).resolve()
            if not path.is_relative_to(self.directory):
                raise ValueError('Bundle manifest path escapes the bundle')
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError('Bundle file hash mismatch: ' + relative)
        self.metadata = json.loads((self.directory / 'metadata.json').read_text(encoding='utf-8'))
        prep = json.loads((self.directory / 'preprocessing.json').read_text(encoding='utf-8'))
        names = [*FEATURE_NAMES, 'patch_index']
        self.budgets = tuple(self.metadata['budgets'])
        if (self.metadata['feature_names'] != names or prep['feature_names'] != names
                or self.budgets != (4, 6, 8, 10, 12, 16, 20, 24, 32)):
            raise ValueError('Unsupported feature order or budget axis')
        self.supported = tuple(self.metadata['training_supported_budgets'])
        if not self.supported or not set(self.supported) <= set(self.budgets):
            raise ValueError('Invalid supported budget coverage')
        self.mean, self.std = np.asarray(prep['mean']), np.asarray(prep['std'])
        if (self.mean.shape != (6,) or self.std.shape != (6,)
                or not np.isfinite(self.mean).all() or not np.isfinite(self.std).all()
                or np.any(self.std <= 0)):
            raise ValueError('Invalid preprocessing values')
        with np.load(self.directory / 'model.npz', allow_pickle=False) as saved:
            if set(saved.files) != {'W0', 'b0', 'W1', 'b1', 'W2', 'b2'}:
                raise ValueError('Unexpected model arrays')
            self.weights = [(saved[f'W{i}'].copy(), saved[f'b{i}'].copy()) for i in range(3)]
        dimensions = (6, 64, 32, 9)
        for i, (weight, bias) in enumerate(self.weights):
            if (weight.shape != (dimensions[i], dimensions[i + 1])
                    or bias.shape != (dimensions[i + 1],)
                    or not np.isfinite(weight).all() or not np.isfinite(bias).all()):
                raise ValueError('Invalid model dimensions or weights')

    def _raw(self, prompt, patch_index):
        if not isinstance(prompt, str):
            raise TypeError('prompt must be a string')
        if type(patch_index) is not int or patch_index < 0:
            raise ValueError('patch_index must be a nonnegative integer')
        features = extract_features(prompt)
        return np.asarray([features[name] for name in FEATURE_NAMES] + [patch_index], dtype=np.float64)

    def predict_proba(self, prompt, patch_index):
        """Raw nine-output numerical API; check metadata support before using a head."""
        value = (self._raw(prompt, patch_index) - self.mean) / self.std
        for i, (weight, bias) in enumerate(self.weights):
            value = value @ weight + bias
            if not np.isfinite(value).all():
                raise ValueError('Nonfinite inference values')
            if i < len(self.weights) - 1:
                value = np.maximum(value, 0)
        return 1 / (1 + np.exp(-np.clip(value, -700, 700)))

    def score(self, prompt, patch_index):
        probability = self.predict_proba(prompt, patch_index)
        raw = self._raw(prompt, patch_index)
        ranges = self.metadata['training_feature_range']
        outside = bool(np.any(raw < np.asarray(ranges['min'])) or np.any(raw > np.asarray(ranges['max'])))
        return {'model_version': self.metadata['model_version'],
                'pass_probabilities': {str(b): float(p) if b in self.supported else None
                                       for b, p in zip(self.budgets, probability)},
                'supported_budgets': list(self.supported), 'outside_training_feature_range': outside,
                'probability_semantics': 'uncalibrated_pass_estimates',
                'recommended_nfe': None, 'deployment_ready': False,
                'status': 'research_candidate_no_validated_selection_policy'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--prompt', required=True)
    parser.add_argument('--patch-index', type=int, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(PredictorBundle(args.bundle).score(args.prompt, args.patch_index), indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
