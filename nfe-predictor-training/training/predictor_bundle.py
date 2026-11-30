"""Standalone NumPy inference for a frozen canonical NFE predictor bundle.

The packaged copy is named predict.py. No Torch, TTS or GPU is imported.
Unobserved heads are hidden in score(). recommend() returns a reference budget
by default; adaptive threshold choices require explicit experimental opt-in.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from features import FEATURE_NAMES, extract_features


DEFAULT_SELECTION_POLICY = {
    'schema_version': 1, 'fallback_nfe': 32, 'experimental_threshold_default': .95,
    'default_mode': 'reference_fallback', 'adaptive_mode_requires_explicit_opt_in': True,
    'threshold_calibrated': False, 'deployment_ready': False,
    'threshold_source': 'preset_not_selected_or_calibrated_from_validation_data',
}


def choose_nfe(probabilities, supported_budgets, *, threshold=.95, experimental=False,
               outside_training_feature_range=False):
    """Choose the cheapest supported qualifying budget, or the reference NFE.

    A numerical threshold on uncalibrated scores is not a quality guarantee.
    The default remains the fixed reference until adaptive research is enabled.
    """
    if (type(threshold) not in (int, float) or not np.isfinite(threshold)
            or not 0 < threshold <= 1):
        raise ValueError('threshold must be a finite number in (0, 1]')
    if type(experimental) is not bool:
        raise TypeError('experimental must be a bool')
    result = {'nfe': 32, 'recommended_nfe': 32, 'selection_mode': 'reference_fallback',
              'experimental_threshold': float(threshold), 'threshold_calibrated': False,
              'deployment_ready': False, 'adaptive_choice': False}
    if not experimental:
        return {**result, 'reason': 'Adaptive selection is unvalidated; use the reference NFE 32.'}
    if outside_training_feature_range:
        return {**result, 'reason': 'Inputs exceed the recorded training feature ranges; use reference NFE 32.'}
    eligible = []
    for budget in supported_budgets:
        if type(budget) is not int or budget not in (4, 6, 8, 10, 12, 16, 20, 24, 32):
            raise ValueError('Unsupported budget axis')
        value = probabilities.get(str(budget))
        if (isinstance(value, bool) or not isinstance(value, (int, float, np.floating))
                or not np.isfinite(value) or not 0 <= value <= 1):
            raise ValueError('Supported budget requires a finite pass estimate in [0, 1]')
        if value >= threshold:
            eligible.append(budget)
    if not eligible:
        return {**result, 'reason': 'No supported budget meets the experimental threshold; use reference NFE 32.'}
    selected = min(eligible)
    return {**result, 'nfe': selected, 'recommended_nfe': selected,
            'selection_mode': 'experimental_threshold', 'adaptive_choice': selected < 32,
            'reason': f'NFE {selected} is the smallest supported budget with pass estimate '
                      f'{probabilities[str(selected)]:.4f} >= preset {threshold:.4f}; this is uncalibrated research selection.'}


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
        self.selection_policy = dict(DEFAULT_SELECTION_POLICY)
        if 'selection_policy.json' in manifest:
            policy = json.loads((self.directory / 'selection_policy.json').read_text(encoding='utf-8'))
            if policy != DEFAULT_SELECTION_POLICY:
                raise ValueError('Unsupported selection policy; use API/CLI arguments for experimental thresholds')
            self.selection_policy = policy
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
        """Backward-compatible probability-only API; use recommend() for a budget."""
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

    def recommend(self, prompt, patch_index, *, experimental=False, threshold=None):
        result = self.score(prompt, patch_index)
        selected = choose_nfe(result['pass_probabilities'], self.supported,
                              threshold=self.selection_policy['experimental_threshold_default'] if threshold is None else threshold,
                              experimental=experimental,
                              outside_training_feature_range=result['outside_training_feature_range'])
        return {**result, **selected,
                'status': 'experimental_uncalibrated_selector' if experimental else 'reference_budget_only'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--prompt', required=True)
    parser.add_argument('--patch-index', type=int, required=True)
    parser.add_argument('--experimental', action='store_true', help='Enable uncalibrated adaptive choices for research')
    parser.add_argument('--threshold', type=float, help='Experimental pass-score cutoff, not a calibrated quality guarantee')
    parser.add_argument('--scores-only', action='store_true', help='Return the legacy probability-only result')
    args = parser.parse_args(argv)
    if args.scores_only and (args.experimental or args.threshold is not None):
        parser.error('--scores-only cannot be combined with selection arguments')
    model = PredictorBundle(args.bundle)
    result = (model.score(args.prompt, args.patch_index) if args.scores_only else
              model.recommend(args.prompt, args.patch_index, experimental=args.experimental, threshold=args.threshold))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
