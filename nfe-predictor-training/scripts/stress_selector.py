"""Deterministic synthetic software stress checks; no speech-quality claims."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.predictor_bundle import PredictorBundle


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('Use a new stress report path')
    model = PredictorBundle(args.bundle)
    bases = ['', ' ', '\n\t', 'Hello!', 'The kettle is already on the stove.',
             'Caf\u00e9, na\u00efve \u2014 \u6771\u4eac!', 'Can you read 42.75?',
             'Wow!!! Really... yes?', '\U0001f600', 'NASA FAQ VPN', 'word ' * 800]
    counts, maximum_difference = Counter(), 0.
    start = time.perf_counter()
    for i in range(1000):
        prompt = bases[i % len(bases)] + (' test' * (i % 9))
        patch_index = (0, 1, 7, 39, 40, 100, 1000)[i % 7]
        p = model.predict_proba(prompt, patch_index)
        repeat = model.predict_proba(prompt, patch_index)
        assert p.shape == (9,) and np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
        maximum_difference = max(maximum_difference, float(np.max(np.abs(p - repeat))))
        assert np.array_equal(p, repeat)
        selected = model.recommend(prompt, patch_index, experimental=True)
        assert type(selected['nfe']) is int and selected['nfe'] in (*model.supported, 32)
        assert not selected['deployment_ready'] and not selected['threshold_calibrated']
        if selected['outside_training_feature_range']:
            assert selected['nfe'] == 32
        counts[selected['nfe']] += 1
    result = {'cases': 1000, 'case_type': 'Synthetic software-only strings/patch indices, not quality validation',
              'finite_probability_vectors': 1000, 'repeat_predictions_exact': 1000,
              'maximum_repeat_probability_difference': maximum_difference,
              'budget_contract_satisfied': 1000, 'outside_range_reference_fallback_satisfied': True,
              'selected_nfe_counts': {str(k): v for k, v in counts.items()},
              'elapsed_s': time.perf_counter() - start, 'human_quality_labels_created': 0}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
