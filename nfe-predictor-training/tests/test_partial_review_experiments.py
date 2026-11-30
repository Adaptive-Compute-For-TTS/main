"""Partial experiments must preserve reviews and avoid fabricated validation."""
from copy import deepcopy
import json
from pathlib import Path

import pytest
import numpy as np

from experiments.ablation_train import fit_standardizer
from experiments.partial_review import _audit_known_reviews, feature_collisions, run
from training.targets import build_targets, read_observations

DATA = Path(__file__).resolve().parents[1] / 'datasets/patch_pilot_v1/initial_handoff/observations.training_v2.jsonl'
COUNTS = json.loads(DATA.with_name('handoff_manifest.json').read_text())['coverage']
KNOWN = COUNTS['pass'] + COUNTS['fail']


def test_constant_decimal_features_do_not_amplify_heldout_prompts():
    # Seven copies of 0.1 have a nonzero NumPy std from floating-point rounding.
    raw = np.column_stack([np.full(7, .1), np.arange(7)])
    mean, std = fit_standardizer(raw)
    assert std[0] == 1
    assert ((.2 - mean[0]) / std[0]) == pytest.approx(.1)
    assert std[1] == pytest.approx(2)


def test_text_patch_features_cannot_separate_actual_seed_outcomes():
    examples = [e for e in build_targets(read_observations(DATA)) if any(e.mask)]
    audit = feature_collisions(examples)
    assert len(audit['conflicts']) == 1
    assert audit['conflicts'][0]['nfe'] == 16
    assert sorted(audit['conflicts'][0]['outcomes']) == [0, 1]
    assert audit['observed_label_brier_lower_bound'] == pytest.approx(.5 / KNOWN)
    assert audit['observed_label_classification_accuracy_upper_bound'] == pytest.approx((KNOWN - 1) / KNOWN)


@pytest.mark.parametrize('tamper', ['identity', 'attestation', 'outcome'])
def test_experiments_reject_unbound_or_mismatched_listening(tamper):
    row = deepcopy(next(r for r in read_observations(DATA) if r['quality_pass'] is not None))
    if tamper == 'identity':
        row['manual_review']['noise_hash'] = 'different-noise'
    elif tamper == 'attestation':
        row['manual_review']['listening_attested'] = False
    else:
        row['manual_review']['listening_pass'] = not row['quality_pass']
    with pytest.raises(ValueError, match='listening|Listening'):
        _audit_known_reviews([row])


def test_exploratory_folds_keep_families_separate_and_skip_zero_variance_pca(tmp_path):
    report = run(DATA, tmp_path / 'run', specs=('text5', 'pca1(text5+rich)'),
                 seeds=(42,), epochs=2, profile_repeats=2)
    assert report['saved_models'] == 4
    assert report['known_pass'] == COUNTS['pass'] and report['known_fail'] == COUNTS['fail']
    assert report['unknown'] == COUNTS['unknown']
    assert not report['quality_team_protocol_approved']
    assert not report['final_model_selected'] and not report['deployment_ready']
    assert len(report['skipped']) == 2
    assert all('no centered text variance' in skip['reason'] for skip in report['skipped'])
    for candidate in report['candidates']:
        assert not set(candidate['train_families']) & set(candidate['heldout_families'])
        saved = json.loads((tmp_path / 'run' / candidate['directory'] / 'metadata.json').read_text())
        assert saved['epoch_selection'] == 'lowest_training_loss'
        assert not saved['final_test_evaluated']
        assert saved['selection_eligible_budgets'] == []
        assert candidate['max_numpy_torch_probability_difference'] < 1e-6
        if not candidate['heldout_families']:
            assert candidate['same_machine_repeat_bitwise_equal'] is True
    feature = next(s for s in report['feature_comparison'] if s['spec'] == 'text5')
    assert feature['exploratory_family_holdout_per_seed'][0]['observed_labels'] == KNOWN
    with pytest.raises(ValueError, match='never overwritten'):
        run(DATA, tmp_path / 'run')
