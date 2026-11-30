"""Selection must minimize budget, ignore untrained heads and expose fallback."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from experiments.add_selection_policy import upgrade
from experiments.evaluate_selection_policy import evaluate
from training.predictor_bundle import PredictorBundle, choose_nfe


def test_selection_minimizes_budget_instead_of_maximizing_score():
    result = choose_nfe({'4': .96, '8': .99, '16': .999, '32': .9999},
                        (4, 8, 16, 32), experimental=True)
    assert result['nfe'] == result['recommended_nfe'] == 4
    assert result['adaptive_choice'] and not result['threshold_calibrated']


def test_unsupported_heads_are_never_selected():
    result = choose_nfe({'4': .2, '6': 1., '8': .97, '16': .99, '20': 1., '32': .99},
                        (4, 8, 16, 32), experimental=True)
    assert result['nfe'] == 8


@pytest.mark.parametrize('kwargs', [{}, {'experimental': True, 'outside_training_feature_range': True},
                                   {'experimental': True, 'threshold': 1.}])
def test_reference_fallback_is_explicit(kwargs):
    result = choose_nfe({'4': .96, '8': .97, '32': .99}, (4, 8, 32), **kwargs)
    assert result['nfe'] == 32 and result['selection_mode'] == 'reference_fallback'
    assert result['reason'] and not result['deployment_ready']


@pytest.mark.parametrize('threshold', [0, -1, 1.01, float('nan'), True])
def test_invalid_thresholds_are_rejected(threshold):
    with pytest.raises(ValueError, match='threshold'):
        choose_nfe({'4': .9}, (4,), threshold=threshold, experimental=True)


def test_policy_upgrade_keeps_weights_and_produces_actual_standalone_budgets(tmp_path):
    project = Path(__file__).resolve().parents[1]
    report = upgrade(project / 'model_artifacts/v1_candidate', tmp_path / 'release')
    assert not report['weights_retrained'] and report['human_labels_changed'] == 0
    assert set(report['unchanged_model_and_preprocessing_sha256']) == {'model.npz', 'checkpoint.pt', 'preprocessing.json'}
    bundle = tmp_path / 'release/NFE_Predictor_v1_1_Candidate'
    model = PredictorBundle(bundle)
    prompt = 'The kettle is already on the stove.'
    assert model.recommend(prompt, 0)['nfe'] == 32
    assert model.recommend(prompt, 0, experimental=True)['nfe'] == 4
    assert model.recommend('x' * 1000, 0, experimental=True)['nfe'] == 32
    assert model.score(prompt, 0)['recommended_nfe'] is None  # preserved legacy API
    completed = subprocess.run([sys.executable, str(bundle / 'predict.py'), '--prompt', prompt,
                                '--patch-index', '0', '--experimental'], cwd=tmp_path,
                               capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)['nfe'] == 4


def test_policy_evaluation_retains_unknowns_and_baselines(tmp_path):
    project = Path(__file__).resolve().parents[1]
    upgrade(project / 'model_artifacts/v1_candidate', tmp_path / 'release')
    report = evaluate(tmp_path / 'release/NFE_Predictor_v1_1_Candidate',
                      project / 'datasets/patch_pilot_v1/initial_handoff/observations.training_v2.jsonl',
                      project / 'docs/results/partial_review_csv5_automatic_audit.jsonl')
    fixed = report['policies']['fixed_4_baseline']
    adaptive = report['policies']['experimental_0_95']
    assert fixed['isolated_intervention_emitted_nfe_saved_fraction'] == pytest.approx(2240 / 65472)
    assert adaptive['known_selected_outcomes'] + adaptive['unknown_selected_outcomes'] == 72
    assert adaptive['unknown_selected_outcomes'] > 0
    assert adaptive['known_outcomes_outside_training_families'] == 0
    assert not report['threshold_calibrated']
