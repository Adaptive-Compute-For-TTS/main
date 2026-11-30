from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from features.patch_state import STATE_NAMES, STATE_SCHEMA, summarize_hidden
from training.state_capture import StateObserver
from training.state_dataset import bind_states, state_vector, fit_hidden_pca
from training.tree_inference import predict_tree


def test_causal_summary_and_observer_preserve_rng_and_input():
    hidden = torch.arange(64, dtype=torch.float32).reshape(1, 1, 64)
    before = hidden.clone()
    torch_state = torch.get_rng_state().clone()
    numpy_state = np.random.get_state()
    capture = StateObserver()
    capture(SimpleNamespace(patch_index=0, llm_hidden=hidden))
    capture(SimpleNamespace(patch_index=1, llm_hidden=hidden + 2))
    assert torch.equal(hidden, before)
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert np.array_equal(np.random.get_state()[1], numpy_state[1])
    first, second = [r['state_features'] for r in capture.records]
    assert tuple(first) == STATE_NAMES
    assert first['llm_pool_00'] == 1.5
    assert first['llm_has_previous'] == 0
    assert second['llm_has_previous'] == 1
    assert second['llm_previous_delta_rms'] == 2
    assert summarize_hidden(hidden.numpy(), None) == first
    assert state_vector('Hi', 0, first).shape == (29,)
    assert state_vector('Hi', 0, first, recipe='text5').shape == (6,)


@pytest.mark.parametrize('hidden', [np.zeros((2, 1, 32)), np.zeros(3), np.full(32, np.nan)])
def test_bad_hidden_rejected(hidden):
    with pytest.raises(ValueError):
        summarize_hidden(hidden)


def test_unchanged_model_input_can_have_different_causal_state_features():
    a = summarize_hidden(np.zeros(32))
    b = summarize_hidden(np.ones(32))
    assert not np.array_equal(state_vector('Same phrase.', 0, a), state_vector('Same phrase.', 0, b))
    assert np.array_equal(state_vector('Same phrase.', 0, a, recipe='text5'),
                          state_vector('Same phrase.', 0, b, recipe='text5'))


def fixture_pair():
    row = dict(comparison_id='c1', prompt_id='p1', seed=42, patch_index=0,
               checkpoint_id='ck', conditioning_id='cond', anchor_state_hash='anchor',
               noise_hash='noise', reference_audio_sha256='wav', prepatch_llm_hidden_hash='hidden',
               quality_pass=False)
    state = {k: v for k, v in row.items() if k not in ('quality_pass', 'prepatch_llm_hidden_hash')}
    state.update(llm_hidden_hash='hidden', state_feature_schema=STATE_SCHEMA,
                 state_features=summarize_hidden(np.ones(32)),
                 exact_reference_replay=True, canonical_equivalence=True)
    return row, state


@pytest.mark.parametrize('key', ['noise_hash', 'anchor_state_hash', 'reference_audio_sha256',
                                'llm_hidden_hash', 'conditioning_id', 'checkpoint_id'])
def test_wrong_replay_cannot_inherit_labels(key):
    row, state = fixture_pair()
    state[key] = 'different'
    with pytest.raises(ValueError):
        bind_states([row], [state])


def test_join_requires_evidence_and_preserves_labels():
    row, state = fixture_pair()
    original = deepcopy(row)
    assert bind_states([row], [state])['c1']['state_features'] == state['state_features']
    assert row == original
    with pytest.raises(ValueError):
        bind_states([row], [])
    with pytest.raises(ValueError):
        bind_states([row], [state, state])
    with pytest.raises(ValueError):
        bind_states([row], [{**state, 'canonical_equivalence': False}])


def test_pca_is_fitted_only_on_supplied_training_states():
    rng = np.random.default_rng(12)
    train = rng.normal(size=(8, 32))
    fitted = fit_hidden_pca(train)
    np.testing.assert_allclose(fitted['mean'], train.mean(axis=0))
    assert fitted['fit_split'] == 'train'
    vector = state_vector('Hi', 0, summarize_hidden(train[0]), recipe='text+hidden-pca4',
                          hidden=train[0], projection=fitted)
    assert vector.shape == (10,)
    with pytest.raises(ValueError):
        fit_hidden_pca(np.zeros((8,32)))


def test_tree_threshold_comparison_retains_double_precision():
    tree={'left':[1,-1,-1],'right':[2,-1,-1],'feature':[0,-2,-2],
          'threshold':[1.-1e-8,-2.,-2.],'pass_probability':[.5,0.,1.]}
    assert predict_tree(tree,np.array([1.],dtype=np.float32))==1.
