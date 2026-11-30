"""Synthetic state sidecars exercise fit/export/leakage checks, not audio quality."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.patch_state import run
from features.patch_state import STATE_SCHEMA, summarize_hidden
from features.solver_probe import PROBE_SCHEMA,summarize_probe
from training.state_dataset import IDENTITY_KEYS
from training.state_predictor import StatePredictor
from scripts.import_focused_reviews import attach
from experiments.export_state_candidate import export

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / 'datasets/patch_pilot_v1/review_updates/2026-11-30_csv10/observations.training_v2.jsonl'


def write(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


def test_state_experiment_has_train_only_normalization_and_exact_export(tmp_path,monkeypatch):
    # A synthetic source identity isolates the release test from a developer's
    # actual staged/untracked work. No real publication is performed.
    monkeypatch.setattr('subprocess.check_output',lambda command,**kwargs:
                        'synthetic-software-test-commit\n' if 'rev-parse' in command else '')
    capture = tmp_path/'synthetic-capture';capture.mkdir()
    rows=[json.loads(l) for l in DATA.read_text().splitlines()]
    lookup={}
    vectors=[]
    rng=np.random.default_rng(31)
    for row in rows:
        if row['quality_pass'] is None or row['comparison_id'] in lookup:continue
        hidden=rng.normal(size=32)
        record={k:row[k] for k in IDENTITY_KEYS}
        record.update(state_feature_schema=STATE_SCHEMA,exact_reference_replay=True,canonical_equivalence=True,
                      llm_hidden_hash=row['prepatch_llm_hidden_hash'],
                      state_features=summarize_hidden(hidden), raw_hidden_file='hidden.npz',raw_hidden_row=len(vectors))
        record.update(solver_probe_schema=PROBE_SCHEMA,solver_probe_features=summarize_probe(hidden,hidden*.2+.1),
                      integration_updates_before_decision=0,physical_evaluations_before_decision=1,
                      first_evaluation_reused=True,target_state_noise_hidden_verified=True,prefix_outputs_verified=row['patch_index'])
        vectors.append(hidden)
        lookup[row['comparison_id']]=record
    np.savez(capture/'hidden.npz',hidden=np.stack(vectors))
    (capture/'state_features.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in lookup.values()),encoding='utf-8')
    write(capture/'progress.json',{'status':'complete','source_sha256':hashlib.sha256(DATA.read_bytes()).hexdigest()})
    write(capture/'SHA256.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in capture.iterdir()})
    report=run(DATA,capture,tmp_path/'study',seeds=(7,),epochs=(1,),
               recipes=('text5','text+state','text+hidden-pca4','text+probe','text+hidden-pca4+probe'))
    assert report['saved_models']==60 and report['known_labels']==46
    assert not report['deployment_ready'] and not report['final_model_selected']
    assert report['human_labels_created']==0
    assert report['target_noise_used_as_input']
    for result in report['models']:
        assert not set(result['train_families']) & set(result['heldout_families'])
        assert result['max_numpy_torch_probability_difference']<1e-6
        assert result['checkpoint_reload_exact']
        directory=tmp_path/'study'/result['directory']
        prep=json.loads((directory/'preprocessing.json').read_text())
        assert prep['fit_comparison_ids']==result['normalizer_fit_ids']
        if result['recipe'].startswith('text+hidden-pca4'):
            expected=np.stack([vectors[lookup[c]['raw_hidden_row']] for c in prep['fit_comparison_ids']]).mean(axis=0)
            np.testing.assert_allclose(prep['hidden_projection']['mean'],expected)
        if not result['heldout_families']:assert result['same_machine_repeat_bitwise_equal']
        inferred=StatePredictor(directory)
        row=next(r for r in rows if r['comparison_id'] in lookup)
        state=lookup[row['comparison_id']]
        chosen=inferred.recommend(row['text'],row['patch_index'],state['state_features'],hidden=vectors[state['raw_hidden_row']],
                                   probe_features=state['solver_probe_features'])
        assert chosen['nfe']==32 and not chosen['deployment_ready']
        assert chosen['pass_probabilities']['6'] is None
    with pytest.raises(ValueError,match='new experiment'):
        run(DATA,capture,tmp_path/'study')
    released=export(tmp_path/'study','models/all-reviewed-train-only/text+hidden-pca4+probe-mlp-epochs1-seed7',
                    DATA,capture,tmp_path/'release','SYNTHETIC STATE SOFTWARE TEST ONLY')
    assert released['standalone_no_torch_import'] and released['numpy_reload_exact']
    bundle=tmp_path/'release/WATai_Patch_State_v1_Research_Candidate'
    assert (bundle/'requirements-inference.txt').read_text().strip()=='numpy==2.2.6'


def test_focused_import_preserves_attested_pass_when_asr_disagrees():
    source=PROJECT/'docs/results/failure_search_csv10_2026_11_30/new_discovery_observations.jsonl'
    row=next(json.loads(l) for l in source.read_text().splitlines() if json.loads(l)['prompt_id']=='p047' and json.loads(l)['nfe']==32)
    review={k:row[k] for k in ('experiment_id','candidate_audio_sha256','reference_audio_sha256','anchor_state_hash','noise_hash')}
    review.update(listening_pass='pass',listening_attested='true',reviewer_id='SYNTHETIC TEST ONLY',
                  reviewed_at='2026-11-30T09:00:00Z',notes='Synthetic import test')
    result=attach(row,review)
    assert result['quality_pass'] is True and result['automatic_policy_outcome'] is None
    assert result['automatic_human_disagreement']
    assert not result['quality_team_protocol_approved']
    with pytest.raises(ValueError,match='identity'):
        attach(row,{**review,'noise_hash':'wrong'})
