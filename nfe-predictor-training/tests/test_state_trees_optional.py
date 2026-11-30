"""Synthetic-only tree fit/export parity in the separate research environment."""
import hashlib
import json

import numpy as np
import pytest

pytest.importorskip('sklearn', reason='Optional separate tree research environment')

from experiments.state_tree_baselines import run
from experiments.train_predictor import synthetic_observations
from features.patch_state import STATE_SCHEMA, summarize_hidden
from training.state_dataset import IDENTITY_KEYS


def test_tree_exports_match_fits_and_do_not_leak_families(tmp_path):
    rows=synthetic_observations(families=3)
    rng=np.random.default_rng(5)
    states={};vectors=[]
    for row in rows:
        row.update(candidate_audio_sha256='synthetic-candidate',reference_audio_sha256='synthetic-reference',
                   prepatch_llm_hidden_hash='synthetic-hidden-'+row['comparison_id'],
                   review_verified=True,audio_integrity_verified=True)
        row['manual_review']={key:row[key] for key in ('experiment_id','candidate_audio_sha256','reference_audio_sha256','anchor_state_hash','noise_hash')}
        row['manual_review'].update(listening_attested=True,listening_pass=row['quality_pass'],reviewer_id='SYNTHETIC SOFTWARE FIXTURE')
        if row['comparison_id'] not in states:
            hidden=rng.normal(size=64)
            state={key:row[key] for key in IDENTITY_KEYS}
            state.update(state_feature_schema=STATE_SCHEMA,exact_reference_replay=True,canonical_equivalence=True,
                         llm_hidden_hash=row['prepatch_llm_hidden_hash'],state_features=summarize_hidden(hidden),
                         raw_hidden_file='hidden.npz',raw_hidden_row=len(vectors))
            states[row['comparison_id']]=state;vectors.append(hidden)
    data=tmp_path/'observations.synthetic.jsonl'
    data.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    capture=tmp_path/'synthetic-capture';capture.mkdir()
    np.savez(capture/'hidden.npz',hidden=np.stack(vectors))
    (capture/'state_features.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in states.values()),encoding='utf-8')
    (capture/'progress.json').write_text(json.dumps({'status':'complete','source_sha256':hashlib.sha256(data.read_bytes()).hexdigest()}))
    (capture/'SHA256.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in capture.iterdir()}))
    report=run(data,capture,tmp_path/'study')
    assert report['saved_models']==72 and report['portable_tree_parity_verified']
    assert not report['deployment_ready'] and not report['threshold_calibrated']
    for record in report['models']:
        assert not set(record['train_families']) & set(record['heldout_families'])
