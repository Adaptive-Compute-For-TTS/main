"""Ensemble math and explicit experimental range policy, not quality tests."""
import hashlib
import json

import numpy as np
import pytest

from features.patch_state import STATE_SCHEMA, summarize_hidden
from training.state_dataset import feature_names
from training.state_predictor import StatePredictor


def test_probability_average_masks_heads_and_exposes_range_flag(tmp_path):
    def save(name,value):
        (tmp_path/name).write_text(json.dumps(value),encoding='utf-8')
    weights=np.zeros((3,6,9));bias=np.zeros((3,9))
    bias[:,0]=[2.,4.,6.]
    np.savez(tmp_path/'model.npz',W0=weights,b0=bias)
    save('metadata.json',dict(state_feature_schema=STATE_SCHEMA,recipe='text5',hidden_dims=[],
        training_supported_budgets=[4,8,16,32],budgets=[4,6,8,10,12,16,20,24,32],
        ensemble_seeds=[42,43,44],range_policy='diagnostic_only'))
    save('preprocessing.json',dict(feature_names=feature_names('text5'),mean=[0]*6,std=[1]*6,min=[0]*6,max=[0]*6))
    def inventory():
        save('SHA256.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir() if p.name!='SHA256.json'})
    inventory();model=StatePredictor(tmp_path);state=summarize_hidden(np.ones(32))
    score=model.score('Hello!',0,state)
    assert score['pass_probabilities']['4']==pytest.approx(np.mean(1/(1+np.exp(-bias[:,0]))))
    assert score['pass_probabilities']['6'] is None
    assert score['outside_training_feature_range']
    assert model.recommend('Hello!',0,state)['nfe']==32
    selected=model.recommend('Hello!',0,state,experimental=True)
    assert selected['nfe']==4 and not selected['threshold_calibrated']
    assert not selected['deployment_ready']
    meta=json.loads((tmp_path/'metadata.json').read_text());meta['range_policy']='reference_fallback'
    save('metadata.json',meta);inventory()
    assert StatePredictor(tmp_path).recommend('Hello!',0,state,experimental=True)['nfe']==32
    (tmp_path/'model.npz').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='integrity'):StatePredictor(tmp_path)
