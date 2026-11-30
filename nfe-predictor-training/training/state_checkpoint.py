"""Reload state-experiment CPU checkpoints without changing canonical loaders."""
from __future__ import annotations

import torch

from features.patch_state import STATE_SCHEMA
from models.mlp import PatchNFEPredictor
from models.linear import LinearBudgetPredictor


def load_state_checkpoint(path):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    metadata,prep=saved['metadata'],saved['preprocessing']
    if metadata.get('state_feature_schema')!=STATE_SCHEMA or len(prep['mean'])!=metadata['input_dim']:
        raise ValueError('State checkpoint feature schema mismatch')
    if metadata['method']=='logistic':
        model=LinearBudgetPredictor(metadata['input_dim'],len(metadata['budgets']))
    elif metadata['method'] in ('mlp','small_mlp'):
        model=PatchNFEPredictor(metadata['input_dim'],len(metadata['budgets']),hidden_dims=tuple(metadata['hidden_dims']))
    elif metadata['method']=='mlp_ensemble':
        from models.ensemble import SeedEnsemble
        model=SeedEnsemble(metadata['input_dim'],len(metadata['budgets']),hidden_dims=tuple(metadata['hidden_dims']))
    else:
        raise ValueError('Unsupported checkpoint model method')
    model.load_state_dict(saved['model_state_dict']);model.eval()
    return model,prep,metadata
