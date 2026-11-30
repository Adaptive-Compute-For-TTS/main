"""CPU train-only smoke test for the explicitly partial human-review handoff.

Reuses the shared MLP, features, normalizer, masked loss and seeded loader.
No validation split, test metrics, calibrated policy or final model is invented.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from models.mlp import PatchNFEPredictor, masked_bce_loss
from training.contracts import CANDIDATE_NFES, MODEL_FEATURES
from training.dataset import FeatureNormalizer, PatchTrainingDataset
from training.targets import build_targets, read_observations
from training.train import TrainingConfig, load_checkpoint, make_loader, seed_everything

DEFAULT_DATA = HERE / 'datasets/patch_pilot_v1/initial_handoff/observations.training_v2.jsonl'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observations', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error('--epochs must be positive.')
    if args.output.exists():
        parser.error('Use a new output directory; existing runs are never overwritten.')
    config = TrainingConfig(seed=args.seed, epochs=args.epochs)
    rows = read_observations(args.observations)
    protocols = {r['label_protocol'] for r in rows if r['quality_pass'] is not None}
    if len(protocols) != 1:
        parser.error('A single recorded protocol with actual reviewed labels is required.')
    for row in rows:
        if row['quality_pass'] is not None:
            review = row.get('manual_review') or {}
            if (type(review.get('listening_pass')) is not bool
                    or review.get('listening_attested') is not True
                    or review['listening_pass'] != row['quality_pass']
                    or row.get('review_verified') is not True):
                parser.error('Known outcomes require recorded, attested listening evidence.')
    examples = [e for e in build_targets(rows) if any(e.mask)]
    normalizer = FeatureNormalizer.fit(examples)
    dataset = PatchTrainingDataset(examples, normalizer=normalizer)
    torch.set_num_threads(1)
    seed_everything(config.seed)
    model = PatchNFEPredictor().cpu()
    loader = make_loader(dataset, batch_size=config.batch_size, shuffle=True,
                         seed=config.seed, num_workers=0)
    x = torch.stack([dataset[i][0] for i in range(len(dataset))])
    y = torch.stack([dataset[i][1] for i in range(len(dataset))])
    mask = torch.stack([dataset[i][2] for i in range(len(dataset))])
    model.eval()
    with torch.inference_mode():
        initial = float(masked_bce_loss(model(x), y, mask))
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate,
                                 weight_decay=config.weight_decay)
    history = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        for bx, by, bmask in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(bx)
            logits.retain_grad()
            loss = masked_bce_loss(logits, by, bmask)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            loss.backward()
            if torch.count_nonzero(logits.grad[bmask == 0]).item():
                raise AssertionError('Unknown outcomes contributed to the loss')
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            history.append({'epoch': epoch, 'training_eval_loss': float(masked_bce_loss(model(x), y, mask))})
    args.output.mkdir(parents=True)
    metadata = {
        'schema_version': 1, 'model_type': 'mlp_npz', 'model_version': 'partial-human-review-train-only-v1',
        'prediction_unit': 'audio_patch', 'budgets': list(CANDIDATE_NFES),
        'feature_names': list(MODEL_FEATURES), 'label_protocol': next(iter(protocols)),
        'model_config': {'input_dim': 6, 'num_budgets': 9, 'hidden_dims': [64, 32], 'dropout': .1},
        'training_config': asdict(config), 'source_sha256': hashlib.sha256(args.observations.read_bytes()).hexdigest(),
        'split_strategy': 'none_train_only_smoke', 'validation_evaluated': False, 'test_evaluated': False,
        'deployment_ready': False, 'selection_eligible_budgets': [],
        'quality_team_protocol_approved': False,
        'versions': {'torch': str(torch.__version__), 'numpy': np.__version__},
    }
    preprocessing = normalizer.to_dict()
    torch.save({'model_state_dict': model.state_dict(), 'metadata': metadata,
                'preprocessing': preprocessing}, args.output / 'checkpoint.pt')
    arrays = {}
    for i, layer in enumerate(m for m in model.network if isinstance(m, torch.nn.Linear)):
        arrays[f'W{i}'] = layer.weight.detach().numpy().T.copy()
        arrays[f'b{i}'] = layer.bias.detach().numpy().copy()
    np.savez(args.output / 'model.npz', **arrays)
    for name, value in [('metadata', metadata), ('preprocessing', preprocessing)]:
        (args.output / (name + '.json')).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    restored, _, _ = load_checkpoint(args.output / 'checkpoint.pt')
    with torch.inference_mode():
        torch.testing.assert_close(model(x), restored(x), rtol=0, atol=0)
    report = {
        'epochs': config.epochs, 'seed': config.seed, 'observed_labels': int(mask.sum()),
        'comparisons': len(examples), 'prompt_families': sorted({e.prompt_family_id for e in examples}),
        'initial_training_loss': initial, 'final_training_loss': history[-1]['training_eval_loss'],
        'validation_evaluated': False, 'test_evaluated': False, 'deployment_ready': False,
        'unknown_logits_have_zero_loss_gradient': True, 'checkpoint_roundtrip_exact': True,
        'history': history,
    }
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'history'}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
