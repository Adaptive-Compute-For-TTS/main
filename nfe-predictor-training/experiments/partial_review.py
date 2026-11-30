"""Exploratory CPU experiments on explicitly partial listening-reviewed labels.

Reuse the existing feature recipes, MLP trainer, masked loss and NumPy export.
Epoch selection uses TRAINING loss only. Leave-one-family-out diagnostics never
select epochs, thresholds or a final model. They are not a final held-out test.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
import subprocess

import numpy as np
import torch

from experiments.ablation_train import SplitArrays, fit_standardizer, train_mlp
from experiments.feature_bundle import load_features, save_features, vector
from experiments.feature_sets import BASE_FITTERS, build, with_static_embeddings
from experiments.train_predictor import _numpy_probabilities, _weights, profile
from features.embeddings import StaticEmbeddings
from models.mlp import masked_bce_loss
from training.contracts import CANDIDATE_NFES
from training.targets import build_targets, read_observations
from training.train import TrainingConfig

DEFAULT_SPECS = ('text5', 'rich', 'text5+rich', 'pca1(text5+rich)')


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n',
                          encoding='utf-8')


def _raw(fitted, examples):
    return np.stack([np.append(fitted(e.text), e.patch_index) for e in examples])


def _arrays(fitted, examples, mean, std):
    return SplitArrays((_raw(fitted, examples) - mean) / std,
                       np.asarray([e.targets for e in examples], dtype=np.float64),
                       np.asarray([e.mask for e in examples], dtype=np.float64))


def metrics(probabilities, arrays):
    observed = arrays.m.astype(bool)
    truth = arrays.y[observed]
    probability = np.asarray(probabilities)[observed]
    predicted_pass = probability >= .5
    return {'observed': int(observed.sum()), 'pass': int(truth.sum()),
            'fail': int(len(truth) - truth.sum()),
            'brier': float(np.mean((probability - truth) ** 2)),
            'failures_predicted_pass_at_0_5': int(((truth == 0) & predicted_pass).sum()),
            'passes_predicted_fail_at_0_5': int(((truth == 1) & ~predicted_pass).sum())}


def selection_diagnostic(probabilities, examples, supported, threshold):
    """Preset threshold, never optimized here; unknown choices stay unknown."""
    selected = []
    for probability, example in zip(probabilities, examples):
        choices = [b for i, b in enumerate(CANDIDATE_NFES)
                   if b in supported and probability[i] >= threshold]
        chosen = min(choices) if choices else 32
        column, fixed = CANDIDATE_NFES.index(chosen), CANDIDATE_NFES.index(32)
        selected.append({'comparison_id': example.comparison_id, 'nfe': chosen,
                         'outcome': bool(example.targets[column]) if example.mask[column] else None,
                         'fixed_32_outcome': bool(example.targets[fixed]) if example.mask[fixed] else None})
    known = [r for r in selected if r['outcome'] is not None]
    paired = [r for r in known if r['fixed_32_outcome'] is not None]
    return {'preset_threshold': threshold, 'comparisons': len(selected),
            'known_selected': len(known), 'unknown_selected': len(selected) - len(known),
            'selected_failures': sum(r['outcome'] is False for r in known),
            'paired_with_reviewed_32': len(paired),
            'new_failures_vs_32': sum(r['outcome'] is False and r['fixed_32_outcome'] is True for r in paired),
            'mean_selected_nfe': float(np.mean([r['nfe'] for r in selected])),
            'patch_nfe_proxy_saved_fraction': float(1 - np.mean([r['nfe'] for r in selected]) / 32),
            'scope': 'Exploratory NFE proxy, not generation speedup or a calibrated policy',
            'selections': selected}


def feature_collisions(examples):
    """A deterministic text/patch predictor cannot distinguish these outcomes."""
    fitted = build('text5')([])
    groups = defaultdict(list)
    for example in examples:
        raw = tuple(np.append(fitted(example.text), example.patch_index))
        for i, budget in enumerate(CANDIDATE_NFES):
            if example.mask[i]:
                groups[(raw, budget)].append((example, example.targets[i]))
    conflicts, squared_error_floor, unavoidable_errors = [], 0., 0
    for (_, budget), items in groups.items():
        outcomes = [int(y) for _, y in items]
        squared_error_floor += sum((y - np.mean(outcomes)) ** 2 for y in outcomes)
        unavoidable_errors += min(sum(outcomes), len(outcomes) - sum(outcomes))
        if len(set(outcomes)) > 1:
            conflicts.append({'nfe': budget, 'outcomes': outcomes,
                              'comparison_ids': [e.comparison_id for e, _ in items],
                              'text': items[0][0].text, 'patch_index': items[0][0].patch_index})
    count = sum(sum(e.mask) for e in examples)
    return {'conflicts': conflicts, 'observed_label_brier_lower_bound': squared_error_floor / count,
            'observed_label_classification_accuracy_upper_bound': 1 - unavoidable_errors / count,
            'scope': 'Empirical limits on this reviewed sample for deterministic text/patch inputs; not population bounds'}


def _audit_known_reviews(rows):
    protocols = {r['label_protocol'] for r in rows if r['quality_pass'] is not None}
    if len(protocols) != 1:
        raise ValueError('Exactly one recorded label protocol is required')
    for row in rows:
        if row['quality_pass'] is None:
            continue
        review = row.get('manual_review') or {}
        if (type(review.get('listening_pass')) is not bool
                or review['listening_pass'] != row['quality_pass']
                or review.get('listening_attested') is not True
                or row.get('review_verified') is not True
                or row.get('audio_integrity_verified') is not True):
            raise ValueError('Known outcomes require matching, attested listening evidence')
        for key in ('experiment_id', 'candidate_audio_sha256', 'reference_audio_sha256',
                    'anchor_state_hash', 'noise_hash'):
            if not row.get(key) or review.get(key) != row[key]:
                raise ValueError('Listening evidence does not match the audio/context identity')
    return next(iter(protocols))


def run(observations, output, *, specs=DEFAULT_SPECS, seeds=(42, 43, 44), epochs=20,
        base_fitters=BASE_FITTERS, profile_repeats=1000, repeat_checks=True,
        embedding_sources=None):
    """Fit local exploratory models without claiming protocol approval."""
    observations, output = Path(observations), Path(output)
    if output.exists():
        raise ValueError('Use a new output directory; existing experiments are never overwritten')
    if not specs or len(set(specs)) != len(specs) or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Nonempty unique feature specs and seeds are required')
    if profile_repeats < 1:
        raise ValueError('profile_repeats must be positive')
    for seed in seeds:
        TrainingConfig(seed=seed, epochs=epochs)
    rows = read_observations(observations)
    protocol = _audit_known_reviews(rows)
    all_examples = build_targets(rows)
    known = [e for e in all_examples if any(e.mask)]
    families = sorted({e.prompt_family_id for e in known})
    if len(families) < 2:
        raise ValueError('Exploratory family holdout needs at least two reviewed families')
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    output.mkdir(parents=True)
    source_hash = hashlib.sha256(observations.read_bytes()).hexdigest()
    folds = [('all-reviewed-train-only', known, None)] + [
        (f'heldout-{i}', [e for e in known if e.prompt_family_id != family],
         [e for e in known if e.prompt_family_id == family]) for i, family in enumerate(families)]
    candidates, skipped, overhead, prediction_records = [], [], [], []
    try:
        for fold_name, train, heldout in folds:
            train_families = sorted({e.prompt_family_id for e in train})
            heldout_families = sorted({e.prompt_family_id for e in heldout or []})
            assert not set(train_families) & set(heldout_families)
            texts = list(dict.fromkeys(e.text for e in train))
            for spec_index, spec in enumerate(specs):
                # With one training text, PCA has zero centered variance; skip,
                # even though a numerical SVD could return an arbitrary axis.
                if 'pca' in spec and len(texts) < 2:
                    skipped.append({'fold': fold_name, 'spec': spec,
                                    'reason': 'One distinct training text has no centered text variance'})
                    continue
                fitted = build(spec, base_fitters)(texts)
                raw = _raw(fitted, train)
                mean, std = fit_standardizer(raw)
                arrays = _arrays(fitted, train, mean, std)
                evaluation = _arrays(fitted, heldout, mean, std) if heldout else arrays
                evaluated = heldout or train
                feature_dir = output / 'features' / fold_name / f'spec-{spec_index}'
                feature_dir.mkdir(parents=True)
                save_features(fitted, feature_dir)
                restored_features = load_features(feature_dir)
                for example in all_examples:
                    np.testing.assert_allclose(restored_features(example.text), fitted(example.text),
                                               atol=1e-10, rtol=1e-10)
                training_support = [b for i, b in enumerate(CANDIDATE_NFES) if arrays.m[:, i].sum()]
                for seed in seeds:
                    config = TrainingConfig(seed=seed, epochs=epochs)
                    raw_history = []
                    # This intentionally uses TRAINING data for epoch selection.
                    # No independent validation set is claimed or supplied.
                    model = train_mlp(arrays, arrays, config, history=raw_history)
                    history = [{'epoch': h['epoch'], 'train_loss': h['train_loss'],
                                'training_selection_loss': h['val_loss']} for h in raw_history]
                    directory = output / 'models' / fold_name / f'spec-{spec_index}-seed-{seed}'
                    directory.mkdir(parents=True)
                    weights = _weights(model)
                    np.savez(directory / 'model.npz', **{
                        f'{prefix}{i}': value for i, pair in enumerate(weights)
                        for prefix, value in zip(('W', 'b'), pair)})
                    preprocessing = {'feature_names': [*fitted.names, 'patch_index'],
                                     'mean': mean.tolist(), 'std': std.tolist(), 'fit_split': 'train',
                                     'fit_comparison_ids': [e.comparison_id for e in train],
                                     'feature_directory': feature_dir.relative_to(output).as_posix()}
                    model_config = {'input_dim': raw.shape[1], 'num_budgets': 9,
                                    'hidden_dims': [64, 32], 'dropout': .1}
                    metadata = {'schema_version': 1, 'model_type': 'mlp_npz',
                                'model_version': directory.name, 'prediction_unit': 'audio_patch',
                                'feature_spec': spec, 'feature_names': preprocessing['feature_names'],
                                'budgets': list(CANDIDATE_NFES), 'model_config': model_config,
                                'training_config': asdict(config), 'label_protocol': protocol,
                                'source_sha256': source_hash, 'epoch_selection': 'lowest_training_loss',
                                'best_training_epoch': min(history, key=lambda h: h['training_selection_loss'])['epoch'],
                                'train_families': train_families, 'heldout_families': heldout_families,
                                'training_supported_budgets': training_support,
                                'selection_eligible_budgets': [], 'deployment_ready': False,
                                'quality_team_protocol_approved': False, 'final_test_evaluated': False,
                                'evaluation_scope': 'exploratory_family_holdout' if heldout else 'training_resubstitution'}
                    torch.save({'model_state_dict': model.state_dict(), 'metadata': metadata,
                                'preprocessing': preprocessing}, directory / 'checkpoint.pt')
                    write_json(directory / 'metadata.json', metadata)
                    write_json(directory / 'preprocessing.json', preprocessing)
                    write_json(directory / 'history.json', history)
                    with torch.inference_mode():
                        expected = model(evaluation.tensors()[0]).sigmoid().numpy()
                        train_p = model(arrays.tensors()[0]).sigmoid().numpy()
                    with np.load(directory / 'model.npz', allow_pickle=False) as saved:
                        saved_weights = [(saved[f'W{i}'], saved[f'b{i}']) for i in range(3)]
                    actual = _numpy_probabilities(saved_weights, evaluation.x)
                    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
                    with torch.no_grad():
                        loss = float(masked_bce_loss(model(evaluation.tensors()[0]),
                                                    *evaluation.tensors()[1:]))
                    # Laplace-smoothed, per-budget baseline fitted to train only.
                    base_p = (arrays.y * arrays.m).sum(axis=0) + 1
                    base_p /= arrays.m.sum(axis=0) + 2
                    baseline = np.broadcast_to(base_p, evaluation.y.shape)
                    repeated = None
                    if repeat_checks and heldout is None and seed == seeds[0]:
                        repeat = train_mlp(arrays, arrays, config)
                        repeated = all(torch.equal(v, repeat.state_dict()[k]) for k, v in model.state_dict().items())
                        assert repeated
                    record = {'directory': directory.relative_to(output).as_posix(),
                              'fold': fold_name, 'spec': spec, 'seed': seed,
                              'input_dimensions': int(raw.shape[1]),
                              'train_comparisons': len(train), 'evaluation_comparisons': len(evaluated),
                              'train_families': train_families, 'heldout_families': heldout_families,
                              'evaluation_scope': metadata['evaluation_scope'],
                              'train_metrics': metrics(train_p, arrays),
                              'evaluation_metrics': metrics(expected, evaluation), 'evaluation_bce': loss,
                              'train_fitted_baseline_metrics': metrics(baseline, evaluation),
                              'training_supported_budgets': training_support,
                              'normalizer_fit_ids': preprocessing['fit_comparison_ids'],
                              'centered_training_feature_rank': int(np.linalg.matrix_rank(raw - raw.mean(axis=0))),
                              'constant_training_feature_columns': np.where(np.all(raw == raw[0], axis=0))[0].tolist(),
                              'max_numpy_torch_probability_difference': float(np.max(np.abs(actual - expected))),
                              'same_machine_repeat_bitwise_equal': repeated,
                              'preset_selection_diagnostics': [selection_diagnostic(expected, evaluated, training_support, t)
                                                               for t in (.5, .8, .95)]}
                    candidates.append(record)
                    for example, probability in zip(evaluated, expected):
                        prediction_records.append({'model': record['directory'], 'scope': record['evaluation_scope'],
                                                   'comparison_id': example.comparison_id,
                                                   'prompt_family_id': example.prompt_family_id,
                                                   'targets': list(example.targets), 'mask': list(example.mask),
                                                   'probabilities': probability.astype(float).tolist()})
                    if heldout is None and seed == seeds[0]:
                        overhead.append({'spec': spec, 'input_dimensions': int(raw.shape[1]),
                                         'model_parameter_count': sum(p.numel() for p in model.parameters()),
                                         'frozen_feature_bytes': sum(p.stat().st_size for p in feature_dir.iterdir()),
                                         'weights_npz_bytes': (directory / 'model.npz').stat().st_size,
                                         'timings': profile(model, restored_features, all_examples,
                                                           mean, std, repeats=profile_repeats)})
        summary = []
        for spec in specs:
            per_seed = []
            for seed in seeds:
                group = [c for c in candidates if c['spec'] == spec and c['seed'] == seed and c['heldout_families']]
                if not group:
                    continue
                n = sum(c['evaluation_metrics']['observed'] for c in group)
                per_seed.append({'seed': seed, 'observed_labels': n,
                                 'brier': sum(c['evaluation_metrics']['brier'] * c['evaluation_metrics']['observed'] for c in group) / n,
                                 'baseline_brier': sum(c['train_fitted_baseline_metrics']['brier'] * c['evaluation_metrics']['observed'] for c in group) / n,
                                 'failures_predicted_pass_at_0_5': sum(c['evaluation_metrics']['failures_predicted_pass_at_0_5'] for c in group)})
            summary.append({'spec': spec, 'exploratory_family_holdout_per_seed': per_seed,
                            'mean_brier': float(np.mean([s['brier'] for s in per_seed])) if per_seed else None,
                            'seed_std_brier': float(np.std([s['brier'] for s in per_seed])) if per_seed else None})
        report = {'schema_version': 1, 'label_protocol': protocol, 'source_sha256': source_hash,
                  'quality_team_protocol_approved': False, 'deployment_ready': False,
                  'final_model_selected': False, 'final_validation_test_complete': False,
                  'observations': len(rows), 'known_pass': sum(r['quality_pass'] is True for r in rows),
                  'known_fail': sum(r['quality_pass'] is False for r in rows),
                  'unknown': sum(r['quality_pass'] is None for r in rows),
                  'constant_always_pass_brier_on_reviewed_labels': sum(r['quality_pass'] is False for r in rows) / sum(r['quality_pass'] is not None for r in rows),
                  'known_comparisons': len(known), 'reviewed_prompt_families': families,
                  'training_config': asdict(TrainingConfig(seed=seeds[0], epochs=epochs)), 'seeds': list(seeds),
                  'epoch_selection': 'lowest_training_loss_only', 'threshold_selection': 'none_presets_only',
                  'cpu': {'torch_threads': 1, 'system': platform.system(), 'machine': platform.machine()},
                  'versions': {'python': platform.python_version(), 'torch': str(torch.__version__),
                               'numpy': np.__version__, 'pytest': version('pytest'), 'soundfile': version('soundfile')},
                  'embedding_sources': embedding_sources or {},
                  'feature_collision_audit': feature_collisions(known), 'candidates': candidates,
                  'feature_comparison': summary, 'overhead': overhead, 'skipped': skipped,
                  'saved_models': len(candidates),
                  'limitations': [
                      'User-authorized initial testing, not final quality-team protocol approval.',
                      'This exploratory run does not create independent train/validation/test partitions.',
                      'Exploratory leave-one-family-out results are not an untouched final benchmark.',
                      'Preset threshold diagnostics do not calibrate a deployable selection policy.',
                      'NFE proxy reductions are not measured end-to-end adaptive speech speedups.',
                      'Text-only features cannot distinguish identical text/patch inputs with different random outcomes.',
                      'Only Windows CPU execution is tested; no Mac execution is claimed.']}
        project = Path(__file__).resolve().parents[1]
        sources = ('experiments/partial_review.py', 'experiments/ablation_train.py',
                   'experiments/feature_sets.py', 'experiments/feature_bundle.py',
                   'experiments/train_predictor.py', 'models/mlp.py', 'features/embeddings.py',
                   'training/contracts.py', 'training/targets.py', 'training/train.py')
        report['code_sha256'] = {p: hashlib.sha256((project / p).read_bytes()).hexdigest() for p in sources}
        report['repository_base_commit'] = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=project, text=True).strip()
        write_json(output / 'report.json', report)
        with (output / 'predictions.jsonl').open('w', encoding='utf-8', newline='\n') as fp:
            for prediction in prediction_records:
                fp.write(json.dumps(prediction, allow_nan=False) + '\n')
        shutil.copy2(observations, output / 'source_observations.jsonl')
        return report
    finally:
        torch.set_num_threads(original_threads)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observations', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--features', default=','.join(DEFAULT_SPECS))
    parser.add_argument('--seeds', default='42,43,44')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--profile-repeats', type=int, default=1000)
    parser.add_argument('--static-embeddings', action='append', default=[], metavar='NAME=DIR')
    args = parser.parse_args(argv)
    embeddings, embedding_sources = {}, {}
    for value in args.static_embeddings:
        name, sep, directory = value.partition('=')
        if not sep or not name or name in embeddings:
            parser.error('--static-embeddings requires unique NAME=DIR entries')
        embeddings[name] = StaticEmbeddings.load(directory, name=name)
        source_manifest = Path(directory) / 'source_manifest.json'
        if source_manifest.exists():
            provenance = json.loads(source_manifest.read_text(encoding='utf-8'))
            for filename, digest in provenance['files'].items():
                if hashlib.sha256((Path(directory) / filename).read_bytes()).hexdigest() != digest:
                    parser.error('Embedding source hash mismatch: ' + filename)
            embedding_sources[name] = provenance
    report = run(args.observations, args.output, specs=tuple(args.features.split(',')),
                 seeds=tuple(int(s) for s in args.seeds.split(',')), epochs=args.epochs,
                 base_fitters=with_static_embeddings(embeddings), profile_repeats=args.profile_repeats,
                 embedding_sources=embedding_sources)
    print(json.dumps({'saved_models': report['saved_models'], 'known_pass': report['known_pass'],
                      'known_fail': report['known_fail'], 'unknown': report['unknown'],
                      'output': str(args.output), 'final_model_selected': False}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
