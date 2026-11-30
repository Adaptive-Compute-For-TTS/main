"""Compare causal-state and text baselines using existing CPU MLP training.

Exact replay is mandatory. Preset epochs/cutoffs are development diagnostics;
there is no final quality-team approval, calibrated policy or untouched test.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
from itertools import product
from functools import partial
import json
from pathlib import Path
import platform
import shutil
import subprocess
import time

import numpy as np
import torch

from experiments.ablation_train import SplitArrays, fit_standardizer, train_mlp
from experiments.partial_review import _audit_known_reviews, metrics, selection_diagnostic
from experiments.train_predictor import _numpy_probabilities, _weights
from features.patch_state import STATE_NAMES, STATE_SCHEMA
from training.contracts import CANDIDATE_NFES
from training.state_dataset import STATE_INPUT_NAMES, bind_states, bind_solver_states,state_vector, fit_hidden_pca,feature_names
from features.solver_probe import PROBE_SCHEMA
from training.state_predictor import StatePredictor
from training.targets import read_observations, build_targets
from training.train import TrainingConfig
from models.mlp import PatchNFEPredictor
from models.linear import LinearBudgetPredictor
from training.state_checkpoint import load_state_checkpoint


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_bytes((json.dumps(value, indent=2, allow_nan=False) + '\n').encode())


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def run(observations, capture, output, *, seeds=(42, 43, 44), epochs=(20, 100),
        recipes=('text5', 'text+state', 'text+hidden-pca4'), methods=('mlp','small_mlp','logistic')):
    observations, capture, output = map(Path, (observations, capture, output))
    if output.exists():
        raise ValueError('Use a new experiment directory')
    manifest = json.loads((capture / 'SHA256.json').read_text(encoding='utf-8'))
    for name, digest in manifest.items():
        path = (capture / name).resolve()
        if not path.is_relative_to(capture.resolve()) or sha(path) != digest:
            raise ValueError('Capture evidence integrity mismatch')
    progress = json.loads((capture / 'progress.json').read_text(encoding='utf-8'))
    if progress['status'] != 'complete' or progress['source_sha256'] != sha(observations):
        raise ValueError('State capture is incomplete or belongs to other labels')
    rows = read_observations(observations)
    protocols = sorted({r['label_protocol'] for r in rows if r['quality_pass'] is not None})
    for protocol in protocols:
        _audit_known_reviews([r for r in rows if r['quality_pass'] is not None and r['label_protocol'] == protocol])
    indexed = bind_states(rows, read_rows(capture / 'state_features.jsonl'))
    if any(recipe.endswith('+probe') for recipe in recipes):
        indexed=bind_solver_states(rows,read_rows(capture/'state_features.jsonl'))
    examples = [e for e in build_targets(rows) if any(e.mask)]
    families = sorted({e.prompt_family_id for e in examples})
    if len(families) < 3 or not seeds or not epochs:
        raise ValueError('Need three reviewed families and explicit nonempty experiment settings')
    for seed in seeds:
        for count in epochs:
            TrainingConfig(seed=seed, epochs=count)
    output.mkdir(parents=True)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    models, predictions, overhead = [], [], []
    hidden_cache = {}
    def hidden(example):
        record = indexed[example.comparison_id]
        path = (capture / record['raw_hidden_file']).resolve()
        if not path.is_relative_to(capture.resolve()) or record['raw_hidden_file'] not in manifest:
            raise ValueError('Raw hidden is outside verified capture evidence')
        if path not in hidden_cache:
            with np.load(path, allow_pickle=False) as stored:
                hidden_cache[path] = stored['hidden'].copy()
        return hidden_cache[path][record['raw_hidden_row']]
    skipped=[]
    folds = [('all-reviewed-train-only', examples, examples)] + [
        (f'heldout-{family}', [e for e in examples if e.prompt_family_id != family],
         [e for e in examples if e.prompt_family_id == family]) for family in families]
    try:
        for fold, train, evaluation in folds:
            for recipe in recipes:
                projection = None
                if recipe.startswith('text+hidden-pca4'):
                    try:
                        projection = fit_hidden_pca(np.stack([hidden(e) for e in train]))
                    except ValueError as exc:
                        skipped.append({'fold':fold,'recipe':recipe,'reason':str(exc)})
                        continue
                def raw(group):
                    return np.stack([state_vector(e.text, e.patch_index, indexed[e.comparison_id]['state_features'], recipe=recipe,
                        hidden=hidden(e) if projection is not None else None, projection=projection,
                        probe_features=indexed[e.comparison_id].get('solver_probe_features')) for e in group])
                train_x = raw(train)
                mean, std = fit_standardizer(train_x)
                def arrays(group):
                    return SplitArrays((raw(group) - mean) / std, np.asarray([e.targets for e in group]),
                                       np.asarray([e.mask for e in group]))
                a, b = arrays(train), arrays(evaluation)
                supported = [n for i, n in enumerate(CANDIDATE_NFES) if a.m[:, i].sum()]
                for count in epochs:
                    for seed, method in product(seeds, methods):
                        factory = {'mlp':PatchNFEPredictor,
                                   'small_mlp':partial(PatchNFEPredictor,hidden_dims=(8,4)),
                                   'logistic':LinearBudgetPredictor}[method]
                        config = TrainingConfig(seed=seed, epochs=count, weight_decay=0. if method=='mlp' else .01)
                        history = []
                        # Epoch selection uses training loss only, never held-out labels.
                        model = train_mlp(a, a, config, history=history, model_factory=factory)
                        directory = output / 'models' / fold / f'{recipe}-{method}-epochs{count}-seed{seed}'
                        directory.mkdir(parents=True)
                        weights = _weights(model)
                        np.savez(directory / 'model.npz', **{f'{k}{i}': v for i, pair in enumerate(weights) for k, v in zip(('W', 'b'), pair)})
                        names = feature_names(recipe)
                        prep = {'feature_names': names, 'hidden_projection':projection,
                                'mean': mean.tolist(), 'std': std.tolist(), 'min': train_x.min(axis=0).tolist(),
                                'max': train_x.max(axis=0).tolist(), 'fit_comparison_ids': [e.comparison_id for e in train],
                                'fit_split': 'train'}
                        metadata = {'state_feature_schema': STATE_SCHEMA, 'recipe': recipe,
                                    'method':method,'hidden_dims':{'mlp':[64,32],'small_mlp':[8,4],'logistic':[]}[method],
                                    'training_checkpoint_ids':sorted({r['checkpoint_id'] for r in rows if r['quality_pass'] is not None}),
                                    'training_precisions':sorted({r['generation_config']['precision'] for r in rows if r['quality_pass'] is not None}),
                                    'input_dim': int(train_x.shape[1]), 'budgets': list(CANDIDATE_NFES),
                                    'training_supported_budgets': supported, 'training_config': asdict(config),
                                    'train_families': sorted({e.prompt_family_id for e in train}),
                                    'heldout_families': sorted({e.prompt_family_id for e in evaluation} - {e.prompt_family_id for e in train}),
                                    'epoch_selection': 'lowest_training_loss', 'source_sha256': sha(observations),
                                    'capture_sidecar_sha256': sha(capture / 'state_features.jsonl'),
                                    'label_protocols': protocols, 'quality_team_protocol_approved': False,
                                    'deployment_ready': False, 'final_test_evaluated': False}
                        if recipe.endswith('+probe'):metadata['solver_probe_schema']=PROBE_SCHEMA
                        write(directory / 'metadata.json', metadata);write(directory / 'preprocessing.json', prep)
                        write(directory / 'history.json', history)
                        torch.save({'model_state_dict': model.state_dict(), 'metadata': metadata,
                                    'preprocessing': prep}, directory / 'checkpoint.pt')
                        write(directory / 'SHA256.json', {p.name: sha(p) for p in directory.iterdir() if p.is_file()})
                        restored = StatePredictor(directory)
                        with torch.no_grad():
                            expected = model(b.tensors()[0]).sigmoid().numpy()
                            train_p = model(a.tensors()[0]).sigmoid().numpy()
                            reloaded,_,_=load_state_checkpoint(directory/'checkpoint.pt')
                            if not np.array_equal(reloaded(b.tensors()[0]).sigmoid().numpy(),expected):
                                raise AssertionError('State checkpoint reload changed predictions')
                        actual = _numpy_probabilities(weights, b.x)
                        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)
                        for e, p in zip(evaluation, actual):
                            returned = restored.score(e.text, e.patch_index, indexed[e.comparison_id]['state_features'],
                                                      hidden=hidden(e) if projection is not None else None,
                                                      probe_features=indexed[e.comparison_id].get('solver_probe_features'))
                            np.testing.assert_allclose([returned['pass_probabilities'][str(n)] for n in supported],
                                                       [p[CANDIDATE_NFES.index(n)] for n in supported], atol=1e-12)
                        base = ((a.y*a.m).sum(axis=0)+1)/(a.m.sum(axis=0)+2)
                        baseline = np.broadcast_to(base, b.y.shape)
                        repeated = None
                        if fold == 'all-reviewed-train-only' and seed == seeds[0]:
                            repeat = train_mlp(a, a, config, model_factory=factory)
                            repeated = all(torch.equal(v, repeat.state_dict()[k]) for k,v in model.state_dict().items())
                            assert repeated
                        record = {'directory': directory.relative_to(output).as_posix(), 'fold': fold, 'recipe': recipe,
                                  'method':method,
                                  'seed': seed, 'epochs': count, 'input_dim': int(train_x.shape[1]),
                                  'train_families': metadata['train_families'], 'heldout_families': metadata['heldout_families'],
                                  'normalizer_fit_ids': prep['fit_comparison_ids'],
                                  'train_metrics': metrics(train_p, a), 'evaluation_metrics': metrics(expected, b),
                                  'train_fitted_baseline_metrics': metrics(baseline, b),
                                  'same_machine_repeat_bitwise_equal': repeated,
                                  'checkpoint_reload_exact':True,
                                  'max_numpy_torch_probability_difference': float(np.max(np.abs(actual-expected))),
                                  'preset_selection_diagnostics': [selection_diagnostic(expected, evaluation, supported, t) for t in (.5,.75,.95)]}
                        models.append(record)
                        for e, p in zip(evaluation, actual):
                            predictions.append({'model': record['directory'], 'comparison_id': e.comparison_id,
                                                'prompt_family_id': e.prompt_family_id, 'patch_index': e.patch_index,
                                                'targets': list(e.targets), 'mask': list(e.mask), 'probabilities': p.tolist()})
                        if fold == 'all-reviewed-train-only' and seed == seeds[0] and count == epochs[0]:
                            times=[]
                            e=evaluation[0];features=indexed[e.comparison_id]['state_features']
                            hidden_value=hidden(e) if projection is not None else None
                            for i in range(1020):
                                started=time.perf_counter_ns();restored.score(e.text,e.patch_index,features,hidden=hidden_value,
                                    probe_features=indexed[e.comparison_id].get('solver_probe_features'))
                                if i>=20:times.append((time.perf_counter_ns()-started)/1e6)
                            overhead.append({'recipe':recipe,'method':method,'scope':'CPU summary-features+normalization+NumPy forward; excludes GPU state transfer',
                                             'median_ms':float(np.median(times)),'p95_ms':float(np.quantile(times,.95))})
        summaries=[]
        for recipe in recipes:
            for count, method in product(epochs, methods):
                by_seed=[]
                for seed in seeds:
                    group=[r for r in models if r['recipe']==recipe and r['epochs']==count and r['seed']==seed and r['method']==method and r['heldout_families']]
                    if not group:continue
                    n=sum(r['evaluation_metrics']['observed'] for r in group)
                    by_seed.append({'seed':seed,'labels':n,'brier':sum(r['evaluation_metrics']['brier']*r['evaluation_metrics']['observed'] for r in group)/n,
                                    'failures_predicted_pass_at_0_5':sum(r['evaluation_metrics']['failures_predicted_pass_at_0_5'] for r in group),
                                    'passes_predicted_fail_at_0_5':sum(r['evaluation_metrics']['passes_predicted_fail_at_0_5'] for r in group)})
                if not by_seed:continue
                summaries.append({'recipe':recipe,'method':method,'epochs':count,'mean_brier':float(np.mean([r['brier'] for r in by_seed])),
                                  'seed_std_brier':float(np.std([r['brier'] for r in by_seed])),'by_seed':by_seed})
        collision_groups={}
        for e in examples:
            key=tuple(state_vector(e.text,e.patch_index,indexed[e.comparison_id]['state_features']))
            collision_groups.setdefault(key,[]).append(e)
        conflicts=[]
        for group in collision_groups.values():
            for i,nfe in enumerate(CANDIDATE_NFES):
                observed=[e for e in group if e.mask[i]]
                if len({e.targets[i] for e in observed})>1:
                    conflicts.append({'nfe':nfe,'comparison_ids':[e.comparison_id for e in observed],
                                      'outcomes':[bool(e.targets[i]) for e in observed]})
        report={'schema':'patch-state-experiment-v1','state_feature_schema':STATE_SCHEMA,
                'source_sha256':sha(observations),'capture_sidecar_sha256':sha(capture/'state_features.jsonl'),
                'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                'source_dirty':bool(subprocess.check_output(['git','status','--porcelain'],text=True).strip()),
                'known_contexts':len(examples),'known_labels':sum(sum(e.mask) for e in examples),
                'families':families,'saved_models':len(models),'comparison':summaries,'models':models,
                'skipped':skipped,
                'identical_state_input_conflicts':conflicts,'overhead':overhead,
                'collision_scope':'Text plus LLM summary inputs; solver probe variants additionally observe initial noise and velocity',
                'versions':{'python':platform.python_version(),'torch':str(torch.__version__),'numpy':np.__version__},
                'evaluation_scope':'Exploratory leave-one-family-out development; these families have been inspected previously, not an untouched test',
                'epoch_selection':'lowest training loss, preset epoch limits; no held-out threshold selection',
                'thresholds_calibrated':False,'final_model_selected':False,'deployment_ready':False,
                'quality_team_protocol_approved':False,'human_labels_created':0,
                'state_features_available_before_target_solver':True,
                'target_noise_used_as_input':any(recipe.endswith('+probe') for recipe in recipes),
                'probe_feature_stage':'After common t=0 evaluation, before first integration update; evaluation reused'}
        write(output/'report.json',report)
        (output/'predictions.jsonl').write_bytes(''.join(json.dumps(r,allow_nan=False)+'\n' for r in predictions).encode())
        shutil.copyfile(capture/'state_features.jsonl',output/'state_features.jsonl')
        return report
    finally:
        torch.set_num_threads(threads)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('observations','capture','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--seeds',default='42,43,44');parser.add_argument('--epochs',default='20,100')
    parser.add_argument('--recipes',default='text5,text+state,text+hidden-pca4')
    parser.add_argument('--methods',default='mlp,small_mlp,logistic')
    a=parser.parse_args()
    result=run(a.observations,a.capture,a.output,seeds=tuple(map(int,a.seeds.split(','))),epochs=tuple(map(int,a.epochs.split(','))),recipes=tuple(a.recipes.split(',')),methods=tuple(a.methods.split(',')))
    print(json.dumps({'saved_models':result['saved_models'],'comparison':result['comparison']},indent=2))


if __name__=='__main__':main()
