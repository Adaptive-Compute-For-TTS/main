"""Select and freeze a trained research candidate using existing CPU experiments.

Development family holdouts choose an epoch budget. They are not an untouched
final test. Actual protocol approval and validation are never inferred here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

import numpy as np
import torch

from experiments.partial_review import run, write_json
from features import FEATURE_NAMES, extract_features
from models.mlp import PatchNFEPredictor
from training.contracts import FEATURE_SCHEMA_VERSION
from training.predictor_bundle import DEFAULT_SELECTION_POLICY, PredictorBundle
from training.targets import build_targets, read_observations

PROJECT = Path(__file__).resolve().parents[1]


def build_candidate(observations, output, *, epoch_budgets=(20, 100, 300),
                    seeds=(42, 43, 44), profile_repeats=1000, version='v1'):
    if not isinstance(version,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',version):
        raise ValueError('Candidate version must be a safe filename tag')
    observations, output = Path(observations).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError('Use a new output directory; existing candidate releases are never overwritten')
    if not epoch_budgets or len(set(epoch_budgets)) != len(epoch_budgets):
        raise ValueError('Provide unique epoch budgets')
    if 42 not in seeds:
        raise ValueError('Seed 42 is fixed for the frozen model; seeds must include it')
    output.mkdir(parents=True)
    reports = []
    for epochs in epoch_budgets:
        directory = output / f'development-epochs-{epochs}'
        report = run(observations, directory, specs=('text5',), seeds=seeds, epochs=epochs,
                     profile_repeats=profile_repeats)
        score = report['feature_comparison'][0]
        reports.append({'epochs': epochs, 'mean_development_brier': score['mean_brier'],
                        'seed_std_development_brier': score['seed_std_brier'],
                        'per_seed': score['exploratory_family_holdout_per_seed'],
                        'directory': directory.name})
    choice = min(reports, key=lambda r: (r['mean_development_brier'], r['epochs']))
    chosen_study = output / choice['directory']
    directory = chosen_study / 'models/all-reviewed-train-only/spec-0-seed-42'
    bundle_name=f'NFE_Predictor_{version}_Candidate'
    bundle = output / bundle_name
    bundle.mkdir()
    for filename in ('model.npz', 'checkpoint.pt', 'metadata.json', 'preprocessing.json', 'history.json'):
        shutil.copy2(directory / filename, bundle / filename)
    source = read_observations(observations)
    examples = build_targets(source)
    known = [e for e in examples if any(e.mask)]
    raw = np.asarray([[*([extract_features(e.text)[name] for name in FEATURE_NAMES]), e.patch_index]
                      for e in known], dtype=np.float64)
    metadata = json.loads((bundle / 'metadata.json').read_text(encoding='utf-8'))
    metadata.update(model_version=f'watai-nfe-predictor-{version}-candidate',
                    candidate_selected=True, final_model_selected=False,
                    selection_method='lowest_mean_development_family_holdout_brier_then_fewer_epochs',
                    seed_selection='fixed_42_not_chosen_by_score',
                    feature_schema_version=FEATURE_SCHEMA_VERSION,
                    training_feature_range={'min': raw.min(axis=0).tolist(), 'max': raw.max(axis=0).tolist()},
                    probability_calibrated=False)
    prep = json.loads((bundle / 'preprocessing.json').read_text(encoding='utf-8'))
    prep.pop('feature_directory')
    prep['extractor'] = FEATURE_SCHEMA_VERSION
    write_json(bundle / 'metadata.json', metadata)
    write_json(bundle / 'preprocessing.json', prep)
    checkpoint = torch.load(bundle / 'checkpoint.pt', map_location='cpu', weights_only=True)
    checkpoint.update(metadata=metadata, preprocessing=prep)
    torch.save(checkpoint, bundle / 'checkpoint.pt')
    shutil.copy2(PROJECT / 'training/predictor_bundle.py', bundle / 'predict.py')
    write_json(bundle / 'selection_policy.json', DEFAULT_SELECTION_POLICY)
    (bundle / 'features').mkdir()
    for filename in ('__init__.py', 'basic.py', 'extractor.py'):
        shutil.copy2(PROJECT / 'features' / filename, bundle / 'features' / filename)
    shutil.copy2(PROJECT / 'requirements-cpu.txt', bundle / 'requirements-training.txt')
    (bundle / 'requirements-inference.txt').write_text('numpy==2.2.6\n', encoding='utf-8')
    (bundle / 'data').mkdir()
    shutil.copy2(observations, bundle / 'data/observations.training_v2.jsonl')
    for filename in ('human_review_evidence.csv', 'quality_protocol.initial_testing.json'):
        path = observations.with_name(filename)
        if path.exists():
            shutil.copy2(path, bundle / 'data' / filename)
    validation = {
        'status': 'research_candidate_not_final_quality_validation',
        'candidate_selected': True, 'deployment_ready': False, 'final_test_evaluated': False,
        'quality_team_protocol_approved': False, 'selected_epoch_budget': choice['epochs'],
        'selected_seed': 42, 'development_folds_used_for_selection': True,
        'development_comparisons': reports, 'source_sha256': hashlib.sha256(observations.read_bytes()).hexdigest(),
        'known_pass': sum(r['quality_pass'] is True for r in source),
        'known_fail': sum(r['quality_pass'] is False for r in source),
        'unknown': sum(r['quality_pass'] is None for r in source),
        'reviewed_prompt_families': sorted({e.prompt_family_id for e in known}),
        'quality_gate': {'passed': False, 'reasons': [
            'No independent final held-out evaluation has been performed.',
            'Final quality-team protocol approval is not recorded for this candidate.',
            'Development family holdouts used for candidate selection cannot be reported as a final test.']},
        'builder_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'code_base_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=PROJECT, text=True).strip(),
        'versions': json.loads((chosen_study / 'report.json').read_text(encoding='utf-8'))['versions'],
        'overhead': json.loads((chosen_study / 'report.json').read_text(encoding='utf-8'))['overhead'][0],
        'mac_execution_claimed': False,
    }
    write_json(bundle / 'validation.json', validation)
    source_arg=observations.relative_to(PROJECT).as_posix() if observations.is_relative_to(PROJECT) else str(observations)
    write_json(bundle / 'reproduce.json', {
        'repository': 'https://github.com/Adaptive-Compute-For-TTS/main',
        'branch': subprocess.check_output(['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=PROJECT, text=True).strip(),
        'command': f'python -m experiments.build_candidate --observations "{source_arg}" --output artifacts/candidate-new --version {version}',
        'epoch_budgets': list(epoch_budgets), 'seeds': list(seeds),
        'source_sha256': validation['source_sha256'],
        'cross_platform_bitwise_equality_claimed': False})
    (bundle / 'README.md').write_text('''# WatAI NFE Predictor __VERSION__: trained candidate

This package contains actual trained MLP weights and frozen preprocessing.
It is a research candidate, not a quality-validated final model. Read validation.json.
The development family folds were used to choose the epoch budget. They are not
an untouched final test. No listening judgments or protocol approvals were invented.

Inputs: character count, word count, punctuation count, digit count, average
word length, zero-based patch index. Architecture: 6 -> 64 -> 32 -> 9.
Hidden TTS states are not inputs. Only budgets 4/8/16/32 have observed labels.
Unknown labels and unsupported output heads are not treated as measured outcomes.

## Run without Torch, TTS or a GPU

Use Python 3.11; install requirements-inference.txt (NumPy 2.2.6 only).
From this directory:

```bash
python predict.py --prompt "The kettle is already on the stove." --patch-index 0
```

The default recommendation is reference NFE 32. Add --experimental to choose the
smallest supported budget above the preset --threshold (default .95) within the
recorded training feature ranges. These are uncalibrated research choices, not
a validated serving policy. --scores-only preserves the probability-only API.
outside_training_feature_range is a simple range diagnostic, not an OOD guarantee.
Tony can load model.npz and preprocessing.json with the existing numerical adapter.
No live patch-worker integration or production rollout is claimed.

## Reproduce training

Clone the recorded feature branch, follow CPU_SETUP.md, and run the command in
reproduce.json with the same observations. requirements-training.txt records the
Windows/Apple Silicon Python 3.11 environment. Source reviews are preserved under data/.
Mac wheel compatibility was reviewed, not executed; cross-platform bits may differ.

SHA256.json binds all files. Never change preprocessing without retraining.
checkpoint.pt is for CPU evaluation; inference uses model.npz without pickle.
'''.replace('__VERSION__',version), encoding='utf-8')
    write_json(bundle / 'SHA256.json', {
        p.relative_to(bundle).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(bundle.rglob('*')) if p.is_file()})
    runtime = PredictorBundle(bundle)
    restored = PatchNFEPredictor(**metadata['model_config'])
    restored.load_state_dict(checkpoint['model_state_dict'])
    restored.eval()
    maximum = 0.
    with torch.inference_mode():
        for example in examples:
            x = (runtime._raw(example.text, example.patch_index) - runtime.mean) / runtime.std
            expected = restored(torch.tensor(x, dtype=torch.float32)).sigmoid().numpy()
            actual = runtime.predict_proba(example.text, example.patch_index)
            np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)
            maximum = max(maximum, float(np.max(np.abs(actual - expected))))
    validation['export_verification'] = {'cases': len(examples), 'max_probability_difference': maximum}
    write_json(bundle / 'validation.json', validation)
    # Refresh after appending verification evidence.
    write_json(bundle / 'SHA256.json', {p.relative_to(bundle).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                       for p in sorted(bundle.rglob('*')) if p.is_file() and p.name != 'SHA256.json'})
    completed = subprocess.run([sys.executable, str(bundle / 'predict.py'), '--prompt', 'Hello, world!', '--patch-index', '0'],
                               cwd=bundle, capture_output=True, text=True, timeout=30)
    if completed.returncode:
        raise RuntimeError(completed.stderr)
    default_result = json.loads(completed.stdout)
    if default_result['nfe'] != 32 or default_result['selection_mode'] != 'reference_fallback':
        raise AssertionError('Unvalidated candidate did not use the reference default')
    # The standalone smoke may create __pycache__; only manifest-bound files go in the ZIP.
    archive = output / f'WATai_NFE_Predictor_{version}_Candidate.zip'
    manifest = json.loads((bundle / 'SHA256.json').read_text(encoding='utf-8'))
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for relative in sorted([*manifest, 'SHA256.json']):
            z.write(bundle / relative, f'{bundle_name}/{relative}')
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError('Candidate archive integrity failure')
    result = {'archive': str(archive), 'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
              'selected_epoch_budget': choice['epochs'], 'selected_seed': 42,
              'deployment_ready': False, 'validation': validation}
    write_json(output / 'release_report.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observations', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--version',default='v1',help='Safe filename tag for an immutable candidate version')
    args = parser.parse_args(argv)
    result = build_candidate(args.observations, args.output,version=args.version)
    print(json.dumps({k: v for k, v in result.items() if k != 'validation'}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
