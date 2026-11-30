"""Add an explicit experimental NFE decision layer without changing trained weights."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from training.predictor_bundle import DEFAULT_SELECTION_POLICY, PredictorBundle

PROJECT = Path(__file__).resolve().parents[1]


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def upgrade(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError('Use a new output directory; published model versions are immutable')
    report = json.loads((source / 'release_report.json').read_text(encoding='utf-8'))
    archive_path = (source / report['archive']).resolve()
    if not archive_path.is_relative_to(source):
        raise ValueError('Source archive path escapes its release directory')
    if hashlib.sha256(archive_path.read_bytes()).hexdigest() != report['archive_sha256']:
        raise ValueError('Original model archive hash mismatch')
    output.mkdir(parents=True)
    bundle = output / 'NFE_Predictor_v1_1_Candidate'
    bundle.mkdir()
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise ValueError('Original model archive is corrupted')
        for entry in archive.infolist():
            parts = Path(entry.filename).parts
            if not parts or parts[0] != 'NFE_Predictor_v1_Candidate':
                raise ValueError('Unexpected source archive layout')
            target = (bundle / Path(*parts[1:])).resolve()
            if not target.is_relative_to(bundle):
                raise ValueError('Archive member escapes bundle')
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(entry))
    before = {name: hashlib.sha256((bundle / name).read_bytes()).hexdigest()
              for name in ('model.npz', 'checkpoint.pt', 'preprocessing.json')}
    metadata = json.loads((bundle / 'metadata.json').read_text(encoding='utf-8'))
    metadata.update(bundle_version='v1.1-experimental-selector', selection_policy_version='experimental-threshold-v1')
    _write(bundle / 'metadata.json', metadata)
    _write(bundle / 'selection_policy.json', DEFAULT_SELECTION_POLICY)
    (bundle / 'predict.py').write_bytes((PROJECT / 'training/predictor_bundle.py').read_bytes())
    validation = json.loads((bundle / 'validation.json').read_text(encoding='utf-8'))
    validation['selection_policy'] = {**DEFAULT_SELECTION_POLICY, 'implemented': True,
                                      'human_labels_changed': 0, 'weights_retrained': False}
    _write(bundle / 'validation.json', validation)
    reproduction = json.loads((bundle / 'reproduce.json').read_text(encoding='utf-8'))
    reproduction['add_selection_policy_command'] = (
        'python -m experiments.add_selection_policy --source model_artifacts/v1_candidate --output artifacts/selector-new')
    _write(bundle / 'reproduce.json', reproduction)
    (bundle / 'README.md').write_text('''# WatAI NFE predictor v1.1: experimental selector

The trained 100-epoch/seed-42 weights and preprocessing are unchanged from v1.
This version adds the NFE decision step. It does not improve probability
calibration, add labels or pass the outstanding final quality gate.

With Python 3.11 and NumPy 2.2.6, from this extracted folder:

```bash
python predict.py --prompt "The kettle is already on the stove." --patch-index 0
python predict.py --prompt "The kettle is already on the stove." --patch-index 0 --experimental
```

The first command returns reference NFE 32 because adaptive selection has not
been validated. The second returns NFE 4: the smallest supported budget whose
uncalibrated pass estimate exceeds the preset 0.95 cutoff. --threshold changes
that experimental cutoff; it is not a 95% quality guarantee. Inputs outside the
recorded feature ranges, or no qualifying budget, fall back to reference NFE 32.
Reference NFE 32 itself is not a guarantee of acceptable speech.

```python
from predict import PredictorBundle
model = PredictorBundle(".")
result = model.recommend("The kettle is already on the stove.", 0, experimental=True)
print(result["nfe"], result["reason"])
```

Only 4/8/16/32 have observed labels. Unsupported heads cannot be selected. The
recommendation is for a target patch; full-utterance adaptive quality is untested.
score() and --scores-only retain the old probability-only API. recommend() and
the default CLI return an integer nfe/recommended_nfe plus the selection reason.

The model still has only 27 Pass and two Fail labels from two prompt families.
Unknown labels remain unknown. deployment_ready and threshold_calibrated remain
false. No live worker integration, quality guarantee or Mac execution is claimed.
See validation.json, selection_policy.json and the branch's updated policy report.
''', encoding='utf-8')
    after = {name: hashlib.sha256((bundle / name).read_bytes()).hexdigest() for name in before}
    if before != after:
        raise AssertionError('Adding a policy changed the trained model or preprocessing')
    _write(bundle / 'SHA256.json', {p.relative_to(bundle).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in sorted(bundle.rglob('*')) if p.is_file() and p.name != 'SHA256.json'})
    runtime = PredictorBundle(bundle)
    default = runtime.recommend('The kettle is already on the stove.', 0)
    experimental = runtime.recommend('The kettle is already on the stove.', 0, experimental=True)
    if default['nfe'] != 32 or experimental['nfe'] != 4:
        raise AssertionError('Actual model policy smoke differs from recorded behavior')
    archive = output / 'WATai_NFE_Predictor_v1_1_Candidate.zip'
    manifest = json.loads((bundle / 'SHA256.json').read_text(encoding='utf-8'))
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for relative in sorted([*manifest, 'SHA256.json']):
            z.write(bundle / relative, bundle.name + '/' + relative)
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError('Updated archive integrity failure')
    result = {'bundle_version': 'v1.1-experimental-selector', 'archive': archive.name,
              'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
              'source_archive_sha256': report['archive_sha256'],
              'unchanged_model_and_preprocessing_sha256': before,
              'default_example': default, 'experimental_example': experimental,
              'weights_retrained': False, 'human_labels_changed': 0,
              'deployment_ready': False, 'threshold_calibrated': False}
    _write(output / 'release_report.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    result = upgrade(args.source, args.output)
    print(json.dumps({k: result[k] for k in ('archive', 'archive_sha256', 'weights_retrained', 'human_labels_changed')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
