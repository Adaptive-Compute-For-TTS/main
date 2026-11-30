"""Combine completed native-budget runs without regenerating or relabeling audio."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import soundfile as sf

from scripts.benchmark_native_budgets import read, sha, write


MODES = {'fixed_32', 'adaptive', 'native_default_10', 'fixed_4'}
IDENTITY_FIELDS = ('native_defaults', 'checkpoint_id', 'precision', 'device', 'torch', 'hip', 'max_patches')


def merge(runs, output):
    output = Path(output)
    if output.exists():
        raise ValueError('Use a new merged output')
    cases, rows, sources, seen = [], [], [], set()
    identity = None
    # Validate every input before creating output; partial runs cannot be published.
    for directory in map(Path, runs):
        report = read(directory / 'report.json')
        current = report['identity']
        if current['status'] != 'complete':
            raise ValueError('Only completed native comparisons may be merged')
        if identity is None:
            identity = {key: current[key] for key in IDENTITY_FIELDS}
        elif any(current[key] != identity[key] for key in IDENTITY_FIELDS):
            raise ValueError('Native generation identity mismatch')
        expected = set()
        for case in current['cases']:
            key = case['prompt_id'], case['seed']
            if key in seen:
                raise ValueError('Duplicate matched case')
            seen.add(key)
            cases.append(case)
            expected.update((*key, mode) for mode in MODES)
        actual = [(r['prompt_id'], r['seed'], r['mode']) for r in report['summary']]
        if len(actual) != len(set(actual)) or set(actual) != expected:
            raise ValueError('Missing or duplicate policy rows')
        for row in report['summary']:
            if row['quality_pass'] is not None:
                raise ValueError('Listening verdicts require a separate reviewed export')
            dest = (output / f"{row['prompt_id']}-seed{row['seed']}" / row['mode'] / 'audio.wav').resolve()
            if not dest.is_relative_to(output.resolve()):
                raise ValueError('Destination escapes output')
            if (type(row['num_patches']) is not int or row['num_patches'] < 1
                    or any(type(n) is not int or n < 1 for n in row['nfe_per_patch'])
                    or len(row['nfe_per_patch']) != row['num_patches']
                    or sum(row['nfe_per_patch']) != row['emitted_nfe']):
                raise ValueError('Patch accounting mismatch')
            if row['mode'] in ('native_default_10', 'fixed_4'):
                budget = 10 if row['mode'] == 'native_default_10' else 4
                if (row['nfe_per_patch'] != [budget] * row['num_patches']
                        or row['physical_velocity_evaluations'] != row['emitted_nfe']):
                    raise ValueError('Native physical call count mismatch')
            audio = (directory / row['audio_path']).resolve()
            if not audio.is_relative_to(directory.resolve()):
                raise ValueError('Audio escapes source run')
            samples, rate = sf.read(audio, dtype='float32')
            if (hashlib.sha256(samples.tobytes()).hexdigest() != row['audio_sha256']
                    or rate != row['sample_rate']):
                raise ValueError('Source audio identity mismatch')
            rows.append((directory, row))
        sources.append({'path': str(directory), 'report_sha256': sha(directory / 'report.json'),
                        'identity': current})
    if identity is None:
        raise ValueError('No native runs supplied')
    output.mkdir(parents=True)
    summary = []
    for directory, row in rows:
        dest = output / f"{row['prompt_id']}-seed{row['seed']}" / row['mode'] / 'audio.wav'
        dest.parent.mkdir(parents=True)
        shutil.copyfile(directory / row['audio_path'], dest)
        summary.append({**row, 'audio_path': dest.relative_to(output).as_posix(),
                        'merged_source_report_sha256': sha(directory / 'report.json')})
    identity.update(status='complete', cases=cases, quality_only=True, repeats=1,
                    merger_source_sha256=sha(__file__),
                    source_runs=sources, new_quality_labels=0,
                    distilled_four_nfe_checkpoint_tested=False,
                    timing_scope='Audio and physical NFEs only; no relative wall-time claim')
    report = {'identity': identity, 'warmups': [], 'trials': summary, 'summary': summary,
              'limitations': ['Selected demonstration prompts, not population validation.',
                              'All full-policy listening outcomes remain unreviewed.',
                              'Frozen unseen prompts were not used to fit the model, but this is not a blinded quality study.',
                              'No relative timing or repeatability claim.',
                              'Separate distilled four-NFE checkpoint is not tested.']}
    write(output / 'report.json', report)
    write(output / 'job.json', identity)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = merge(args.runs, args.output)
    print(json.dumps({'cases': len(result['identity']['cases']), 'clips': len(result['summary'])}))
