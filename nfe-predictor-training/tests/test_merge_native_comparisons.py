import copy
import hashlib
import json

import numpy as np
import pytest
import soundfile as sf

from scripts.merge_native_comparisons import merge


def source_run(tmp_path, name):
    root = tmp_path / name
    root.mkdir()
    samples = np.zeros(160, dtype='float32')
    sf.write(root / 'clip.wav', samples, 16000, subtype='FLOAT')
    rows = []
    for mode, budget in [('fixed_32', 32), ('adaptive', 16), ('native_default_10', 10), ('fixed_4', 4)]:
        rows.append(dict(prompt_id=name, seed=42, mode=mode, quality_pass=None,
                         num_patches=2, nfe_per_patch=[budget]*2, emitted_nfe=budget*2,
                         physical_velocity_evaluations=budget*2, audio_path='clip.wav',
                         sample_rate=16000, audio_sha256=hashlib.sha256(samples.tobytes()).hexdigest()))
    report = dict(identity=dict(status='complete', native_defaults=['euler',10,1.2],
                  checkpoint_id='pinned-test-checkpoint', precision='float16', device='test', max_patches=100,
                  torch='test', hip='test', cases=[dict(prompt_id=name,seed=42,text='Test prompt.')]),
                  summary=rows)
    (root / 'report.json').write_text(json.dumps(report))
    return root, report


def test_merge_preserves_audio_and_original_provenance(tmp_path):
    first, _ = source_run(tmp_path, 'first')
    second, _ = source_run(tmp_path, 'second')
    output = tmp_path / 'merged'
    report = merge([first, second], output)
    assert len(report['identity']['cases']) == 2
    assert len(report['summary']) == 8
    assert report['identity']['new_quality_labels'] == 0
    assert report['identity']['max_patches'] == 100
    assert len(report['identity']['source_runs']) == 2
    assert all(row['quality_pass'] is None for row in report['summary'])
    # FLOAT WAVs can have different PEAK timestamps despite identical PCM.
    # Verify each preserved file against its own original source.
    sources = {'first': first, 'second': second}
    assert all((output / row['audio_path']).read_bytes() == (sources[row['prompt_id']] / 'clip.wav').read_bytes()
               for row in report['summary'])


@pytest.mark.parametrize('corruption', ['incomplete', 'checkpoint', 'missing_policy', 'duplicate_policy',
                                      'calls', 'quality', 'waveform', 'escape', 'dest_escape', 'empty_clip'])
def test_merge_rejects_incomplete_or_mismatched_evidence(tmp_path, corruption):
    first, _ = source_run(tmp_path, 'first')
    second, report = source_run(tmp_path, 'second')
    report = copy.deepcopy(report)
    if corruption == 'incomplete': report['identity']['status'] = 'generating'
    elif corruption == 'checkpoint': report['identity']['checkpoint_id'] = 'other'
    elif corruption == 'missing_policy': report['summary'].pop()
    elif corruption == 'duplicate_policy': report['summary'].append(report['summary'][0])
    elif corruption == 'calls': report['summary'][-1]['physical_velocity_evaluations'] += 1
    elif corruption == 'quality': report['summary'][0]['quality_pass'] = True
    elif corruption == 'waveform': report['summary'][0]['audio_sha256'] = 'bad'
    elif corruption == 'escape': report['summary'][0]['audio_path'] = '../first/clip.wav'
    elif corruption == 'dest_escape':
        report['identity']['cases'][0]['prompt_id'] = '../../escape'
        for row in report['summary']: row['prompt_id'] = '../../escape'
    elif corruption == 'empty_clip':
        report['summary'][-1].update(num_patches=0,nfe_per_patch=[],emitted_nfe=0,physical_velocity_evaluations=0)
    (second / 'report.json').write_text(json.dumps(report))
    with pytest.raises(ValueError):
        merge([first, second], tmp_path / 'invalid')
    assert not (tmp_path / 'invalid').exists()


def test_merge_rejects_duplicate_cases(tmp_path):
    source, _ = source_run(tmp_path, 'first')
    with pytest.raises(ValueError, match='Duplicate matched case'):
        merge([source, source], tmp_path / 'invalid')
