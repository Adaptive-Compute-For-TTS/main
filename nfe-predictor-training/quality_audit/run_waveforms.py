"""Audit original audio and cache waveform/pitch diagnostics without relabeling."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf

from quality_audit.waveform import compare_contours, contour_features, spectral_diagnostics
from training.targets import read_observations


def run(observations, audio_root, output):
    observations, audio_root, output = Path(observations), Path(audio_root).resolve(), Path(output)
    rows = read_observations(observations)
    digest = hashlib.sha256(observations.read_bytes()).hexdigest()
    code_hash = hashlib.sha256(Path(__file__).with_name('waveform.py').read_bytes()).hexdigest()
    expected = {'source_sha256': digest, 'waveform_code_sha256': code_hash,
                'config': {'pitch_sr': 16000, 'pitch_fmin': 65, 'pitch_fmax': 500,
                           'pitch_hop': 320, 'pitch_frame': 1024, 'pitch_resolution': .2,
                           'pitch_probability_cutoff': .8, 'mel_bands': 40},
                'labels_changed': 0, 'purpose': 'Post-generation diagnostics only'}
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / 'run_identity.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != expected:
        raise ValueError('Existing waveform cache belongs to different source/code/config')
    manifest.write_text(json.dumps(expected, indent=2) + '\n', encoding='utf-8')
    cache = output / 'cache'
    cache.mkdir(exist_ok=True)
    unique = {}
    # First inspect the heard failures, then process the complete batch.
    ordered = sorted(rows, key=lambda r: r['quality_pass'] is not False)
    for row in ordered:
        for side in ('reference', 'candidate'):
            path = (audio_root / row[side + '_audio_path']).resolve()
            if not path.is_relative_to(audio_root):
                raise ValueError('Audio path escapes review package')
            entry = (row[side + '_audio_sha256'], row[side + '_sample_rate'])
            if path in unique and unique[path] != entry:
                raise ValueError('Inconsistent original audio identity')
            unique[path] = entry
    cached, start = {}, time.perf_counter()
    for i, (path, (sample_hash, sample_rate)) in enumerate(unique.items(), 1):
        value, rate = sf.read(path, dtype='float32')
        if rate != sample_rate or hashlib.sha256(value.tobytes()).hexdigest() != sample_hash:
            raise ValueError('Original WAV does not match observation sample hash')
        arrays_path, stats_path = cache / (sample_hash + '.npz'), cache / (sample_hash + '.json')
        if arrays_path.exists() and stats_path.exists():
            with np.load(arrays_path, allow_pickle=False) as stored:
                contours = {k: stored[k].copy() for k in stored.files}
            stats = json.loads(stats_path.read_text(encoding='utf-8'))
        else:
            stats = spectral_diagnostics(value, int(rate))
            contours = contour_features(value, int(rate))
            np.savez_compressed(arrays_path, **contours)
            stats_path.write_text(json.dumps(stats, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        cached[path] = (stats, contours)
        if i % 10 == 0 or i <= 4 or i == len(unique):
            print(f'Waveform/pitch audit {i}/{len(unique)}; {time.perf_counter()-start:.1f}s', flush=True)
    records = []
    for row in rows:
        ref_path = (audio_root / row['reference_audio_path']).resolve()
        cand_path = (audio_root / row['candidate_audio_path']).resolve()
        reference, ref_contour = cached[ref_path]
        candidate, cand_contour = cached[cand_path]
        metrics = compare_contours(ref_contour, cand_contour, patch_index=row['patch_index'])
        records.append({'comparison_id': row['comparison_id'], 'prompt_id': row['prompt_id'],
                        'seed': row['seed'], 'patch_index': row['patch_index'], 'nfe': row['nfe'],
                        'quality_pass': row['quality_pass'], 'review_status': row['review_status'],
                        'human_notes': (row.get('manual_review') or {}).get('notes'),
                        'reference_audio_sha256': row['reference_audio_sha256'],
                        'candidate_audio_sha256': row['candidate_audio_sha256'],
                        'reference_signal': reference, 'candidate_signal': candidate, 'paired_metrics': metrics,
                        'used_to_fill_missing_human_label': False})
    with (output / 'waveform_diagnostics.jsonl').open('w', encoding='utf-8', newline='\n') as fp:
        for record in records:
            fp.write(json.dumps(record, allow_nan=False) + '\n')
    if hashlib.sha256(observations.read_bytes()).hexdigest() != digest:
        raise AssertionError('Original human labels changed')
    summary = {**expected, 'observations': len(rows), 'original_wavs_verified': len(unique),
               'elapsed_s': time.perf_counter() - start,
               'human_failures': [r for r in records if r['quality_pass'] is False],
               'limitations': ['A pitch/spectral difference can be benign prosody; no threshold is scientifically validated here.',
                               'pYIN can make pitch/voicing errors; unvoiced/uncertain frames are excluded from pitch comparisons.',
                               'DTW reduces timing mismatch but can hide temporal errors; unconstrained fallbacks are flagged.']}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'observations': len(rows), 'original_wavs_verified': len(unique),
                      'elapsed_s': summary['elapsed_s'], 'labels_changed': 0}, indent=2))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observations', type=Path, required=True)
    parser.add_argument('--audio-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    run(args.observations, args.audio_root, args.output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
