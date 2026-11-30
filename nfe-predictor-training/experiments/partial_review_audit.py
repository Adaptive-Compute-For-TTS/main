"""Read-only automatic audio/cost audit; never generates listening labels.

Audio is optional for CPU training, but required to run this audit. Signal and
ASR evidence is reported separately from the source human review outcomes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.partial_review import write_json
from training.pilot import matching_prefix, stable_hash
from training.pilot_labels import QualityPolicy, provisional_label
from training.targets import read_observations


def signal_metrics(samples, sample_rate):
    samples = np.asarray(samples)
    if (samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all()
            or sample_rate <= 0):
        raise ValueError('Finite, nonempty mono audio with positive sample rate is required')
    frame_length = max(1, round(.02 * sample_rate))
    frames = len(samples) // frame_length
    frame_rms = np.sqrt(np.mean(samples[:frames * frame_length].reshape(frames, frame_length).astype(np.float64) ** 2, axis=1)) if frames else np.array([np.sqrt(np.mean(samples.astype(np.float64) ** 2))])
    tail = samples[-max(1, round(.16 * sample_rate)):].astype(np.float64)
    return {'duration_s': len(samples) / sample_rate,
            'peak_absolute': float(np.max(np.abs(samples))),
            'clipped_fraction': float(np.mean(np.abs(samples) >= .999)),
            'zero_fraction': float(np.mean(samples == 0)),
            'rms': float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))),
            'tail_160ms_rms': float(np.sqrt(np.mean(tail ** 2))),
            'max_adjacent_20ms_rms_change': float(np.max(np.abs(np.diff(frame_rms)))) if len(frame_rms) > 1 else 0.,
            'scope': 'Signal measurements only, not pronunciation/intonation/naturalness judgments'}


def cost_summary(records):
    groups = {}
    for budget in sorted({r['nfe'] for r in records}):
        group = [r for r in records if r['nfe'] == budget]
        reference = sum(r['reference_emitted_nfe'] for r in group)
        candidate = sum(r['candidate_emitted_nfe'] for r in group)
        groups[str(budget)] = {
            'observations': len(group), 'human_pass': sum(r['quality_pass'] is True for r in group),
            'human_fail': sum(r['quality_pass'] is False for r in group),
            'human_unknown': sum(r['quality_pass'] is None for r in group),
            'summed_reference_emitted_nfe': reference, 'summed_candidate_emitted_nfe': candidate,
            'aggregate_emitted_nfe_saved_fraction': 1 - candidate / reference,
            'target_patch_budget_saved_fraction': 1 - budget / 32,
            'scope': 'Actual emitted NFE counts for isolated interventions, not full adaptive-policy speedup'}
    return groups


def audit(observations, audio_root, output):
    observations, audio_root, output = Path(observations), Path(audio_root).resolve(), Path(output)
    if output.exists():
        raise ValueError('Use a new audit output directory')
    source_hash = hashlib.sha256(observations.read_bytes()).hexdigest()
    rows = read_observations(observations)
    cached, records = {}, []
    for row in rows:
        if stable_hash(row['generation_config']) != row['experiment_id']:
            raise ValueError('Experiment identity does not match the recorded configuration')
        pair = {}
        for side in ('reference', 'candidate'):
            path = (audio_root / row[side + '_audio_path']).resolve()
            if not path.is_relative_to(audio_root):
                raise ValueError('Audio path must remain inside the supplied review package')
            if path not in cached:
                samples, rate = sf.read(path, dtype='float32')
                trace = json.loads(path.with_name('trace.json').read_text(encoding='utf-8'))
                digest = hashlib.sha256(samples.tobytes()).hexdigest()
                if digest != trace['audio_sha256'] or rate != trace['sample_rate']:
                    raise ValueError('Original audio does not match its trace')
                cached[path] = (trace, digest, rate, signal_metrics(samples, rate))
            trace, digest, rate, signal = cached[path]
            if digest != row[side + '_audio_sha256'] or rate != row[side + '_sample_rate']:
                raise ValueError('Observation audio identity does not match the original WAV')
            pair[side] = {'trace': trace, 'signal': signal}
        reference, candidate = pair['reference']['trace'], pair['candidate']['trace']
        if matching_prefix(reference, candidate, row['patch_index']):
            raise ValueError('Candidate and reference did not start at matching state/noise')
        if candidate['nfe_per_patch'][row['patch_index']] != row['nfe']:
            raise ValueError('Candidate did not use the recorded target NFE')
        policy = QualityPolicy(**{**row['label_policy'], 'require_listening_review': False})
        automatic, reason = provisional_label(row, row['candidate_validation'], row['reference_validation'],
                                              row['candidate_quality'], row['reference_quality'], policy)
        records.append({'comparison_id': row['comparison_id'], 'prompt_id': row['prompt_id'],
                        'patch_index': row['patch_index'], 'seed': row['seed'], 'nfe': row['nfe'],
                        'quality_pass': row['quality_pass'], 'human_review_status': row['review_status'],
                        'human_notes': (row.get('manual_review') or {}).get('notes'),
                        'automatic_screen_outcome': automatic, 'automatic_screen_reason': reason,
                        'used_to_fill_human_label': False,
                        'reference_emitted_nfe': sum(reference['nfe_per_patch']),
                        'candidate_emitted_nfe': sum(candidate['nfe_per_patch']),
                        'reference_patches': reference['num_patches'], 'candidate_patches': candidate['num_patches'],
                        'reference_collection_time_s': reference['time_s'],
                        'candidate_collection_time_s': candidate['time_s'],
                        'reference_signal': pair['reference']['signal'], 'candidate_signal': pair['candidate']['signal']})
    failures = [r for r in records if r['quality_pass'] is False]
    summary = {'source_sha256': source_hash, 'observations': len(rows), 'unique_audio_files_verified': len(cached),
               'matched_state_noise_and_prefix_verified': True, 'audio_sample_hashes_verified': True,
               'quality_pass_labels_changed': 0, 'human_listening_performed_by_automation': False,
               'automatic_screen': {'pass': sum(r['automatic_screen_outcome'] is True for r in records),
                                    'fail': sum(r['automatic_screen_outcome'] is False for r in records),
                                    'unknown': sum(r['automatic_screen_outcome'] is None for r in records)},
               'actual_human_failures': failures, 'automatic_misses_of_known_human_failures': sum(r['automatic_screen_outcome'] is True for r in failures),
               'cost_by_budget': cost_summary(records),
               'limitations': ['Automatic ASR and signal validity do not establish perceptual quality.',
                               'Collection wall times include compilation/caching and are not controlled speed benchmarks.',
                               'The measured interventions do not validate chaining adaptive choices across patches.']}
    if hashlib.sha256(observations.read_bytes()).hexdigest() != source_hash:
        raise AssertionError('Source labels changed during read-only audit')
    output.mkdir(parents=True)
    write_json(output / 'collection_audit.json', summary)
    with (output / 'automatic_observation_audit.jsonl').open('w', encoding='utf-8', newline='\n') as fp:
        for record in records:
            fp.write(json.dumps(record, allow_nan=False) + '\n')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observations', type=Path, required=True)
    parser.add_argument('--audio-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    result = audit(args.observations, args.audio_root, args.output)
    print(json.dumps({k: v for k, v in result.items() if k not in ('actual_human_failures', 'cost_by_budget')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
