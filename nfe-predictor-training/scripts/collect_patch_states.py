"""Replay reviewed reference trajectories and capture causal state features.

Labels stay in their original immutable JSONL. The sidecar is usable only after
exact waveform, reference trace, target state/noise and hidden-hash checks.
No candidate audio is newly labeled by this command. Separate TTS environment.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from features.patch_state import STATE_SCHEMA
from training.state_capture import StateObserver
from training.state_dataset import bind_states
from training.pilot_capture import generate_with_hooks
from scripts.generate_patch_pilot import load_pinned_runtime, verify_reference_equivalence


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_bytes((json.dumps(value, indent=2, allow_nan=False) + '\n').encode())


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def run(observations, audio_root, output, *, equivalence_mode='first'):
    import torch
    import soundfile as sf
    from dots_tts.runtime import DotsTtsRuntime
    from adaptive_nfe.executor import Executor
    from adaptive_nfe.ode import euler_integrate

    observations, audio_root, output = map(lambda p: Path(p).resolve(), (observations, audio_root, output))
    if equivalence_mode not in ('first','each'):
        raise ValueError('Unknown canonical equivalence scope')
    if output.exists():
        raise ValueError('Use a new capture directory; incomplete runs are retained for audit')
    rows = [json.loads(line) for line in observations.read_text(encoding='utf-8').splitlines() if line.strip()]
    known = [r for r in rows if r['quality_pass'] is not None]
    if not known:
        raise ValueError('No known listening outcomes to match')
    for row in known:
        review = row.get('manual_review') or {}
        if (review.get('listening_attested') is not True or review.get('listening_pass') != row['quality_pass']
                or row.get('review_verified') is not True or row.get('matched_context') is not True):
            raise ValueError('Require existing attested controlled listening labels')
        for field in ('anchor_state_hash', 'noise_hash', 'candidate_audio_sha256', 'reference_audio_sha256', 'experiment_id'):
            if review.get(field) != row.get(field):
                raise ValueError('Review identity differs from its observation')
        # Verify original reviewed assets before attempting any replay.
        for side in ('candidate', 'reference'):
            path = (audio_root / row[side + '_audio_path']).resolve()
            if not path.is_relative_to(audio_root):
                raise ValueError('Original audio path escapes supplied package')
            audio, sr = sf.read(path, dtype='float32')
            if hashlib.sha256(audio.tobytes()).hexdigest() != row[side + '_audio_sha256'] or sr != row[side + '_sample_rate']:
                raise ValueError('Original reviewed audio no longer matches')
    settings = known[0]['generation_config']
    for row in known:
        for field in ('checkpoint_id', 'precision', 'guidance_scale', 'speaker_scale', 'max_generate_length'):
            if row['generation_config'][field] != settings[field]:
                raise ValueError('Mixed generation settings need separate capture jobs')
    if settings.get('ref_audio_sha256') is not None:
        raise ValueError('This replay command requires the original unconditioned pilot')
    if not torch.cuda.is_available():
        raise RuntimeError('Exact GPU replay requires the original compatible GPU environment')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    output.mkdir(parents=True)
    progress = {'status': 'loading_model', 'source_sha256': sha(observations), 'state_feature_schema': STATE_SCHEMA,
                'started_utc': datetime.now(timezone.utc).isoformat(),
                'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                'torch': str(torch.__version__), 'numpy': np.__version__, 'hip': torch.version.hip,
                'cuda': torch.version.cuda, 'device': torch.cuda.get_device_name(0), 'cpu_threads': 1,
                'known_labels': len(known), 'human_labels_created': 0, 'runs': []}
    progress['canonical_equivalence_scope'] = equivalence_mode
    write(output / 'progress.json', progress)
    started = time.perf_counter()
    sidecar = []
    try:
        rt = load_pinned_runtime(DotsTtsRuntime, model=settings['model'], checkpoint_id=settings['checkpoint_id'],
                                 precision=settings['precision'], max_generate_length=settings['max_generate_length'])
        for field, cls in [('runtime_code_sha256', DotsTtsRuntime), ('model_code_sha256', type(rt.model)),
                           ('executor_code_sha256', Executor), ('ode_code_sha256', euler_integrate)]:
            if sha(inspect.getfile(cls)) != settings[field]:
                raise RuntimeError('Generation source changed since reviewed audio: ' + field)
        progress['status'] = 'capturing'
        write(output / 'progress.json', progress)
        groups = {}
        for row in known:
            groups.setdefault((row['prompt_id'], row['seed']), []).append(row)
        for (prompt, seed), group in sorted(groups.items()):
            print(f'Replaying {prompt} seed {seed}', flush=True)
            capture = StateObserver()
            result = generate_with_hooks(rt, text=group[0]['text'], seed=seed, reference_nfe=32,
                target_patch=None, target_nfe=None, prompt_audio_path=None,
                speaker_scale=settings['speaker_scale'], guidance_scale=settings['guidance_scale'], state_observer=capture)
            directory = output / f'{prompt}-seed{seed}'
            directory.mkdir()
            sf.write(directory / 'audio.wav', result['audio'], result['sample_rate'], subtype='FLOAT')
            trace = {k: v for k, v in result.items() if k != 'audio'}
            write(directory / 'trace.json', trace)
            np.savez_compressed(directory / 'hidden_last.npz', hidden=np.stack(capture.vectors))
            write(directory / 'captured_features.json', capture.records)
            old = read((audio_root / group[0]['reference_audio_path']).with_name('trace.json'))
            if (result['audio_sha256'] != group[0]['reference_audio_sha256']
                    or result['sample_rate'] != group[0]['reference_sample_rate']
                    or result['nfe_per_patch'] != old['nfe_per_patch']
                    or result['patches'] != old['patches']):
                raise RuntimeError(f'Exact original reference replay failed for {prompt}/{seed}; no labels attached')
            # One direct canonical check per process is sufficient for the hook
            # transparency test, as in the original pilot. EVERY run must still
            # exactly match its own original full waveform and complete trace.
            direct = not progress['runs'] or equivalence_mode == 'each'
            if direct:
                equivalence = verify_reference_equivalence(rt, result, seed=seed, text=group[0]['text'],
                    reference_nfe=32, ref_audio=None, guidance_scale=settings['guidance_scale'], speaker_scale=settings['speaker_scale'])
                canonical_evidence = f'{directory.name}/equivalence.json'
            else:
                equivalence = {'passed':True, 'scope':'Shared first-trajectory canonical hook check; exact original audio/trace replay for this trajectory',
                               'shared_canonical_evidence':canonical_evidence,
                               'current_original_reference_audio_sha256':result['audio_sha256']}
            write(directory / 'equivalence.json', equivalence)
            selected = {}
            for row in group:
                i = row['patch_index']
                captured, patch = capture.records[i], result['patches'][i]
                if any(patch[k] != row[k] for k in ('anchor_state_hash', 'noise_hash')):
                    raise RuntimeError('Reference state/noise differs from reviewed target')
                if captured['llm_hidden_hash'] != row['prepatch_llm_hidden_hash']:
                    raise RuntimeError('Reference LLM hidden differs from reviewed target')
                record = {key: row[key] for key in ('comparison_id', 'prompt_id', 'seed', 'patch_index',
                    'checkpoint_id', 'conditioning_id', 'anchor_state_hash', 'noise_hash', 'reference_audio_sha256')}
                record.update(captured, exact_reference_replay=True, canonical_equivalence=True,
                              direct_canonical_check=direct, canonical_evidence_file=canonical_evidence,
                              raw_hidden_file=f'{directory.name}/hidden_last.npz', raw_hidden_row=i,
                              original_reference_trace_sha256=sha((audio_root / row['reference_audio_path']).with_name('trace.json')))
                selected[row['comparison_id']] = record
            sidecar.extend(selected.values())
            progress['runs'].append({'prompt_id': prompt, 'seed': seed, 'audio_sha256': result['audio_sha256'],
                                     'patches': len(capture.records), 'reviewed_contexts': len(selected),
                                     'exact_reference_replay': True, 'canonical_equivalence': True})
            progress['runs'][-1]['direct_canonical_check'] = direct
            write(output / 'progress.json', progress)
            print(f'Exact audio/trace/state/noise and canonical check passed: {len(selected)} contexts', flush=True)
        bind_states(known, sidecar)
        (output / 'state_features.jsonl').write_bytes(''.join(json.dumps(r, allow_nan=False) + '\n' for r in sidecar).encode())
        progress.update(status='complete', captured_reviewed_contexts=len(sidecar),
                        elapsed_seconds=time.perf_counter() - started, known_labels_reusable=len(known))
        write(output / 'progress.json', progress)
        write(output / 'SHA256.json', {p.relative_to(output).as_posix(): sha(p) for p in sorted(output.rglob('*')) if p.is_file()})
        print(json.dumps(progress, indent=2), flush=True)
    except BaseException as exc:
        progress.update(status='failed', error=repr(exc), elapsed_seconds=time.perf_counter() - started,
                        labels_attached_to_failed_replays=0)
        write(output / 'progress.json', progress)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observations', type=Path, required=True)
    parser.add_argument('--audio-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--equivalence-mode', choices=('first','each'), default='first',
                        help='Canonical hook transparency once per process (default) or every run; original audio/trace must match on every run')
    args = parser.parse_args()
    run(args.observations, args.audio_root, args.output, equivalence_mode=args.equivalence_mode)


if __name__ == '__main__':
    main()
