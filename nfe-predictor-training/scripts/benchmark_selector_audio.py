"""Controlled real-audio warm benchmark; separate GPU/dots.tts environment only."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import inspect
import json
from pathlib import Path
import platform
import statistics
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(ROOT / 'gpu-executor/src'))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--max-patches', type=int, default=100)
    args = parser.parse_args(argv)
    if args.output.exists() or args.repeats < 2:
        parser.error('Use a new output directory and at least two repeats')
    import numpy as np
    import soundfile as sf
    import torch
    from dots_tts.runtime import DotsTtsRuntime
    from adaptive_nfe.executor import Executor
    from training.pilot_capture import seed_all
    from training.policy_generation import generate_policy
    from training.predictor_bundle import PredictorBundle
    from generate_patch_pilot import load_pinned_runtime
    if not torch.cuda.is_available():
        raise RuntimeError('Use the separate working CUDA/ROCm collection environment')
    args.output = args.output.resolve()
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    predictor = PredictorBundle(args.bundle)
    source = PROJECT / 'datasets/patch_pilot_v1/initial_handoff/observations.training_v2.jsonl'
    rows = [json.loads(line) for line in source.read_text(encoding='utf-8').splitlines()]
    texts = {r['prompt_id']: r['text'] for r in rows}
    cases = [('p001', 42), ('p001', 43), ('p038', 42)]
    checkpoint = 'dots-studio/dots.tts-soar@2f9b3e18d70d670d4c701da2dc55ded5755815ce'
    identity = {'started_utc': datetime.now(timezone.utc).isoformat(), 'status': 'loading_runtime',
                'device': torch.cuda.get_device_name(0), 'torch': str(torch.__version__),
                'hip': torch.version.hip, 'cuda': torch.version.cuda, 'python': platform.python_version(),
                'precision': 'float16', 'optimized': False, 'checkpoint': checkpoint,
                'max_patches': args.max_patches, 'repeats': args.repeats,
                'cases': [{'prompt_id': p, 'seed': s, 'text': texts[p]} for p, s in cases],
                'runtime_code_sha256': hashlib.sha256(Path(inspect.getfile(DotsTtsRuntime)).read_bytes()).hexdigest(),
                'executor_code_sha256': hashlib.sha256(Path(inspect.getfile(Executor)).read_bytes()).hexdigest(),
                'benchmark_code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'source_observations_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'new_audio_human_reviewed': False, 'old_single_patch_labels_reused': False,
                'timing_scope': 'Synchronized end-to-end generate wall time; model loading, warmup, scoring and WAV I/O excluded'}
    write(args.output / 'job.json', identity)
    runtime = load_pinned_runtime(DotsTtsRuntime, model='dots-studio/dots.tts-soar',
                                  checkpoint_id=checkpoint, precision='float16',
                                  max_generate_length=args.max_patches)
    runtime.model._get_patch_encoder_inference()
    executor = Executor(runtime.model)
    trials, warmups = [], []

    def generate(pid, seed, mode, label):
        identity.update(status='generating', current_case=f'{pid}-seed{seed}', mode=mode, trial=label)
        write(args.output / 'job.json', identity)
        seed_all(seed)
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = generate_policy(runtime, predictor, mode=mode, text=texts[pid], executor=executor,
                                  prompt_audio_path=None, prompt_text=None, ode_method='euler',
                                  guidance_scale=1.2, speaker_scale=1.5)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        output = result['output']
        audio = output['audio'].detach().float().cpu().squeeze().numpy()
        if audio.ndim != 1 or not np.isfinite(audio).all():
            raise ValueError('Invalid actual generated waveform')
        directory = args.output / f'{pid}-seed{seed}' / mode / label
        directory.mkdir(parents=True)
        sf.write(directory / 'audio.wav', audio, int(output['sample_rate']), subtype='FLOAT')
        record = {'prompt_id': pid, 'text': texts[pid], 'seed': seed, 'mode': mode, 'trial': label,
                  'audio_path': (directory / 'audio.wav').relative_to(args.output).as_posix(),
                  'audio_sha256': hashlib.sha256(audio.tobytes()).hexdigest(),
                  'sample_rate': int(output['sample_rate']), 'audio_s': len(audio) / int(output['sample_rate']),
                  'wall_s': elapsed, 'real_time_factor': elapsed / (len(audio) / int(output['sample_rate'])),
                  'nfe_per_patch': result['nfe_per_patch'], 'emitted_nfe': sum(result['nfe_per_patch']),
                  'num_patches': len(result['nfe_per_patch']),
                  'at_patch_cap': len(result['nfe_per_patch']) >= args.max_patches,
                  'decisions': result['decisions'], 'quality_pass': None,
                  'label_scope': 'New full trajectory: no old single-patch listening labels applied'}
        write(directory / 'trace.json', record)
        print(f"{pid} seed={seed} {mode} {label}: {elapsed:.2f}s, {record['audio_s']:.2f}s audio, "
              f"{record['num_patches']} patches, {record['emitted_nfe']} emitted NFE", flush=True)
        return record

    try:
        for pid, seed in cases:
            for mode in ('fixed_32', 'fixed_4', 'adaptive'):
                warmups.append(generate(pid, seed, mode, 'warmup'))
            for repeat in range(args.repeats):
                # Alternate direction to reduce ordering/temperature confounding.
                order = ('fixed_32', 'adaptive', 'fixed_4') if repeat % 2 == 0 else ('fixed_4', 'adaptive', 'fixed_32')
                for mode in order:
                    trials.append(generate(pid, seed, mode, f'repeat-{repeat+1}'))
                    write(args.output / 'partial_trials.json', trials)
        summaries = []
        for pid, seed in cases:
            group = [r for r in trials if r['prompt_id'] == pid and r['seed'] == seed]
            baseline = statistics.median(r['wall_s'] for r in group if r['mode'] == 'fixed_32')
            ref_nfe = next(r['emitted_nfe'] for r in group if r['mode'] == 'fixed_32')
            reference_hash = next(r['audio_sha256'] for r in group if r['mode'] == 'fixed_32')
            for mode in ('fixed_32', 'adaptive', 'fixed_4'):
                runs = [r for r in group if r['mode'] == mode]
                hashes = {r['audio_sha256'] for r in runs}
                if len(hashes) != 1:
                    raise RuntimeError('Same-seed repeated generation was not deterministic')
                if pid == 'p038' and mode == 'adaptive' and next(iter(hashes)) != reference_hash:
                    raise RuntimeError('Reference-fallback audio differed from fixed32')
                median = statistics.median(r['wall_s'] for r in runs)
                summaries.append({'prompt_id': pid, 'seed': seed, 'mode': mode,
                                  'wall_s_median': median, 'wall_s_min': min(r['wall_s'] for r in runs),
                                  'wall_s_max': max(r['wall_s'] for r in runs),
                                  'speedup_vs_fixed32': baseline / median,
                                  'time_saved_fraction': 1 - median / baseline,
                                  'emitted_nfe_saved_fraction': 1 - runs[0]['emitted_nfe'] / ref_nfe,
                                  'emitted_nfe': runs[0]['emitted_nfe'], 'num_patches': runs[0]['num_patches'],
                                  'audio_s': runs[0]['audio_s'], 'at_patch_cap': any(r['at_patch_cap'] for r in runs),
                                  'repeated_waveform_hash_exact': True, 'quality_pass': None,
                                  'audio_path': runs[0]['audio_path'], 'audio_sha256': runs[0]['audio_sha256']})
        report = {'identity': identity, 'warmups': warmups, 'trials': trials, 'summary': summaries,
                  'limitations': ['Three case/seed pairs only, not a general hardware benchmark.',
                                  'Full adaptive trajectories have no human quality labels yet.',
                                  'p001 is a training prompt; p038 is an unseen-family fallback control.',
                                  'Generation lengths may change; speedup does not imply preserved content or quality.']}
        write(args.output / 'report.json', report)
        identity.update(status='complete', peak_allocated_vram_bytes=torch.cuda.max_memory_allocated(),
                        peak_reserved_vram_bytes=torch.cuda.max_memory_reserved())
        write(args.output / 'job.json', identity)
    except BaseException as exc:
        identity.update(status='failed', error=repr(exc))
        write(args.output / 'job.json', identity)
        raise


if __name__ == '__main__':
    main()
