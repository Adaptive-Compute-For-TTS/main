"""Score newly generated full trajectories without borrowing old patch labels."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]


def prepare(benchmark):
    report = json.loads((benchmark / 'report.json').read_text(encoding='utf-8'))
    unique, summaries = {}, report['summary']
    for row in summaries:
        path = (benchmark / row['audio_path']).resolve()
        if not path.is_relative_to(benchmark.resolve()):
            raise ValueError('Benchmark audio path escapes run')
        samples, rate = sf.read(path, dtype='float32')
        if hashlib.sha256(samples.tobytes()).hexdigest() != row['audio_sha256']:
            raise ValueError('Original generated waveform changed')
        unique.setdefault(row['audio_sha256'], (path, samples, rate, row))
    return report, summaries, unique


def score(benchmark, output, backend, *, nisqa_source=None):
    benchmark, output = Path(benchmark).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError('Use a new scoring output directory')
    report, summaries, unique = prepare(benchmark)
    output.mkdir(parents=True)
    results = []
    texts = {(x['prompt_id'], x['seed']): x['text'] for x in report['identity']['cases']}
    if backend == 'asr':
        sys.path[:0] = [str(ROOT / 'wav-validation/src'), str(ROOT / 'quality-evals/speaker_sim')]
        from wav_validation import validate_wav
        from evaluate_run import QualityEvaluator
        import asr
        evaluator = QualityEvaluator()
        cache = {}
        for row in summaries:
            path, _, _, _ = unique[row['audio_sha256']]
            text = texts[(row['prompt_id'], row['seed'])]
            key = (row['audio_sha256'], text)
            if key not in cache:
                validation = validate_wav(str(path), num_patches=row['num_patches'],
                                           max_generate_length=report['identity']['max_patches'])
                cache[key] = {'validation': validation,
                              'asr': evaluator.evaluate(str(path), text, validation=validation)}
            results.append({'prompt_id': row['prompt_id'], 'seed': row['seed'], 'mode': row['mode'],
                            'audio_sha256': row['audio_sha256'], **cache[key], 'quality_pass': None})
        provenance = {'asr_settings': asr.ASR_SETTINGS,
                      'asr_source_sha256': hashlib.sha256(Path(asr.__file__).read_bytes()).hexdigest()}
    else:
        from quality_audit.nisqa import score_files
        from quality_audit.waveform import spectral_diagnostics, contour_features, compare_contours
        if nisqa_source is None:
            raise ValueError('The pinned NISQA source is required')
        nisqa = score_files([v[0] for v in unique.values()], nisqa_source, output / 'nisqa')
        features = {}
        for digest, (path, samples, rate, _) in unique.items():
            features[digest] = (spectral_diagnostics(samples, int(rate)), contour_features(samples, int(rate)))
        references = {(r['prompt_id'], r['seed']): r for r in summaries if r['mode'] == 'fixed_32'}
        for row in summaries:
            ref = references[(row['prompt_id'], row['seed'])]
            path, _, _, _ = unique[row['audio_sha256']]
            ref_path, _, _, _ = unique[ref['audio_sha256']]
            scores = nisqa['scores'][str(path)]
            ref_scores = nisqa['scores'][str(ref_path)]
            metrics = compare_contours(features[ref['audio_sha256']][1], features[row['audio_sha256']][1])
            # This is a mixed full-policy trajectory, not one changed target.
            metrics['aligned_start_320ms_log_mel_rmse_db'] = metrics.pop('aligned_target_context_log_mel_rmse_db')
            results.append({'prompt_id': row['prompt_id'], 'seed': row['seed'], 'mode': row['mode'],
                            'audio_sha256': row['audio_sha256'], 'scores': scores,
                            'tts_naturalness_delta': scores['tts_naturalness:mos_pred'] - ref_scores['tts_naturalness:mos_pred'],
                            'paired_acoustic_metrics': metrics, 'signal': features[row['audio_sha256']][0],
                            'quality_pass': None})
        provenance = {k: v for k, v in nisqa.items() if k not in ('scores', 'input_wav_file_sha256')}
        provenance['waveform_code_sha256'] = hashlib.sha256(Path(__file__).with_name('waveform.py').read_bytes()).hexdigest()
    provenance['scoring_script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result = {'experiment_unit': 'full_policy_trajectory', 'backend': backend,
              'generated_cases': len(summaries), 'unique_waveforms': len(unique),
              'new_human_reviews': 0, 'old_single_patch_labels_reused': False,
              'provenance': provenance, 'results': results}
    (output / 'scores.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'backend': backend, 'cases': len(results), 'unique_waveforms': len(unique), 'human_labels_created': 0}, indent=2))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend', choices=('asr', 'acoustic'), required=True)
    parser.add_argument('--nisqa-source', type=Path)
    args = parser.parse_args(argv)
    score(args.benchmark, args.output, args.backend, nisqa_source=args.nisqa_source)


if __name__ == '__main__':
    main()
