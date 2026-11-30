"""Join independent audio diagnostics with actual reviews; export plots and ranks.

Ranks and AUROC are post-hoc descriptions of a tiny, correlated reviewed sample.
This module neither approves a protocol nor creates new training labels.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from training.targets import read_observations


def ranking_auc(rows, metric):
    eligible = [r for r in rows if r['quality_pass'] is not None and r['nfe'] != 32
                and isinstance(r['diagnostics'].get(metric), (int, float))
                and np.isfinite(r['diagnostics'][metric])]
    failures = [r['diagnostics'][metric] for r in eligible if r['quality_pass'] is False]
    passes = [r['diagnostics'][metric] for r in eligible if r['quality_pass'] is True]
    auc = (float(np.mean([float(a > b) + .5 * float(a == b) for a in failures for b in passes]))
           if failures and passes else None)
    return {'metric': metric, 'posthoc_failure_ranking_auroc': auc,
            'known_noncontrol_observations': len(eligible), 'fail': len(failures), 'pass': len(passes),
            'threshold_selected': False, 'independent_validation': False}


def _failure_plot(row, original, audio_root, waveform_dir, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 2, figsize=(12, 10), constrained_layout=True)
    loaded, peak, rms_peak = {}, 0., 0.
    for column, side in enumerate(('reference', 'candidate')):
        path = (audio_root / original[side + '_audio_path']).resolve()
        value, sr = sf.read(path, dtype='float32')
        digest = original[side + '_audio_sha256']
        with np.load(waveform_dir / 'cache' / (digest + '.npz'), allow_pickle=False) as stored:
            contour = {k: stored[k].copy() for k in stored.files}
        loaded[side] = contour
        peak = max(peak, float(np.abs(value).max()))
        rms_peak = max(rms_peak, float(contour['rms'].max()))
        times = np.arange(len(value)) / sr
        axes[0, column].plot(times[::48], value[::48], linewidth=.55)
        axes[0, column].axvspan(.16 * original['patch_index'], .16 * (original['patch_index'] + 1), alpha=.15, color='orange')
        axes[0, column].set(title=f'{side}: {len(value)/sr:.2f} s', ylabel='Amplitude')
        image = axes[1, column].imshow(contour['log_mel'], origin='lower', aspect='auto',
                               extent=(0, contour['times'][-1], 0, 40), vmin=-80, vmax=15, cmap='magma')
        axes[1, column].set(ylabel='Mel band', title='Log-mel power (shared color scale)')
        pitch = np.where(contour['voiced'], contour['pitch'], np.nan)
        axes[2, column].plot(contour['times'], pitch, linewidth=1)
        axes[2, column].set(ylim=(60, 500), ylabel='Estimated F0 (Hz)', title='pYIN voiced contour; gaps = unvoiced')
        axes[3, column].plot(contour['times'], contour['rms'])
        axes[3, column].axvspan(max(0., contour['times'][-1] - .4), contour['times'][-1], color='red', alpha=.1)
        axes[3, column].set(ylabel='Frame RMS', xlabel='Time (s)', title='Energy envelope; ending 400 ms shaded')
    for column in range(2):
        axes[0, column].set_ylim(-max(peak * 1.05, .01), max(peak * 1.05, .01))
        axes[3, column].set_ylim(0, max(rms_peak * 1.05, .01))
    fig.colorbar(image, ax=axes[1, :].tolist(), label='Log-mel power (dB)', shrink=.8)
    fig.suptitle(f"Human Fail: {original['prompt_id']} / seed {original['seed']} / patch {original['patch_index']} / NFE {original['nfe']}\n"
                 f"Reviewer note: {row['human_notes']}. Curves are diagnostics, not listening judgments.")
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def summarize(observations, audio_root, nisqa_scores, waveform_dir, output):
    observations, audio_root = Path(observations), Path(audio_root).resolve()
    nisqa_scores, waveform_dir, output = Path(nisqa_scores), Path(waveform_dir), Path(output)
    if output.exists():
        raise ValueError('Use a new summary output directory')
    source = read_observations(observations)
    source_hash = hashlib.sha256(observations.read_bytes()).hexdigest()
    identity = json.loads((waveform_dir / 'run_identity.json').read_text(encoding='utf-8'))
    if identity['source_sha256'] != source_hash:
        raise ValueError('Waveform results belong to different observations')
    nisqa = json.loads(nisqa_scores.read_text(encoding='utf-8'))
    if 'input_wav_file_sha256' not in nisqa:
        raise ValueError('Use the NISQA run with verified input WAV file hashes')
    waveforms = {(r['comparison_id'], r['nfe']): r for r in
                 (json.loads(line) for line in (waveform_dir / 'waveform_diagnostics.jsonl').read_text(encoding='utf-8').splitlines())}
    records = []
    checked = set()
    for original in source:
        waveform = waveforms[(original['comparison_id'], original['nfe'])]
        for side in ('reference', 'candidate'):
            path = (audio_root / original[side + '_audio_path']).resolve()
            if not path.is_relative_to(audio_root):
                raise ValueError('Audio path escapes review package')
            if path not in checked:
                if hashlib.sha256(path.read_bytes()).hexdigest() != nisqa['input_wav_file_sha256'][str(path)]:
                    raise ValueError('Audio changed since NISQA scoring')
                checked.add(path)
            if waveform[side + '_audio_sha256'] != original[side + '_audio_sha256']:
                raise ValueError('Waveform/source audio identities disagree')
        ref = nisqa['scores'][str((audio_root / original['reference_audio_path']).resolve())]
        cand = nisqa['scores'][str((audio_root / original['candidate_audio_path']).resolve())]
        diagnostics = dict(waveform['paired_metrics'])
        for column in ref:
            diagnostics['reference_minus_candidate:' + column] = ref[column] - cand[column]
        record = {'comparison_id': original['comparison_id'], 'prompt_id': original['prompt_id'],
                  'seed': original['seed'], 'patch_index': original['patch_index'], 'nfe': original['nfe'],
                  'quality_pass': original['quality_pass'], 'review_status': original['review_status'],
                  'human_notes': (original.get('manual_review') or {}).get('notes'),
                  'reference_scores': ref, 'candidate_scores': cand, 'diagnostics': diagnostics,
                  'reference_intelligibility_screen_usable': bool(original['reference_validation']['ok']
                      and original['reference_quality']['wer'] <= .1 and original['reference_quality']['cer'] <= .1),
                  'new_listening_label_created': False}
        records.append(record)
    metrics = [
        'reference_minus_candidate:tts_naturalness:mos_pred',
        'reference_minus_candidate:transmitted_speech_dimensions:mos_pred',
        'reference_minus_candidate:transmitted_speech_dimensions:dis_pred',
        'aligned_log_mel_rmse_db', 'aligned_active_log_mel_rmse_db',
        'aligned_ending_400ms_log_mel_rmse_db', 'aligned_pitch_error_semitones_p95',
        'aligned_voicing_disagreement_fraction']
    ranking = [ranking_auc(records, metric) for metric in metrics]
    output.mkdir(parents=True)
    (output / 'figures').mkdir()
    for row, original in zip(records, source):
        if row['quality_pass'] is False:
            filename = f"{row['prompt_id']}_seed{row['seed']}_patch{row['patch_index']}_nfe{row['nfe']}.png"
            _failure_plot(row, original, audio_root, waveform_dir, output / 'figures' / filename)
            row['failure_figure'] = 'figures/' + filename
    # Plot independent automatic scores against the actual labels, without fitting thresholds.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    known = [r for r in records if r['quality_pass'] is not None and r['nfe'] != 32]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for verdict, color, marker in ((True, '#27805e', 'o'), (False, '#b33b37', 'X')):
        group = [r for r in known if r['quality_pass'] is verdict]
        for ax, metric, title in zip(axes,
                ('reference_minus_candidate:tts_naturalness:mos_pred', 'aligned_log_mel_rmse_db'),
                ('Paired naturalness drop (positive = worse)', 'Aligned log-mel difference (dB)')):
            ax.scatter([r['nfe'] for r in group], [r['diagnostics'][metric] for r in group],
                       label='Human Pass' if verdict else 'Human Fail', c=color, marker=marker, alpha=.8)
            ax.set(xlabel='Target NFE', ylabel=title, xticks=[4, 8, 16])
            ax.legend()
    fig.suptitle('22 reviewed non-control outcomes; two failures share one context\nPost-hoc diagnostics only; differences are not quality verdicts')
    fig.savefig(output / 'figures/diagnostics_vs_human_reviews.png', dpi=160)
    plt.close(fig)
    summary = {'source_sha256': source_hash, 'observations': len(records), 'unique_verified_wavs': len(checked),
               'human_pass': sum(r['quality_pass'] is True for r in records),
               'human_fail': sum(r['quality_pass'] is False for r in records),
               'human_unknown': sum(r['quality_pass'] is None for r in records),
               'human_labels_changed': 0, 'quality_team_protocol_approved': False,
               'ranking_scope': 'Post-hoc descriptive ranking on reviewed non-control outcomes; no threshold selection or independent validation',
               'ranking_diagnostics': ranking,
               'human_failure_cases': [r for r in records if r['quality_pass'] is False],
               'fixed_32_identity_max_log_mel_error_db': max(r['diagnostics']['aligned_log_mel_rmse_db'] for r in records if r['nfe'] == 32),
               'nisqa_provenance': {k: v for k, v in nisqa.items() if k not in ('scores', 'input_wav_file_sha256')},
               'waveform_provenance': identity,
               'limitations': ['The 22 non-control reviewed outcomes include only two failures in one prompt/patch context.',
                               'Spectral/pitch differences may reflect harmless natural variation; pitch tracking can fail.',
                               'Neither a single naturalness score nor WER detects every heard defect.',
                               'Transmitted-speech NISQA scores are auxiliary and domain shifted for TTS.',
                               'All these are post-generation diagnostic outputs, unavailable to the pre-generation predictor.',
                               'No automatic score was used to fill a missing human training label.']}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with (output / 'per_observation_diagnostics.jsonl').open('w', encoding='utf-8', newline='\n') as fp:
        for row in records:
            fp.write(json.dumps(row, allow_nan=False) + '\n')
    unknown = sorted((r for r in records if r['quality_pass'] is None and r['nfe'] != 32),
                     key=lambda r: r['diagnostics']['aligned_log_mel_rmse_db'], reverse=True)
    with (output / 'diagnostic_priority_not_labels.csv').open('w', encoding='utf-8', newline='') as fp:
        writer = csv.writer(fp)
        writer.writerow(['comparison_id', 'prompt_id', 'seed', 'patch_index', 'nfe', 'spectral_difference_db',
                         'naturalness_drop', 'reference_screen_usable', 'existing_review_status'])
        for row in unknown:
            writer.writerow([row[k] for k in ('comparison_id', 'prompt_id', 'seed', 'patch_index', 'nfe')]
                            + [row['diagnostics']['aligned_log_mel_rmse_db'],
                               row['diagnostics']['reference_minus_candidate:tts_naturalness:mos_pred'],
                               row['reference_intelligibility_screen_usable'], row['review_status']])
    if hashlib.sha256(observations.read_bytes()).hexdigest() != source_hash:
        raise AssertionError('Source labels changed')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observations', type=Path, required=True)
    parser.add_argument('--audio-root', type=Path, required=True)
    parser.add_argument('--nisqa-scores', type=Path, required=True)
    parser.add_argument('--waveforms', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    report = summarize(args.observations, args.audio_root, args.nisqa_scores, args.waveforms, args.output)
    print(json.dumps({k: report[k] for k in ('observations', 'human_pass', 'human_fail', 'human_unknown', 'human_labels_changed')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
