"""Build portable scientific deliverables from completed, hash-bound experiments.

Run in the separate requirements-quality environment. Never generates labels.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import soundfile as sf

PROJECT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def table(headers, rows):
    cell = lambda x: html.escape(str(x))
    return '<table><thead><tr>' + ''.join(f'<th>{cell(x)}</th>' for x in headers) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join(f'<td>{cell(x)}</td>' for x in row) + '</tr>' for row in rows) + '</tbody></table>'


def build(run, output):
    run, output = Path(run).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError('Use a new output directory')
    offline = read(run / 'offline/offline_evaluation.json')
    gpu = read(run / 'gpu-benchmark/report.json')
    asr = read(run / 'gpu-asr/scores.json')
    acoustic = read(run / 'gpu-acoustic/scores.json')
    study = read(PROJECT / 'docs/results/partial_review_csv5_v1.json')
    stress = read(run / 'software_stress.json')
    if any(r['quality_pass'] is not None for r in gpu['summary']):
        raise ValueError('New benchmark must not inherit isolated intervention listening labels')
    output.mkdir(parents=True)
    (output / 'figures').mkdir()
    (output / 'audio').mkdir()
    for src, dest in [(run / 'offline/offline_evaluation.json', 'offline_evaluation.json'),
                      (run / 'offline/all_policy_decisions.jsonl', 'all_policy_decisions.jsonl'),
                      (run / 'gpu-benchmark/report.json', 'gpu_benchmark.json'),
                      (run / 'gpu-asr/scores.json', 'gpu_asr.json'),
                      (run / 'gpu-acoustic/scores.json', 'gpu_acoustic.json'),
                      (run / 'software_stress.json', 'software_stress.json'),
                      (PROJECT / 'docs/results/partial_review_csv5_v1.json', 'feature_study.json')]:
        shutil.copyfile(src, output / dest)
    model = PROJECT / 'model_artifacts/v1_1_candidate/WATai_NFE_Predictor_v1_1_Candidate.zip'
    shutil.copyfile(model, output / model.name)
    selected = ['reference_default', 'fixed_4', 'fixed_8', 'fixed_16', 'guarded_t0.95']
    # JSON preserves exact integers, floats and nulls; the CSV is a flat comparison.
    write_csv(output / 'policy_comparison.csv', [dict(policy=k, **{
        x: v for x, v in offline['policies'][k].items() if not isinstance(v, (list, dict))})
        for k in offline['policies']])
    acoustic_map = {(r['prompt_id'], r['seed'], r['mode']): r for r in acoustic['results']}
    asr_map = {(r['prompt_id'], r['seed'], r['mode']): r for r in asr['results']}
    live = []
    for row in gpu['summary']:
        key = (row['prompt_id'], row['seed'], row['mode'])
        if acoustic_map[key]['audio_sha256'] != row['audio_sha256'] or asr_map[key]['audio_sha256'] != row['audio_sha256']:
            raise ValueError('Scores do not match benchmark audio')
        src = run / 'gpu-benchmark' / row['audio_path']
        if not src.resolve().is_relative_to((run / 'gpu-benchmark').resolve()):
            raise ValueError('Audio path escaped benchmark directory')
        name = f"{row['prompt_id']}-seed{row['seed']}-{row['mode']}.wav"
        shutil.copyfile(src, output / 'audio' / name)
        live.append(dict(row, portable_audio_path='audio/' + name,
                         tts_naturalness_delta=acoustic_map[key]['tts_naturalness_delta'],
                         asr_metrics=asr_map[key]['asr']))
    write_csv(output / 'gpu_comparison.csv', [{k: v for k, v in r.items() if k != 'asr_metrics'} for r in live])
    figures = []
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'figure.dpi': 130, 'savefig.bbox': 'tight'})
    with PdfPages(output / 'DELIVERABLES.pdf') as pdf:
        def page(fig, name):
            fig.tight_layout()
            fig.savefig(output / 'figures' / f'{name}.png')
            pdf.savefig(fig)
            plt.close(fig)
            figures.append(name)

        fig = plt.figure(figsize=(11.7, 8.3))
        title = 'WatAI patch-level NFE predictor: measured deliverables'
        fig.text(.06, .93, title, fontsize=20, weight='bold')
        paragraphs = [
            'Research candidate v1.1 | Windows AMD RX 6650 XT | 2026-11-30',
            'MODEL: six pre-generation inputs (five prompt text statistics + patch index),\n'
            '6 → 64 → 32 → 9 MLP; supported budgets 4/8/16/32. No hidden TTS states.\n'
            'Per-patch experimental selection uses uncalibrated probabilities; default is NFE 32.',
            'DATA: 288 isolated target-patch observations, 72 contexts, 29 known labels\n'
            '(27 Pass, 2 Fail), 259 unknown. Only two reviewed prompt families.\n'
            'All nine reviewed contexts have an observed Pass at NFE 4. There is no reviewed\n'
            'context where NFE 4 fails and a larger budget passes.',
            'EVIDENCE: three real GPU case/seed pairs × three full-generation policies,\n'
            'one warmup per case/policy and two timed repeats. Newly generated utterances\n'
            'have no human labels. Automatic audio scores do not establish perceptual safety.',
            'VERDICT: reproducible training, frozen weights/preprocessing, feature ablations,\n'
            'failure analysis, numerical integration and experimental patch execution exist.\n'
            'A reliable final quality–speed model has not been established. Always-4 remains\n'
            'a necessary baseline; the current labels do not teach when more compute is needed.',
            'See DELIVERABLES.html for playable recordings; JSON/CSV for exact measurements.\n'
            'Protocol: rababb-human-listening-initial-test-v1 (initial testing; final approval absent).\n'
            'Mac wheel compatibility reviewed; tests not executed on a Mac.'
        ]
        for y, text in zip([.85, .77, .61, .43, .29, .11], paragraphs):
            fig.text(.06, y, text, fontsize=11, va='top', linespacing=1.5)
        pdf.savefig(fig); plt.close(fig)

        labels = ['Default 32', 'Fixed 4', 'Fixed 8', 'Fixed 16', 'Model .95']
        policies = [offline['policies'][k] for k in selected]
        fig, axes = plt.subplots(1, 2, figsize=(11.7, 6))
        axes[0].bar(labels, [100*p['isolated_intervention_nfe_saved_fraction'] for p in policies], color='#2876a8')
        axes[0].set(ylabel='Emitted NFE count saved (%)', title='Original isolated target-patch interventions')
        bottom = np.zeros(len(policies))
        for key, name, color in [('known_pass', 'Human Pass', '#329d75'), ('known_fail', 'Human Fail', '#dc665c'), ('unknown', 'Unknown', '#ccd3d9')]:
            values = np.array([p[key] for p in policies])
            axes[1].bar(labels, values, bottom=bottom, label=name, color=color)
            bottom += values
        axes[1].set(ylabel='Contexts (72 total)', title='Coverage limits quality conclusions')
        axes[1].legend(loc='lower right')
        for ax in axes: ax.tick_params(axis='x', rotation=25)
        fig.suptitle('Training-overlapping audit: counts are not end-to-end time savings\nUnknown outcomes are never counted as passes', fontsize=13)
        page(fig, '01_original_cost_and_review_coverage')

        cases = list(dict.fromkeys((r['prompt_id'], r['seed']) for r in live))
        fig, axes = plt.subplots(1, 2, figsize=(11.7, 6))
        colors = {'fixed_32': '#8795a1', 'fixed_4': '#329d75', 'adaptive': '#2876a8'}
        for i, mode in enumerate(['fixed_32', 'fixed_4', 'adaptive']):
            rows = [next(r for r in live if (r['prompt_id'], r['seed']) == c and r['mode'] == mode) for c in cases]
            x = np.arange(len(cases)) + (i-1)*.25
            y = np.array([r['wall_s_median'] for r in rows])
            err = np.array([[r['wall_s_median']-r['wall_s_min'] for r in rows], [r['wall_s_max']-r['wall_s_median'] for r in rows]])
            axes[0].bar(x, y, width=.24, label=mode, color=colors[mode], yerr=err, capsize=3)
            axes[1].bar(x, [r['tts_naturalness_delta'] for r in rows], width=.24, color=colors[mode])
        for ax in axes:
            ax.set_xticks(range(len(cases)), [f'{p}\nseed {s}' for p, s in cases])
        axes[0].set(ylabel='Generate wall time (s)', title='Median of two warm timed repeats; range bars')
        axes[0].legend()
        axes[1].axhline(0, color='black', lw=.7)
        axes[1].set(ylabel='NISQA-TTS naturalness Δ vs fixed 32', title='Automatic proxy, higher is better; no human labels')
        fig.suptitle('Actual full-policy GPU generation: small controlled benchmark\np001 overlaps training; p038 is an unseen-family reference fallback', fontsize=13)
        page(fig, '02_real_gpu_time_and_audio_proxy')

        feature_rows = [r for r in study['feature_comparison'] if r['mean_brier'] is not None]
        fig, axes = plt.subplots(1, 2, figsize=(11.7, 6))
        axes[0].bar([r['spec'] for r in feature_rows], [r['mean_brier'] for r in feature_rows], yerr=[r['seed_std_brier'] for r in feature_rows], capsize=3, color='#2876a8')
        axes[0].axhline(2/29, label='Always-Pass (2/29)', color='#dc665c', linestyle='--')
        axes[0].legend()
        axes[0].set(ylabel='Brier score (lower is better)', title='Exploratory family holdouts, 20 epochs')
        overhead = study['overhead']
        axes[1].bar([r['spec'] for r in overhead], [r['timings']['numpy_features_normalization_forward']['median_ms'] for r in overhead], color='#329d75')
        axes[1].set(ylabel='Warm feature + normalization + forward (ms)', title='CPU overhead; 1,000 calls per recipe')
        for ax in axes: ax.tick_params(axis='x', rotation=30)
        fig.suptitle('Feature ablation and overhead: basic features chosen for engineering simplicity\nPCA holdouts unavailable (zero training-fold variance); current candidate trained 100 epochs', fontsize=12)
        page(fig, '03_feature_ablation_and_overhead')

        threshold_keys = [k for k in offline['policies'] if k.startswith('guarded_t')]
        fig, axes = plt.subplots(1, 2, figsize=(11.7, 6))
        axes[0].plot(range(len(threshold_keys)), [100*offline['policies'][k]['isolated_intervention_nfe_saved_fraction'] for k in threshold_keys], 'o-', color='#2876a8')
        axes[0].set_xticks(range(len(threshold_keys)), [k.split('_t')[1] for k in threshold_keys])
        axes[0].set(xlabel='Uncalibrated probability cutoff', ylabel='Isolated emitted NFE saved (%)', title='Sensitivity audit; no cutoff is quality calibrated')
        axes[1].bar(['Minimum\nobserved Pass 4', '4 fails,\nhigher passes'], [9, 0], color=['#329d75', '#dc665c'])
        axes[1].set(ylabel='Reviewed comparison contexts', title='Missing supervision for adaptive escalation')
        fig.suptitle('Why more quality labels are required before final model selection', fontsize=14)
        page(fig, '04_threshold_sensitivity_and_target_gap')

        from quality_audit.waveform import contour_features
        contour_cache = {}
        for case in cases:
            rows = [next(r for r in live if (r['prompt_id'], r['seed']) == case and r['mode'] == mode)
                    for mode in ('fixed_32', 'adaptive', 'fixed_4')]
            fig, axes = plt.subplots(3, 3, figsize=(11.7, 8.3), sharex=True)
            for row in rows:
                digest = row['audio_sha256']
                if digest not in contour_cache:
                    samples, rate = sf.read(output / row['portable_audio_path'], dtype='float32')
                    if hashlib.sha256(samples.tobytes()).hexdigest() != digest:
                        raise ValueError('Portable waveform no longer matches original')
                    contour_cache[digest] = samples, rate, contour_features(samples, rate)
            vmin = min(float(contour_cache[r['audio_sha256']][2]['log_mel'].min()) for r in rows)
            vmax = max(float(contour_cache[r['audio_sha256']][2]['log_mel'].max()) for r in rows)
            for column, row in enumerate(rows):
                samples, rate, features = contour_cache[row['audio_sha256']]
                duration = len(samples) / rate
                axes[0, column].plot(np.arange(len(samples))/rate, samples, lw=.4)
                axes[0, column].set_ylim(-1, 1)
                axes[0, column].set_title(row['mode'] + ' · unreviewed')
                axes[1, column].imshow(features['log_mel'], origin='lower', aspect='auto',
                                      extent=[0, features['times'][-1], 0, 40], vmin=vmin, vmax=vmax, cmap='magma')
                confident = features['voiced'] & (features['voicing_probability'] >= .8)
                pitch = np.where(confident, features['pitch'], np.nan)
                axes[2, column].plot(features['times'], pitch, '.', ms=2)
                axes[2, column].set_ylim(65, 500)
                axes[2, column].set_xlabel('Time (s)')
                axes[2, column].text(.03, .95, f'{int(confident.sum())} confident pitch frames',
                                      transform=axes[2, column].transAxes, va='top', fontsize=8)
                for ax in axes[:, column]: ax.axvspan(max(0, duration-.4), duration, alpha=.08, color='#2876a8')
            axes[0, 0].set_ylabel('Waveform amplitude')
            axes[1, 0].set_ylabel('Mel band (shared dB scale)')
            axes[2, 0].set_ylabel('Confident pYIN pitch (Hz)')
            fig.suptitle(f'{case[0]}, seed {case[1]}: whole-policy waveform, spectrum and pitch\n'
                         'Shared scales; shaded last 400 ms; differences are not perceptual verdicts', fontsize=13)
            page(fig, f'05_audio_{case[0]}_seed{case[1]}')

        # Retain the original, actually heard failures as a separate experiment.
        for nfe in (8, 16):
            path = PROJECT / f'docs/figures/audio_quality_csv5/p001_seed43_patch0_nfe{nfe}.png'
            fig, ax = plt.subplots(figsize=(11.7, 10))
            ax.imshow(plt.imread(path))
            ax.axis('off')
            fig.suptitle(f'Original human-reviewed failure, target patch 0 / NFE {nfe}\n'
                         'Isolated intervention: this label does not describe the new full-policy audio', fontsize=12)
            page(fig, f'06_original_reviewed_failure_nfe{nfe}')

    policy_rows = [[labels[i], f"{100*p['isolated_intervention_nfe_saved_fraction']:.3f}%", p['known_pass'], p['known_fail'], p['unknown'], f"{p['mean_tts_naturalness_delta_candidate_minus_reference']:+.4f}"] for i,p in enumerate(policies)]
    live_rows = [[r['prompt_id'], r['seed'], r['mode'], f"{r['wall_s_median']:.2f}", f"{r['speedup_vs_fixed32']:.2f}×", f"{r['audio_s']:.2f}", r['num_patches'], f"{r['tts_naturalness_delta']:+.3f}", 'Unreviewed'] for r in live]
    ablation_rows = [[r['spec'], 'Unavailable' if r['mean_brier'] is None else f"{r['mean_brier']:.6f}", 'Unavailable' if r['seed_std_brier'] is None else f"{r['seed_std_brier']:.6f}"] for r in study['feature_comparison']]
    sections = [
        '<h1>WatAI patch-level NFE predictor deliverables</h1><p>Research candidate v1.1 · 2026-11-30 · Windows / AMD RX 6650 XT</p>',
        '<p class="notice"><strong>The engineering pipeline works. A quality-safe final model is not established.</strong> '
        'The label set has 27 Pass, 2 Fail and 259 unknown outcomes. All nine reviewed contexts have an observed Pass at NFE 4; none shows NFE 4 failing while a larger budget passes. '
        'New full-policy audio below has no human labels. Automatic scores are diagnostic evidence, not listening reviews.</p>',
        '<h2>Model, target and reproducibility</h2><p>A 6 → 64 → 32 → 9 MLP predicts independent pass estimates for NFE budgets. '
        'Five prompt statistics plus patch index are available before each patch is generated. Hidden TTS states and audio are not inputs. '
        'Masked BCE ignores unknowns; normalization is fit on training data. Seed 42, Adam 0.001, 100 epochs. '
        'Supported budgets: 4/8/16/32; unsupported heads are null. Default recommendation: 32. Experimental mode selects the smallest supported budget meeting cutoff .95 inside training feature ranges. '
        'Neither that cutoff nor the feature-range guard is a validated safety guarantee.</p>',
        '<p>The ZIP contains model.npz, checkpoint.pt, preprocessing configuration, shared feature source, standalone inference and model card. '
        f'<a href="{model.name}">Download the model bundle</a>. CPU Python 3.11 / NumPy 2.2.6 inference; full training uses the pinned CPU requirements. '
        'Same-machine seeded repeat training and numerical parity with Tony’s adapter were verified. Mac wheels were reviewed; no Mac tests were executed. Cross-platform results need not be bit-for-bit identical.</p>',
        '<h2>Original isolated target-patch audit</h2><p>72 contexts, 288 observations. Each run changes one target patch and leaves other patches at NFE 32. '
        'Counts below include actual emitted patches, whose lengths can differ; they are not wall-clock savings. '
        'Known outcomes overlap training. Automatic naturalness means use 66 usable reference pairs.</p>',
        table(['Policy', 'Emitted NFE saved', 'Human Pass', 'Human Fail', 'Unknown', 'Mean TTS score Δ'], policy_rows),
        '<p>The model .95 has 9 known outcomes out of 72. With 63 unknowns its possible cohort failure fraction spans 0–87.5%; this is a logical bound, not a confidence interval. '
        'Six existing development family-holdout models (two families × three seeds) choose reference 32 everywhere, with zero compute reduction. Those folds were used for development and are not an untouched final test.</p>',
        '<h2>Actual full-policy GPU experiment</h2><p>Three case/seed pairs × three policies; one excluded warmup per pair/policy and two timed repeats in alternating order. '
        'Synchronized generate wall time excludes loading, warmup, WAV writing and scoring. Same-seed repeats reproduce exact waveforms. '
        'p001 is a training prompt; p038 is an unseen-family fallback control. The per-patch adaptive schedule is recorded in gpu_benchmark.json. '
        'Different generated lengths and contents can affect times. This small test is not a general speed claim.</p>',
        table(['Prompt', 'Seed', 'Policy', 'Median seconds', 'Speedup', 'Audio seconds', 'Patches', 'TTS score Δ', 'Human quality'], live_rows),
        '<h2>Listen to the new full utterances</h2><p>These are new trajectories, not the old one-target-patch recordings. '
        'Compare words, weird sounds, endings and intonation with fixed 32. An intentional prosody change alone is not automatically an error. '
        'No human verdict is prefilled.</p>',
    ]
    texts = {(r['prompt_id'], r['seed']): r['text'] for r in gpu['identity']['cases']}
    for case in cases:
        sections.append(f'<h3>{html.escape(case[0])}, seed {case[1]}: {html.escape(texts[case])}</h3>')
        for row in live:
            if (row['prompt_id'], row['seed']) == case:
                transcript = html.escape(json.dumps(row['asr_metrics'], ensure_ascii=False))
                sections.append(f'<p><strong>{row["mode"]}</strong> · {row["wall_s_median"]:.2f}s generation · human quality: unreviewed</p><audio controls preload="none" src="{row["portable_audio_path"]}"></audio><details><summary>Automatic ASR measurements</summary><pre>{transcript}</pre></details>')
    sections += [
        '<h2>Feature comparison and latency</h2><p>Six recipes / 42 initial fits; exploratory 20-epoch study over seeds 42/43/44. '
        'PCA variants cannot produce meaningful family holdouts when their training fold has one unique text. Current 100-epoch basic candidate ties always-Pass at Brier 0.068966 and misses both failures at cutoff .5 in development holdouts. '
        'Basic counts are an engineering choice, not a proven quality winner. Standalone current model scoring measured about 0.051–0.056 ms median in separate 1,000-call batches.</p>',
        table(['Features', 'Mean development Brier', 'Seed SD'], ablation_rows),
        '<h2>Failure analysis</h2><p>The two heard failures are NFE 8 “Weird sound” and NFE 16 “Bad ending” at the same prompt/seed/target patch. '
        'WER screening missed both. Paired NISQA-TTS declined for the weird sound but improved for the bad ending; auxiliary quality did the opposite. '
        'Aligned spectral and ending differences help inspect artifacts but also flag human Pass samples. '
        'No waveform metric was converted into a human label. These post-generation analyses do not enter the pre-generation predictor.</p>',
        '<h2>Software verification</h2><p>' + str(stress['cases']) + ' synthetic text/patch stress cases: finite probabilities, repeat-exact predictions, valid supported budgets and enforced range fallback. '
        'These are software checks, not quality validation. CPU test counts are recorded separately in verification.json after the test run.</p>',
        '<h2>Figures and printable report</h2><p><a href="DELIVERABLES.pdf">Download PDF</a> · <a href="policy_comparison.csv">Policy CSV</a> · <a href="gpu_comparison.csv">GPU CSV</a></p>',
    ]
    for figure in figures:
        sections.append(f'<img alt="{html.escape(figure)}" src="figures/{figure}.png">')
    sections += ['<h2>What remains before final selection</h2><p>Record final quality-protocol approval; obtain independent reviewed prompt families and more failure contexts, particularly cases where low NFE fails and higher NFE passes; '
                 'calibrate the policy on separate development data; freeze it before an untouched final evaluation. '
                 'Tony’s numerical adapter parity is established; production worker integration and rollout validation remain. No message has been sent to Tony automatically.</p>',
                 '<h2>Provenance</h2><p>Initial-testing protocol: rababb-human-listening-initial-test-v1; final team approval absent. '
                 'Source dataset SHA-256: '+offline['source_sha256']+'. See manifest.json and the included raw JSON for exact inputs and results. '
                 'NISQA pretrained weights are used only for offline research under their upstream noncommercial license; those weights are not in this package.</p>']
    document = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>WatAI predictor deliverables</title><style>body{max-width:1120px;margin:40px auto;padding:0 22px;font:16px/1.6 system-ui;color:#192d3c}h1,h2{line-height:1.25}h2{margin-top:40px}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:10px;border:1px solid #dce3e7;text-align:left}th{background:#edf3f6}.notice{padding:20px;background:#fff3d9;border-left:5px solid #b77b13}img{max-width:100%;margin:20px 0}audio{width:min(100%,550px)}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}a{color:#09699d}@media print{audio,details{display:none}h2{break-after:avoid}img{break-inside:avoid}}</style><body>' + '\n'.join(sections) + '</body></html>'
    (output / 'DELIVERABLES.html').write_text(document, encoding='utf-8')
    manifest = {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.rglob('*')) if p.is_file()}
    (output / 'manifest.json').write_text(json.dumps({'files': manifest, 'human_labels_created': 0, 'deployment_ready': False}, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'report': str(output), 'files': len(manifest), 'new_listening_labels': 0}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build(args.run, args.output)


if __name__ == '__main__':
    main()
