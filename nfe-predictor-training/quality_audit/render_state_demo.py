"""Portable patch-adaptive demo from completed measurements and actual reviews.

Run with requirements-quality. Never creates labels or edits source evidence.
"""
from __future__ import annotations
import argparse
from collections import defaultdict, Counter
import csv
import hashlib
import html
import json
from pathlib import Path
import shutil
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import soundfile as sf

from quality_audit.summarize import _failure_plot
from experiments.state_policy_audit import summarize

PROJECT=Path(__file__).resolve().parents[1]


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def rows(p):return [json.loads(l) for l in Path(p).read_text(encoding='utf-8').splitlines() if l.strip()]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def table(headers,data):
    cell=lambda v:html.escape(str(v))
    return '<table><thead><tr>'+''.join('<th>'+cell(v)+'</th>' for v in headers)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join('<td>'+cell(v)+'</td>' for v in r)+'</tr>' for r in data)+'</tbody></table>'
def csvfile(p,data):
    with p.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)


def build(output,benchmarks):
    output=Path(output).resolve()
    if output.exists():raise ValueError('Use a new demo folder')
    data_path=PROJECT/'datasets/patch_pilot_v1/review_updates/2026-11-30_state_v1/observations.training_v2.jsonl'
    data=rows(data_path);data_sha=sha(data_path)
    neural=read(PROJECT/'artifacts/solver-feature-study-v1/report.json')
    trees=read(PROJECT/'artifacts/solver-feature-tree-study-v1/report.json')
    ensemble=read(PROJECT/'artifacts/patch-state-ensemble-study-v1/report.json')
    audit=read(PROJECT/'artifacts/patch-state-ensemble-policy-v1/report.json')
    if any(r['source_sha256']!=data_sha for r in (neural,trees,ensemble,audit)):raise ValueError('Mixed training sources')
    completed=[]
    for directory in map(Path,benchmarks):
        report=read(directory/'report.json')
        if report['identity']['status']!='complete':raise ValueError('Incomplete live benchmark')
        asr=read(directory.with_name(directory.name+'-asr')/'scores.json')
        acoustic=read(directory.with_name(directory.name+'-acoustic')/'scores.json')
        completed.append((directory,report,asr,acoustic))
    output.mkdir(parents=True);(output/'figures').mkdir();(output/'audio').mkdir();(output/'evidence').mkdir()
    for name,report in [('neural_study',neural),('tree_study',trees),('ensemble_study',ensemble),('policy',audit)]:
        write(output/'evidence'/f'{name}.json',report)
    write(output/'evidence/study_metadata_note.json',{
        'historical_report_field':'solver-feature-study-v1 target_noise_used_as_input was incorrectly False',
        'correction':'The +probe ablations use initial noise and velocity after the common t=0 call. The selected PCA4 ensemble does not use noise or probe features.',
        'original_report_preserved':True,'training_weights_changed':False})
    shutil.copyfile(data_path,output/'evidence/observations.training_v2.jsonl')
    profile=read(PROJECT/'artifacts/ensemble-inference-profile-v1.json');write(output/'evidence/inference_profile.json',profile)
    diagnostics=read(PROJECT/'artifacts/ensemble-failure-diagnostics-v1.json')
    write(output/'evidence/held_family_error_analysis.json',diagnostics)
    release=PROJECT/'artifacts/patch-state-ensemble-release-v1'
    model_archive=release/'WATai_Patch_State_v1_Research_Candidate.zip'
    shutil.copyfile(model_archive,output/model_archive.name)
    write(output/'evidence/release.json',read(release/'release_report.json'))
    # Repeated full CPU fitting must recover every saved weight exactly.
    reproduction=read(PROJECT/'artifacts/ensemble-reproduction-v1/report.json')
    equal=[]
    for m in reproduction['models']:
        with np.load(PROJECT/'artifacts/ensemble-reproduction-v1'/m['directory']/'model.npz') as a, np.load(PROJECT/'artifacts/solver-feature-study-v1'/m['directory']/'model.npz') as b:
            equal.append(all(np.array_equal(a[k],b[k]) for k in a.files))
    if len(equal)!=18 or not all(equal):raise ValueError('Fresh fit did not reproduce selected weights')
    write(output/'evidence/reproduction.json',{'models':18,'all_weights_bitwise_equal':True,
          'training_source':neural['source_commit'],'reproduction_source':reproduction['source_commit']})
    def portable_audio(path,digest,rate=None):
        path=Path(path);audio,sr=sf.read(path,dtype='float32')
        if hashlib.sha256(audio.tobytes()).hexdigest()!=digest or (rate is not None and sr!=rate):
            raise ValueError('Waveform changed')
        name='audio/'+digest+'.wav'
        if not (output/name).exists():shutil.copyfile(path,output/name)
        return name
    # A complete method/feature table; lower Brier is better, not a quality certificate.
    comparisons=[]
    for r in neural['comparison']:
        comparisons.append({'features':r['recipe'],'method':r['method'],'epochs':r['epochs'],
            'brier':r['mean_brier'],'seed_sd':r['seed_std_brier'],
            'missed_failures_per_seed':','.join(str(x['failures_predicted_pass_at_0_5']) for x in r['by_seed'])})
    grouped=defaultdict(list)
    for r in trees['comparison']:grouped[(r['recipe'],r['method'])].append(r)
    for (recipe,method),rs in grouped.items():
        comparisons.append({'features':recipe,'method':method,'epochs':'n/a',
            'brier':float(np.mean([r['brier'] for r in rs])),'seed_sd':float(np.std([r['brier'] for r in rs])),
            'missed_failures_per_seed':','.join(str(r['failures_predicted_pass_at_0_5']) for r in rs)})
    held=[m for m in ensemble['models'] if m['heldout_families']]
    count=sum(m['evaluation_metrics']['observed'] for m in held)
    ensemble_brier=sum(m['evaluation_metrics']['brier']*m['evaluation_metrics']['observed'] for m in held)/count
    missed=sum(m['evaluation_metrics']['failures_predicted_pass_at_0_5'] for m in held)
    comparisons.append({'features':'text+hidden-pca4','method':'mean3_mlp','epochs':100,'brier':ensemble_brier,
                        'seed_sd':'n/a','missed_failures_per_seed':str(missed)})
    comparisons.sort(key=lambda r:r['brier']);csvfile(output/'feature_ablations.csv',comparisons)
    policies=[r for r in audit['summaries'] if r['scope']=='development_family_holdout' and not r['range_guard']]
    context_ids={r['comparison_id'] for r in rows(PROJECT/'artifacts/patch-state-ensemble-policy-v1/decisions.jsonl')
                 if r['scope']=='development_family_holdout'}
    indexed={(r['comparison_id'],r['nfe']):r for r in data}
    baselines=[]
    for budget in (4,8,16,32):
        decisions=[]
        for cid in sorted(context_ids):
            r=indexed[cid,budget]
            decisions.append({'nfe':budget,'quality_pass':r['quality_pass'],'selection_mode':'fixed','reason':'Fixed target budget',
                'reference_emitted_nfe':r['reference_num_patches']*32,
                'selected_emitted_nfe':(r['candidate_num_patches']-1)*32+budget})
        baselines.append({'policy':f'fixed_target_{budget}',**summarize(decisions)})
    write(output/'evidence/fixed_budget_context_baselines.json',baselines)
    policy_csv=[{k:r[k] for k in ('threshold','contexts','known_pass','known_fail','unknown','mean_target_nfe',
        'reference_emitted_nfe','selected_emitted_nfe','isolated_intervention_nfe_saved_fraction')} for r in policies]
    csvfile(output/'quality_vs_compute.csv',policy_csv)
    shutil.copyfile(PROJECT/'artifacts/patch-state-ensemble-policy-v1/decisions.jsonl',output/'evidence/all_development_decisions.jsonl')
    cases=[];live=[];controller=[]
    for index,(directory,report,asr,acoustic) in enumerate(completed):
        write(output/'evidence'/f'live_{index}.json',report)
        write(output/'evidence'/f'live_{index}_asr.json',asr);write(output/'evidence'/f'live_{index}_acoustic.json',acoustic)
        amap={(r['prompt_id'],r['seed'],r['mode']):r for r in asr['results']}
        qmap={(r['prompt_id'],r['seed'],r['mode']):r for r in acoustic['results']}
        for case in report['identity']['cases']:
            kind=('new frozen prompts' if 'prompt_manifest_sha256' in report['identity'] else
                  'training prompt; authenticated recorded reference' if report['identity'].get('reused_verified_reference') else
                  'training-prompt functional demo')
            cases.append({**case,'dataset':kind})
        for case in report['identity']['cases']:
            ds=[d for trial in report['trials'] if (trial['prompt_id'],trial['seed'],trial['mode'])==
                (case['prompt_id'],case['seed'],'adaptive') for d in trial['decisions']]
            capture=np.array([d['capture_elapsed_ms'] for d in ds]);predict=np.array([d['prediction_elapsed_ms'] for d in ds])
            controller.append({'prompt_id':case['prompt_id'],'seed':case['seed'],'patch_decisions':len(ds),
                'capture_median_ms':float(np.median(capture)),'prediction_median_ms':float(np.median(predict)),
                'combined_median_ms':float(np.median(capture+predict)),
                'combined_p95_ms':float(np.quantile(capture+predict,.95))})
        for r in report['summary']:
            key=(r['prompt_id'],r['seed'],r['mode']);ar,qr=amap[key],qmap[key]
            if 'aligned_target_context_log_mel_rmse_db' in qr['paired_acoustic_metrics']:
                # Preserve original evidence above; correct the legacy label in
                # this derived display of the first 320 ms of full-policy audio.
                qr={**qr,'paired_acoustic_metrics':dict(qr['paired_acoustic_metrics'])}
                qr['paired_acoustic_metrics']['aligned_start_320ms_log_mel_rmse_db']=qr['paired_acoustic_metrics'].pop('aligned_target_context_log_mel_rmse_db')
            if ar['audio_sha256']!=r['audio_sha256'] or qr['audio_sha256']!=r['audio_sha256']:raise ValueError('Stale score identity')
            if r['quality_pass'] is not None:raise ValueError('False listening claim')
            if not report['identity'].get('quality_only') and not r['repeated_waveform_hash_exact']:raise ValueError('Replay not exact')
            if report['identity'].get('quality_only') and (r['repeated_waveform_hash_exact'] is not None or r['time_saved_fraction'] is not None):raise ValueError('False timing/replay claim')
            live.append({**r,'portable_audio':portable_audio(directory/r['audio_path'],r['audio_sha256'],r['sample_rate']),
                'asr':ar['asr'],'acoustics':qr,'dataset':cases[-1]['dataset']})
    write(output/'evidence/live_comparisons.json',live)
    write(output/'evidence/live_controller_overhead.json',controller)
    live_csv=[{k:r[k] for k in ('prompt_id','seed','mode','wall_s_median','wall_s_min','wall_s_max','audio_s',
        'num_patches','emitted_nfe','emitted_nfe_saved_fraction','time_saved_fraction','within_utterance_budget_switches',
        'quality_pass')} for r in live]
    csvfile(output/'actual_gpu_comparisons.csv',live_csv)
    # Preserve all 18 actual failure notes and use causal-independent audio diagnostics.
    failures=[]
    oldroot=Path('C:/Users/Rababb/Downloads/WATai_Patch_Pilot_Review_2026-11-29')
    oldwaves=PROJECT/'artifacts/audio-quality-csv5-v1/waveforms'
    newwaves=PROJECT/'artifacts/focused2-waveforms-v1'
    newdiag={(r['comparison_id'],r['nfe']):r for r in rows(newwaves/'waveform_diagnostics.jsonl')}
    olddiag={(r['comparison_id'],r['nfe']):r for r in rows(PROJECT/'docs/results/failure_search_csv10_2026_11_30/paired_acoustic_diagnostics.jsonl')}
    for r in data:
        if r['quality_pass'] is not False:continue
        focused=r['label_protocol']=='rababb-human-listening-focused-initial-v1'
        root=PROJECT/'artifacts/failure-search-2026-11-30/gpu-v3' if focused else oldroot
        waves=newwaves if focused else oldwaves
        note=(r.get('manual_review') or {}).get('notes') or ''
        diagnostic=(newdiag if focused else olddiag)[r['comparison_id'],r['nfe']]
        image=f"figures/fail-{r['prompt_id']}-{r['seed']}-{r['patch_index']}-{r['nfe']}.png"
        _failure_plot({'human_notes':note},r,root,waves,output/image)
        failures.append({'prompt_id':r['prompt_id'],'seed':r['seed'],'patch_index':r['patch_index'],'nfe':r['nfe'],
            'notes':note,'protocol':r['label_protocol'],'figure':image,'diagnostics':diagnostic,
            'reference':portable_audio(root/r['reference_audio_path'],r['reference_audio_sha256']),
            'candidate':portable_audio(root/r['candidate_audio_path'],r['candidate_audio_sha256'])})
    if len(failures)!=18:raise ValueError('Incomplete failure audit')
    write(output/'evidence/human_failures.json',failures)
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10,'figure.dpi':130})
    with PdfPages(output/'DEMO_REPORT.pdf') as pdf:
        def page(fig,name):
            fig.tight_layout();fig.savefig(output/'figures'/f'{name}.png',bbox_inches='tight');pdf.savefig(fig);plt.close(fig)
        fig,ax=plt.subplots(figsize=(11,7));ax.axis('off')
        lines=['WatAI: learned patch-adaptive NFE — research demo',
            'Target: whether each NFE budget preserves listening quality at this patch.',
            'Input: five text counts + patch index + four train-only PCA components of causal LLM state.',
            'Three 10→64→32→9 MLPs; existing masked BCE trainer; seeds 42/43/44.',
            '324 observations; 70 known labels (52 Pass /18 Fail), 19 contexts, five families.',
            'Two initial protocols remain separate. Final joint protocol approval is absent.',
            f'Development ensemble Brier {ensemble_brier:.4f}; detected {18-missed}/18 failures at score cutoff .5.',
            'At budget cutoff .95: 18 selected known Pass, 0 known Fail, 1 unknown.',
            'These repeatedly inspected development folds are not an untouched quality test.',
            'Actual new full-policy audio is unreviewed; scores/plots are diagnostics only.',
            'Model weights, preprocessing, complete tables, audio and raw evidence accompany HTML.']
        for i,line in enumerate(lines):ax.text(.02,.96-i*.078,line,transform=ax.transAxes,fontsize=15 if i==0 else 11,va='top')
        page(fig,'overview')
        best=comparisons[:15];fig,ax=plt.subplots(figsize=(11,8))
        ax.barh(range(len(best)),[r['brier'] for r in best],color=['#ad542e' if r['method']=='mean3_mlp' else '#247e8f' for r in best])
        ax.set_yticks(range(len(best)),[f"{r['features']} / {r['method']} / {r['epochs']}" for r in best]);ax.invert_yaxis()
        ax.set(xlabel='Development Brier (lower is better)',title='Best 15 configurations; all comparisons in CSV. No independent final test.')
        page(fig,'ablations')
        fig,axes=plt.subplots(1,2,figsize=(11,5))
        axes[0].plot([100*r['isolated_intervention_nfe_saved_fraction'] for r in policies],[r['known_fail'] for r in policies],'o-')
        for r in policies:axes[0].annotate(str(r['threshold']),(100*r['isolated_intervention_nfe_saved_fraction'],r['known_fail']))
        axes[0].set(xlabel='Measured isolated-intervention total NFEs saved (%)',ylabel='Known failed choices',title='19 development contexts; unknowns shown in table')
        adaptive=[r for r in live if r['mode']=='adaptive']
        axes[1].bar(range(len(adaptive)),[100*r['emitted_nfe_saved_fraction'] for r in adaptive],color='#247e8f')
        axes[1].set_xticks(range(len(adaptive)),[r['prompt_id'].replace('state-holdout-','new-') for r in adaptive],rotation=45,ha='right')
        axes[1].set(ylabel='Actual full-trajectory NFEs saved (%)',title='New policy trajectories; human quality unknown')
        page(fig,'compute_tradeoff')
        for r in adaptive:
            fig,axes=plt.subplots(2,1,figsize=(11,6),gridspec_kw={'height_ratios':[1,2]})
            axes[0].step(range(len(r['nfe_per_patch'])),r['nfe_per_patch'],where='mid',color='#ad542e')
            axes[0].set(yticks=[4,8,16,32],ylim=(0,35),xlabel='Actual zero-based generated patch',ylabel='Executed NFE',
                        title=f"{r['prompt_id']} seed {r['seed']}: {r['within_utterance_budget_switches']} learned switches; human quality unreviewed")
            group=[x for x in live if (x['prompt_id'],x['seed'])==(r['prompt_id'],r['seed'])]
            for x in group:
                y,sr=sf.read(output/x['portable_audio'],dtype='float32')
                axes[1].plot(np.arange(len(y))[::48]/sr,y[::48],alpha=.65,label=x['mode'],lw=.6)
            axes[1].set(xlabel='Time (s)',ylabel='Amplitude');axes[1].legend()
            page(fig,f"schedule-{r['prompt_id']}-{r['seed']}")
        for f in failures:
            fig,ax=plt.subplots(figsize=(12,10));ax.imshow(plt.imread(output/f['figure']));ax.axis('off');pdf.savefig(fig);plt.close(fig)
    timed_cases=sum(len(report['identity']['cases']) for _,report,_,_ in completed if not report['identity'].get('quality_only'))
    audio_only_cases=sum(len(report['identity']['cases']) for _,report,_,_ in completed if report['identity'].get('quality_only'))
    reference_note=('The long p004 comparison reuses an authenticated, exactly replayed pilot reference. '
                    if any(report['identity'].get('reused_verified_reference') for _,report,_,_ in completed) else '')
    sections=['<h1>WatAI: learned patch-adaptive NFE</h1>',
        '<p class="notice"><strong>Research demo, not a validated production model.</strong> New full-policy recordings have no listening verdict. The five-family development results helped select this configuration. A 0.95 uncalibrated score is not a 95% quality guarantee.</p>',
        '<p><a href="DEMO_REPORT.pdf">Printable report</a> · <a href="WATai_Patch_State_v1_Research_Candidate.zip">Model + preprocessing + exact inputs</a> · <a href="feature_ablations.csv">All feature/method comparisons</a> · <a href="actual_gpu_comparisons.csv">Measured GPU results</a></p>',
        '<h2>Demo in three minutes</h2><ol><li>Play a fixed-32 reference and its adaptive recording below.</li><li>Inspect the executed NFE strip. Each block is one generated audio patch; choices use its current causal LLM state.</li><li>Show compute savings and the development failures/unknowns table. Explain that fresh listening validation remains outstanding.</li></ol>',
        '<h2>What the model predicts</h2><p>For each patch it estimates whether quality passes at each budget. Five text features, zero-based patch index, and four PCA components of the current 1536-dimensional LLM hidden state enter three 10→64→32→9 MLPs. Their probabilities are averaged. The PCA and normalizer are fitted on training contexts only. The smallest supported budget with score ≥0.95 is executed; otherwise NFE 32 is used. Unsupported heads (6/10/12/20/24) are hidden. Default API inference stays at 32 unless experimental selection is enabled.</p>',
        '<p>The experimental ensemble reports feature-range violations without a hard box veto. This enables extrapolation and adds uncertainty. There is no forced schedule, no whole-phrase budget assignment, no target waveform input, and no monotonic constraint: human reviews include NFE4 Pass while 8/16 Fail.</p>',
        f'<h2>Actual generation and playback</h2><p>{timed_cases} timing cases use one fixed32 warmup, then two repeats in alternating order. Their synchronized generation wall time excludes loading, warmup, WAV writing and scoring; repeated waveforms match exactly. {audio_only_cases} further cases use one fixed/adaptive pair each for audio diagnostics, with no timing or repeatability claim. {reference_note}Different generated lengths affect compute/time comparisons. Audio quality is unknown until reviewed.</p>']
    for case in cases:
        sections.append(f'<article><h3>{html.escape(case["text"])}</h3><p>{case["id"] if "id" in case else case["prompt_id"]}, seed {case["seed"]} · {case["dataset"]}</p>')
        for r in live:
            if (r['prompt_id'],r['seed'])!=(case['prompt_id'],case['seed']):continue
            blocks=''.join(f'<button class="nfe n{n}" data-patch="{i}" title="Patch {i}: actually executed NFE {n}">{n}</button>' for i,n in enumerate(r['nfe_per_patch']))
            timing=(f'{r["wall_s_median"]:.2f}s median generation · {100*r["time_saved_fraction"]:.1f}% time saved'
                    if r['wall_s_median'] is not None else 'Audio diagnostic pair only; timing/repeatability not measured')
            decisions_json=json.dumps(r['decisions'],allow_nan=False).replace('<','\\u003c')
            sections.append(f'<div class="result"><h4>{r["mode"]}</h4><audio controls preload="none" src="{r["portable_audio"]}"></audio><div class="strip">{blocks}</div><p class="patch-help">Click a patch to seek and inspect its actual recorded decision. Highlight follows playback (0.16s per patch).</p><pre class="decision"></pre><script type="application/json" class="decisions">{decisions_json}</script><p>{r["num_patches"]} patches · {r["emitted_nfe"]} evaluations · {timing} · {r["within_utterance_budget_switches"]} switches · {100*r["emitted_nfe_saved_fraction"]:.1f}% NFEs saved · listening quality: <strong>unreviewed</strong></p><details><summary>Independent automatic quality and intonation diagnostics</summary><pre>{html.escape(json.dumps({"ASR":r["asr"],"acoustic":r["acoustics"]},indent=2))}</pre></details></div>')
        sections.append('</article>')
    sections.extend(['<h2>Development quality versus compute</h2><p>324 observations, 52 Pass /18 Fail /254 unknown; 70 known outcomes at 19 contexts across five families. Unknown heads remain masked in training. Two initial protocols are preserved; eight focused outcomes disagree with the old ASR reference screen and require protocol adjudication. No final joint protocol approval is recorded.</p>',
        f'<p>The ensemble has development Brier {ensemble_brier:.4f} and misses {missed}/18 failures at a 0.5 score cutoff. This is distinct from choosing a budget using a conservative 0.95 cutoff.</p>',
        table(['Cutoff','Pass choices','Fail choices','Unknown choices','Mean target NFE','Isolated total NFEs saved'],
              [(r['threshold'],r['known_pass'],r['known_fail'],r['unknown'],f"{r['mean_target_nfe']:.2f}",f"{100*r['isolated_intervention_nfe_saved_fraction']:.2f}%") for r in policies]),
        '<p>The isolated experiment changes one patch while others use 32. Its 1.24% total saving at .95 is not a full-policy speedup. Actual adaptive measurements above use newly generated trajectories and never inherit these patch labels.</p>',
        '<h3>Fixed target-budget controls on those same 19 contexts</h3>',
        table(['Policy','Pass','Fail','Unknown','Measured isolated total NFEs saved'],
            [(r['policy'],r['known_pass'],r['known_fail'],r['unknown'],f"{100*r['isolated_intervention_nfe_saved_fraction']:.2f}%") for r in baselines]),
        '<p>Each control changes only the target patch. Generated lengths can differ: fixed8 has lower measured total cost than fixed4 here because some resulting utterances are shorter. That is not evidence that eight solver steps are cheaper per patch than four, or that the shorter output has acceptable quality.</p>',
        '<h2>Features and alternative methods</h2><p>540 neural fits and 180 tree/forest fits compare text counts, causal hidden summaries, PCA4 and initial-noise/velocity features. The initial velocity is reused as the first solver evaluation, adding zero denoiser evaluations, but did not improve held-out prediction. Forests obtain better development Brier than the MLP ensemble; the ensemble is a small causal-state demo candidate, not an established global winner. More independent families and calibration are needed to choose the final quality–speed configuration.</p>',
        table(['Features','Method','Epochs','Mean Brier','Missed failures /18 per seed'],[(r['features'],r['method'],r['epochs'],f"{r['brier']:.4f}",r['missed_failures_per_seed']) for r in comparisons[:15]]),
        '<h2>Where failure detection still breaks</h2><p>These rows use held-family predictions, not training predictions. Reference32 controls are included in the primary Brier, so non-reference-only metrics are also provided in evidence/held_family_error_analysis.json. Tiny correlated groups do not support strong population claims.</p>',
        table(['Family','Known outcomes','Failures','Failures detected at .5','Failures missed at .5','Brier'],
            [(key,r['observations'],r['fail'],r['failures_detected_at_0_5'],r['failures_missed_at_0_5'],f"{r['brier']:.4f}") for key,r in diagnostics['summary']['by_prompt_family_id'].items()]),
        '<h2>Overhead and reproducibility</h2>',
        table(['CPU batch','Calls','Median prediction (ms)','p95 (ms)','Hidden summary (ms)'],[(r['batch'],r['calls'],f"{r['predict_median_ms']:.3f}",f"{r['predict_p95_ms']:.3f}",f"{r['cpu_hidden_summary_median_ms']:.3f}") for r in profile['batches']]),
        table(['Live case','Decisions','Capture median (ms)','Predict median (ms)','Combined p95 (ms)'],
            [(r['prompt_id'],r['patch_decisions'],f"{r['capture_median_ms']:.3f}",f"{r['prediction_median_ms']:.3f}",f"{r['combined_p95_ms']:.3f}") for r in controller]),
        f'<p>{profile["parameter_count"]:,} MLP parameters in total. The CPU microbenchmark excludes GPU state transfer; live capture/prediction measurements are listed separately above. Timing cases have only two repeats and a fixed32 warmup: the first adaptive shape can incur backend setup. Concurrent CPU checks/scoring can affect wall time. These are local measurements, not a stable deployment speed estimate. All 18 fresh selected-recipe fits reproduced every weight bit-for-bit on this Windows CPU. PyTorch checkpoint reload and standalone NumPy parity pass. Cross-platform training need not be bit-identical. Shivani reported the shared CPU branch passed 194 tests on her Mac; this expanded model suite has not been executed there by this agent.</p>',
        '<h2>All 18 human-reviewed failures</h2><p>WER misses prosody and odd sounds. Compare pitch, log-mel spectra, voicing, energy and endings. Differences can also be natural variation; none of these diagnostic values created a human label. Some identical text/LLM-state inputs have different outcomes across random seeds, limiting deterministic detection from those inputs alone.</p>'])
    for f in failures:
        sections.append(f'<details><summary>{f["prompt_id"]}, seed {f["seed"]}, patch {f["patch_index"]}, NFE {f["nfe"]}: {html.escape(f["notes"])}</summary><p>Reference</p><audio controls preload="none" src="{f["reference"]}"></audio><p>Human Fail candidate</p><audio controls preload="none" src="{f["candidate"]}"></audio><img loading="lazy" alt="Paired waveform, spectrum, pitch and energy diagnostics" src="{f["figure"]}"></details>')
    sections.extend(['<h2>Tony handoff and remaining validation</h2><p>Load the included model bundle using its NumPy-only predict.py example. Live integration uses training/state_policy_generation.py with each actual patch hidden, pinned teacher revision/float16, and the existing WatAI scheduler/executor. The previous six-input adapter cannot silently load this ten-input schema. Freeze a jointly agreed label protocol, obtain new family-level calibration/reviewed full-policy audio, then evaluate a frozen policy on independent families before production selection.</p>',
        '<p>Unknowns remain unknown. No audio listening verdict or team approval was invented. No message has been sent to Tony or Shivani automatically. Exact source commits, hashes and raw measurements are in evidence/ and SHA256.json.</p>'])
    style='body{max-width:1100px;margin:36px auto;padding:0 22px;font:16px/1.6 system-ui;color:#162c36}h1,h2{line-height:1.25}h2{margin-top:36px}article{border:1px solid #ccdce0;border-radius:12px;padding:22px;margin:24px 0}.notice{background:#fff0d5;padding:20px;border-left:5px solid #b27111}table{border-collapse:collapse;width:100%;font-size:13px}td,th{border:1px solid #d5e1e6;padding:8px;text-align:left}th{background:#edf4f5}audio{width:min(100%,560px)}.strip{display:flex;flex-wrap:wrap;gap:3px;margin-top:12px}.nfe{display:inline-block;padding:6px;border-radius:4px;font:12px monospace;background:#e2e8eb}.n4{background:#85d9c2}.n8{background:#9bd0ee}.n16{background:#f3cc89}.n32{background:#d8dce0}details{margin:15px 0}summary{cursor:pointer}img{max-width:100%}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}a{color:#075d83}'
    style+='.nfe{border:1px solid transparent;cursor:pointer}.nfe.selected{outline:2px solid #1b3441;outline-offset:1px}.decision{background:#f1f5f6;padding:12px;border-radius:6px}.patch-help{font-size:13px;color:#526975}'
    script='''document.querySelectorAll('.result').forEach(result=>{
const audio=result.querySelector('audio'), buttons=[...result.querySelectorAll('.nfe')];
const decisions=JSON.parse(result.querySelector('.decisions').textContent), info=result.querySelector('.decision');
function show(index){index=Math.max(0,Math.min(index,buttons.length-1));buttons.forEach((b,i)=>b.classList.toggle('selected',i===index));
const d=decisions.find(d=>d.patch_index===index);
info.textContent=d?`Patch ${index}: executed NFE ${buttons[index].textContent}.\\nUncalibrated pass estimates: ${[4,8,16,32].map(n=>n+': '+d.pass_probabilities[String(n)].toFixed(4)).join(' | ')}\\n${d.reason}\\nOutside training ranges: ${d.outside_training_feature_range}. State hash: ${d.llm_hidden_hash}`:`Patch ${index}: fixed reference NFE 32.`;}
buttons.forEach((button,index)=>button.addEventListener('click',()=>{audio.currentTime=index*.16;show(index)}));
audio.addEventListener('timeupdate',()=>show(Math.floor(audio.currentTime/.16)));show(0);
});'''
    def document(parts):
        return '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>WatAI patch-adaptive demo</title><style>'+style+'</style><body>'+'\n'.join(parts)+'<script>'+script+'</script></body></html>'
    (output/'START_HERE.html').write_text(document(sections),encoding='utf-8')
    write(output/'SHA256.json',{p.relative_to(output).as_posix():sha(p) for p in sorted(output.rglob('*')) if p.is_file()})
    archive=output.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(output.rglob('*')):
            if p.is_file():z.write(p,output.name+'/'+p.relative_to(output).as_posix())
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    # A smaller shareable demo keeps all new policy audio and decisions, while
    # the large historical failure-audio/figure appendix stays in the full ZIP.
    light=output.with_name(output.name+'_Live_Demo');light.mkdir();(light/'audio').mkdir();(light/'evidence').mkdir()
    first=next(i for i,s in enumerate(sections) if s.startswith('<h2>All 18 human-reviewed'))
    last=next(i for i,s in enumerate(sections) if s.startswith('<h2>Tony handoff'))
    public_pdf='https://github.com/Adaptive-Compute-For-TTS/main/blob/rababb/feature/nfe-predictor-training/nfe-predictor-training/docs/results/patch_state_demo_2026_11_30/DEMO_REPORT.pdf'
    small_sections=sections[:first]+['<h2>Human-reviewed failure analysis</h2><p>The full report contains paired waveforms, spectra, pitch and ending diagnostics for all 18 human failures. This compact demo includes the new full-policy audio; the original review collection is shared separately.</p>']+sections[last:]
    small_sections=[s.replace('href="DEMO_REPORT.pdf"',f'href="{public_pdf}"') for s in small_sections]
    (light/'START_HERE.html').write_text(document(small_sections),encoding='utf-8')
    for name in (model_archive.name,'feature_ablations.csv','quality_vs_compute.csv','actual_gpu_comparisons.csv'):
        shutil.copyfile(output/name,light/name)
    for name in ('live_comparisons.json','live_controller_overhead.json','held_family_error_analysis.json',
                 'inference_profile.json','reproduction.json','release.json','policy.json','fixed_budget_context_baselines.json'):
        shutil.copyfile(output/'evidence'/name,light/'evidence'/name)
    for r in live:
        dest=light/r['portable_audio']
        if not dest.exists():shutil.copyfile(output/r['portable_audio'],dest)
    (light/'README.txt').write_text('Open START_HERE.html after extracting the whole ZIP.\nAll new policy audio is included. Its listening quality is unreviewed.\nThe full scientific PDF link opens GitHub; original pilot-review audio is separate.\nThe model ZIP contains model.npz, checkpoint.pt, preprocessing and shared inference code.\n',encoding='utf-8')
    write(light/'SHA256.json',{p.relative_to(light).as_posix():sha(p) for p in sorted(light.rglob('*')) if p.is_file()})
    light_archive=light.with_suffix('.zip')
    with zipfile.ZipFile(light_archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(light.rglob('*')):
            if p.is_file():z.write(p,light.name+'/'+p.relative_to(light).as_posix())
    with zipfile.ZipFile(light_archive) as z:assert z.testzip() is None
    result={'report':str(output),'archive':str(archive),'archive_bytes':archive.stat().st_size,
            'archive_sha256':sha(archive),'actual_cases':len(cases),'adaptive_cases':len(adaptive),
            'actual_budget_switches':sum(r['within_utterance_budget_switches'] for r in adaptive),
            'human_failures_audited':len(failures),'new_policy_quality_labels':0,'deployment_ready':False,
            'live_demo':str(light),'live_archive':str(light_archive),'live_archive_bytes':light_archive.stat().st_size,
            'live_archive_sha256':sha(light_archive)}
    write(output.with_name(output.name+'_verification.json'),result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--benchmarks',type=Path,nargs='+',required=True)
    a=p.parse_args();print(json.dumps(build(a.output,a.benchmarks),indent=2))
