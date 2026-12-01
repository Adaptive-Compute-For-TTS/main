"""Native-default10/fixed4 fairness report; automatic scores never create labels."""
from __future__ import annotations
import argparse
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

from quality_audit.render_state_demo import read,write,sha,table,csvfile


def build(run,output):
    run,output=Path(run).resolve(),Path(output).resolve()
    if output.exists():raise ValueError('Use a new fairness report')
    report=read(run/'report.json')
    if report['identity']['status']!='complete':raise ValueError('Native comparisons incomplete')
    asr=read(run.with_name(run.name+'-asr')/'scores.json')
    acoustic=read(run.with_name(run.name+'-acoustic')/'scores.json')
    amap={(r['prompt_id'],r['seed'],r['mode']):r for r in asr['results']}
    qmap={(r['prompt_id'],r['seed'],r['mode']):r for r in acoustic['results']}
    output.mkdir(parents=True);(output/'audio').mkdir();(output/'evidence').mkdir()
    for name,value in [('native_benchmark',report),('asr',asr),('acoustics',acoustic)]:write(output/'evidence'/f'{name}.json',value)
    summaries=[];players=[]
    modes=('fixed_32','adaptive','native_default_10','fixed_4')
    for case in report['identity']['cases']:
        group={r['mode']:r for r in report['summary'] if (r['prompt_id'],r['seed'])==(case['prompt_id'],case['seed'])}
        if set(group)!=set(modes):raise ValueError('Missing fair control')
        case_id=html.escape(f"{case['prompt_id']}-seed{case['seed']}",quote=True)
        scope='Frozen unseen prompt' if case['prompt_id'].startswith('state-holdout-') else 'Training-prompt demonstration'
        players.append(f'<section id="{case_id}"><h2>{html.escape(case["text"])}</h2><p>{case["prompt_id"]}, seed {case["seed"]} · {scope}</p><div class="clips">')
        for mode in modes:
            r=group[mode];key=(r['prompt_id'],r['seed'],mode);ar,qr=amap[key],qmap[key]
            source=(run/r['audio_path']).resolve()
            if not source.is_relative_to(run):raise ValueError('Audio escapes run')
            samples,rate=sf.read(source,dtype='float32')
            if (hashlib.sha256(samples.tobytes()).hexdigest()!=r['audio_sha256']
                    or ar['audio_sha256']!=r['audio_sha256'] or qr['audio_sha256']!=r['audio_sha256']):raise ValueError('Stale audio/score identity')
            dest=output/'audio'/(r['audio_sha256']+'.wav')
            if not dest.exists():shutil.copyfile(source,dest)
            summary={'prompt_id':r['prompt_id'],'seed':r['seed'],'mode':mode,'patches':r['num_patches'],
                'duration_s':r['audio_s'],'physical_nfe':r['emitted_nfe'],'mean_nfe':r['emitted_nfe']/r['num_patches'],
                'nfe_saved_vs_32':1-r['emitted_nfe']/group['fixed_32']['emitted_nfe'],
                'nfe_saved_vs_native10':1-r['emitted_nfe']/group['native_default_10']['emitted_nfe'],
                'nfe_saved_vs_fixed4':1-r['emitted_nfe']/group['fixed_4']['emitted_nfe'],
                'asr_wer':ar['asr'].get('wer'),'naturalness':qr['scores']['tts_naturalness:mos_pred'],
                'human_quality':None,'within_utterance_budget_switches':r['within_utterance_budget_switches']}
            summaries.append(summary)
            players.append(f'<article><h3>{mode}</h3><audio controls preload="metadata" src="audio/{dest.name}"></audio><p>{r["emitted_nfe"]} NFEs · {r["num_patches"]} patches · {r["audio_s"]:.2f}s audio · WER {summary["asr_wer"]} · automatic naturalness {summary["naturalness"]:.3f} · listening quality: <strong>unreviewed</strong></p><p class="budgets">Actual patch NFEs: {html.escape(str(r["nfe_per_patch"]))}</p><details><summary>ASR transcript</summary><p>{html.escape(ar["asr"].get("transcript") or "Not available")}</p></details></article>')
            if mode=='adaptive' and r.get('decisions'):
                decisions=r['decisions']
                if ([d['patch_index'] for d in decisions]!=list(range(r['num_patches']))
                        or [d['nfe'] for d in decisions]!=r['nfe_per_patch']):raise ValueError('Adaptive explanation differs from executed schedule')
                explanation=table(['Patch','NFE','P4','P8','P16','P32','Outside training range'],
                    [(d['patch_index'],d['nfe'],*[f"{d['pass_probabilities'][str(n)]:.3f}" for n in (4,8,16,32)],d['outside_training_feature_range']) for d in decisions])
                players[-1]=players[-1][:-len('</article>')]+('<details><summary>Why the model chose these patch budgets</summary>'
                    '<p>Zero-based patch index; uncalibrated pass estimates with preset cutoff .95. '
                    'The heads are independent and need not increase with NFE. There is no trained NFE10 head. '
                    'Outside-range flags are diagnostic and do not veto this experimental policy.</p>'+explanation+'</details></article>')
        players.append('</div><a href="#top">Back to examples</a></section>')
    write(output/'evidence/comparison.json',summaries);csvfile(output/'native_comparison.csv',summaries)
    adaptive=[r for r in summaries if r['mode']=='adaptive']
    statement=f'Compare four policies across {len(adaptive)} matched examples. Evaluation counts measure compute; overall quality depends on pronunciation, natural intonation, speaker continuity and audible artifacts. Listen to the clips alongside the automatic diagnostics before drawing quality–compute conclusions.'
    totals={mode:sum(r['physical_nfe'] for r in summaries if r['mode']==mode) for mode in modes}
    write(output/'evidence/aggregate_compute.json',{'physical_nfe_by_policy':totals,'human_quality_labels':0,
        'adaptive_saved_vs_native10':1-totals['adaptive']/totals['native_default_10'],
        'scope':'Total physical evaluations over selected cases, not quality-adjusted savings or wall time'})
    links=' · '.join(f'<a href="#{html.escape(str(c["prompt_id"]),quote=True)}-seed{c["seed"]}">{html.escape(c["text"])}</a>' for c in report['identity']['cases'])
    intro=['<h1 id="top">Four-way dots.tts audio comparison</h1>',f'<p class="notice">{statement} All new full-policy listening verdicts are absent.</p>',
        f'<p>{len(adaptive)} matched examples, {len(summaries)} playable clips. Pick a prompt, then listen to its four policies. Only one player plays at a time. Fixed4 is an explicit budget on the same SOAR checkpoint; it is not a second default.</p><nav>{links}</nav>',
        '<p><a href="NATIVE_COMPARISON.pdf">Printable comparison</a> · <a href="native_comparison.csv">Exact CSV</a></p>',
        '<p>Our pinned SOAR runtime defaults to Euler with 10 steps, CFG 1.2 and speaker scale 1.5. Fixed32 is a deliberately high-compute reference, not the native default. The four-NFE distilled release is a separate checkpoint and is not evaluated here. <a href="https://huggingface.co/dots-studio/dots.tts-soar">Official model card</a>.</p>',
        '<p>The native-default and fixed4 clips use the original dots.tts Euler solver. A read-only scheduler returns the unchanged configured budget; a counter verifies actual vector-field evaluations for every patch. Default10 omits sampling overrides. Checkpoint, prompt, seed, precision and other generation settings match. Existing fixed32/adaptive audio is authenticated and reused; there is no relative wall-time or repeated-waveform claim for this comparison.</p>',
        '<aside class="feature-extractor"><h3>How the feature extractor works</h3><p>Before each patch, our shared feature pipeline counts characters, words, punctuation and digits, and calculates average word length. It adds the patch index and four PCA values compressed from the current 1,536-value LLM hidden state. These make ten numerical inputs. Saved normalization keeps their scales consistent. Training and live inference use the same calculations, feature order, PCA and normalization.</p><p><strong>Text + patch position + current LLM context → 10 prepared inputs → three MLPs → an NFE choice.</strong></p></aside>',
        table(['Case','Policy','NFEs','Saved vs32','Saved vs default10','Saved vs4','WER','Automatic naturalness'],
            [(r['prompt_id'],r['mode'],r['physical_nfe'],f"{100*r['nfe_saved_vs_32']:.1f}%",f"{100*r['nfe_saved_vs_native10']:.1f}%",f"{100*r['nfe_saved_vs_fixed4']:.1f}%",r['asr_wer'],f"{r['naturalness']:.3f}") for r in summaries]),
        f'<p>A negative saving means MORE compute than that baseline. Durations/patch counts can differ, so cost differences must be read with the words, prosody and complete audio. WER misses weird sounds and intonation; naturalness scores also do not replace human listening. These are {len(adaptive)} selected cases, including {sum(c["prompt_id"].startswith("state-holdout-") for c in report["identity"]["cases"])} frozen unseen prompts, not an independent population quality study.</p>',
        '<p>The predictor was frozen before these comparisons. Its supported trained budgets are 4/8/16/32. Native default10 is included as a reference control. Human listening, broader reviewed contexts and calibration are needed to assess which policy meets the quality requirement at the lowest compute.</p>']
    css='body{max-width:1150px;margin:35px auto;padding:0 22px;font:16px/1.6 system-ui;color:#18303b}h1,h2{line-height:1.25}h2{margin-top:36px}.notice{padding:20px;background:#fff0d8;border-left:5px solid #b57416}table{width:100%;border-collapse:collapse;font-size:13px}td,th{padding:8px;border:1px solid #d5e0e5;text-align:left}th{background:#eef5f6}article{padding:16px;border:1px solid #d5e0e5;border-radius:10px;margin:16px 0}audio{width:min(100%,570px)}.budgets{overflow-wrap:anywhere;font:13px monospace}a{color:#08628b}'
    css+=' .clips{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}.clips article{margin:0}section{margin-top:36px}nav{padding:14px;background:#eef5f6}nav a{display:inline-block;margin:5px}audio{width:100%}.feature-extractor{padding:16px;background:#eef5f6;border-left:5px solid #21868c}.feature-extractor h3{margin-top:0}@media(max-width:700px){.clips{grid-template-columns:1fr}}'
    playback='<script>document.querySelectorAll("audio").forEach(a=>a.addEventListener("play",()=>document.querySelectorAll("audio").forEach(b=>{if(a!==b)b.pause()})))</script>'
    (output/'START_HERE.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Native dots.tts comparison</title><style>'+css+'</style><body>'+'\n'.join(intro+players)+playback+'</body></html>',encoding='utf-8')
    with PdfPages(output/'NATIVE_COMPARISON.pdf') as pdf:
        fig,ax=plt.subplots(figsize=(12,8));ax.axis('off')
        ax.text(.02,.96,'Four-way audio quality and compute comparison',fontsize=19,va='top')
        ax.text(.02,.88,statement,fontsize=11,wrap=True,va='top')
        ax.text(.02,.72,f'Same SOAR checkpoint, prompts, seeds and default sampling settings. Physical native calls checked.\n{len(adaptive)} selected case(s); all full-policy listening outcomes unreviewed. WER/NISQA are diagnostics.\nNo wall-time or repeatability comparison. The distilled four-NFE model is not tested.\nThe fixed32 baseline is a reference setting, not the native default.',fontsize=11,va='top')
        ax.text(.02,.50,'Total physical denoiser evaluations over these selected prompts:\n'+'\n'.join(f'{mode}: {total}' for mode,total in totals.items()),fontsize=13,va='top')
        ax.text(.02,.28,'Reusable feature extractor: prepares ten inputs before each patch.\n'
            'Five text statistics + patch index + four PCA values from the current LLM hidden state.\n'
            'Saved normalization, PCA and feature order are shared by training and inference.\n'
            'The three MLPs use these inputs to estimate pass scores and choose an NFE.',fontsize=11,va='top')
        pdf.savefig(fig);plt.close(fig)
        # Two examples per page keeps tables and plots readable as the demo grows.
        cases=report['identity']['cases']
        for start in range(0,len(cases),2):
            page_cases=cases[start:start+2]
            keys={(c['prompt_id'],c['seed']) for c in page_cases}
            group_rows=[r for r in summaries if (r['prompt_id'],r['seed']) in keys]
            fig,ax=plt.subplots(figsize=(12,8));ax.axis('off')
            ax.text(.02,.96,'Matched audio / compute results',fontsize=18,va='top')
            cells=[[r['prompt_id'],r['mode'],r['physical_nfe'],f"{100*r['nfe_saved_vs_native10']:.1f}%",r['asr_wer'],f"{r['naturalness']:.3f}"] for r in group_rows]
            tab=ax.table(cellText=cells,colLabels=['Case','Policy','NFEs','Saved vs10','WER','Naturalness'],bbox=[.01,.32,.98,.52],cellLoc='left');tab.auto_set_font_size(False);tab.set_fontsize(10)
            ax.text(.02,.23,'\n'.join(c['text'] for c in page_cases)+'\nAll listening outcomes unreviewed. Negative savings mean MORE compute.',fontsize=11,va='top')
            pdf.savefig(fig);plt.close(fig)
            fig,axes=plt.subplots(1,len(page_cases),figsize=(12,5),squeeze=False)
            for ax,case in zip(axes[0],page_cases):
                group=[r for r in group_rows if (r['prompt_id'],r['seed'])==(case['prompt_id'],case['seed'])]
                ax.bar(range(4),[r['physical_nfe'] for r in group],color=['#9da9ad','#bd6a38','#21868c','#75aa8c'])
                ax.set_xticks(range(4),[r['mode'] for r in group],rotation=25,ha='right');ax.set(title=case['prompt_id'],ylabel='Actual denoiser evaluations')
            fig.suptitle('Compute comparison; quality remains unreviewed');fig.tight_layout();pdf.savefig(fig);plt.close(fig)
    write(output/'SHA256.json',{p.relative_to(output).as_posix():sha(p) for p in sorted(output.rglob('*')) if p.is_file()})
    archive=output.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(output.rglob('*')):
            if p.is_file():z.write(p,output.name+'/'+p.relative_to(output).as_posix())
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    result={'report':str(output),'zip':str(archive),'zip_sha256':sha(archive),'zip_bytes':archive.stat().st_size,
            'matched_cases':len(adaptive),'comparison_rows':len(summaries),'new_human_labels':0,'deployment_ready':False}
    write(output.with_name(output.name+'_verification.json'),result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(build(a.run,a.output),indent=2))
