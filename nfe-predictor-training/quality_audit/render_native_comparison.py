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
        players.append(f'<h2>{html.escape(case["text"])}</h2><p>{case["prompt_id"]}, seed {case["seed"]}</p>')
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
    write(output/'evidence/comparison.json',summaries);csvfile(output/'native_comparison.csv',summaries)
    adaptive=[r for r in summaries if r['mode']=='adaptive']
    more=sum(r['nfe_saved_vs_native10']<0 for r in adaptive)
    statement=f'On these {len(adaptive)} selected cases, the adaptive policy uses MORE physical NFEs than native default10 on {more} case(s). This does not establish a quality–compute advantage over the native default.'
    intro=['<h1>Does the adaptive model beat default dots.tts?</h1>',f'<p class="notice">{statement} All new full-policy listening verdicts are absent.</p>',
        '<p><a href="NATIVE_COMPARISON.pdf">Printable comparison</a> · <a href="native_comparison.csv">Exact CSV</a></p>',
        '<p>Our pinned SOAR runtime defaults to Euler with 10 steps, CFG 1.2 and speaker scale 1.5. Fixed32 is a deliberately high-compute reference, not the native default. The four-NFE distilled release is a separate checkpoint and is not evaluated here. <a href="https://huggingface.co/dots-studio/dots.tts-soar">Official model card</a>.</p>',
        '<p>The native-default and fixed4 clips use the original dots.tts Euler solver. A read-only scheduler returns the unchanged configured budget; a counter verifies actual vector-field evaluations for every patch. Default10 omits sampling overrides. Checkpoint, prompt, seed, precision and other generation settings match. Existing fixed32/adaptive audio is authenticated and reused; there is no relative wall-time or repeated-waveform claim for this comparison.</p>',
        table(['Case','Policy','NFEs','Saved vs32','Saved vs default10','Saved vs4','WER','Automatic naturalness'],
            [(r['prompt_id'],r['mode'],r['physical_nfe'],f"{100*r['nfe_saved_vs_32']:.1f}%",f"{100*r['nfe_saved_vs_native10']:.1f}%",f"{100*r['nfe_saved_vs_fixed4']:.1f}%",r['asr_wer'],f"{r['naturalness']:.3f}") for r in summaries]),
        '<p>A negative saving means MORE compute than that baseline. Durations/patch counts can differ, so cost differences must be read with the words, prosody and complete audio. WER misses weird sounds and intonation; naturalness scores also do not replace human listening. These are two selected training-prompt cases, not an independent population quality study.</p>',
        '<p>The predictor was frozen before these comparisons. It has no trained NFE10 head because the reviewed patch labels cover 4/8/16/32 only. Better calibration and reviewed unseen contexts are needed; savings against32 alone cannot justify using the model instead of the native default.</p>']
    css='body{max-width:1150px;margin:35px auto;padding:0 22px;font:16px/1.6 system-ui;color:#18303b}h1,h2{line-height:1.25}h2{margin-top:36px}.notice{padding:20px;background:#fff0d8;border-left:5px solid #b57416}table{width:100%;border-collapse:collapse;font-size:13px}td,th{padding:8px;border:1px solid #d5e0e5;text-align:left}th{background:#eef5f6}article{padding:16px;border:1px solid #d5e0e5;border-radius:10px;margin:16px 0}audio{width:min(100%,570px)}.budgets{overflow-wrap:anywhere;font:13px monospace}a{color:#08628b}'
    (output/'START_HERE.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Native dots.tts comparison</title><style>'+css+'</style><body>'+'\n'.join(intro+players)+'</body></html>',encoding='utf-8')
    with PdfPages(output/'NATIVE_COMPARISON.pdf') as pdf:
        fig,ax=plt.subplots(figsize=(12,8));ax.axis('off')
        ax.text(.02,.96,'Native-default10 / fixed4 fairness comparison',fontsize=19,va='top')
        ax.text(.02,.88,statement,fontsize=11,wrap=True,va='top')
        cells=[[r['prompt_id'],r['mode'],r['physical_nfe'],f"{100*r['nfe_saved_vs_native10']:.1f}%",r['asr_wer'],f"{r['naturalness']:.3f}"] for r in summaries]
        tab=ax.table(cellText=cells,colLabels=['Case','Policy','NFEs','Saved vs10','WER','Naturalness'],bbox=[.01,.29,.98,.48],cellLoc='left');tab.auto_set_font_size(False);tab.set_fontsize(10)
        ax.text(.02,.21,'Same SOAR checkpoint, prompts, seeds and default sampling settings. Physical native calls checked.\nTwo selected cases; all full-policy listening outcomes unreviewed. WER/NISQA are diagnostics.\nNo wall-time or repeatability comparison. The distilled four-NFE model is not tested.\nThe fixed32 baseline is a reference setting, not the native default.',fontsize=11,va='top');pdf.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(1,len(adaptive),figsize=(12,5),squeeze=False)
        for ax,case in zip(axes[0],report['identity']['cases']):
            group=[r for r in summaries if (r['prompt_id'],r['seed'])==(case['prompt_id'],case['seed'])]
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
