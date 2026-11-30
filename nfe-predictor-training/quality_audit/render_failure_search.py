"""Export CSV-10 scientific figures, a PDF and portable audio/evidence report.

The optional discovery run must be complete. It supplies no human labels.
Uses the separate requirements-quality environment; no generation or training.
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

from quality_audit.summarize import _failure_plot

PROJECT=Path(__file__).resolve().parents[1]
RESULTS=PROJECT/'docs/results/failure_search_csv10_2026_11_30'
SNAPSHOT=PROJECT/'datasets/patch_pilot_v1/review_updates/2026-11-30_csv10'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def rows(path):return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def table(headers,data):
    escape=lambda value:html.escape(str(value))
    return '<table><tr>'+''.join('<th>'+escape(x)+'</th>' for x in headers)+'</tr>'+''.join(
        '<tr>'+''.join('<td>'+escape(x)+'</td>' for x in row)+'</tr>' for row in data)+'</table>'


def build(output,audio_root,waveforms,*,discovery=None,discovery_acoustics=None,discovery_review=None):
    output,audio_root=Path(output).resolve(),Path(audio_root).resolve()
    if output.exists():raise ValueError('Use a new report directory')
    data=rows(SNAPSHOT/'observations.training_v2.jsonl')
    if sum(r['quality_pass'] is False for r in data)!=9 or sum(r['quality_pass'] is True for r in data)!=37:
        raise ValueError('This report is frozen to the final nightly CSV-10 snapshot')
    old,new=read(RESULTS/'previous_model_corrected_policy.json'),read(RESULTS/'updated_model_policy.json')
    study=read(RESULTS/'feature_study.json');policy=read(RESULTS/'feature_policy_audit.json')
    findings=read(RESULTS/'failure_search.json')
    fallback=read(RESULTS/'selector_fallback_diagnosis.json')
    diagnostic={(r['comparison_id'],r['nfe']):r for r in rows(RESULTS/'paired_acoustic_diagnostics.jsonl')}
    source_hash=sha(SNAPSHOT/'observations.training_v2.jsonl')
    if any(x['source_sha256']!=source_hash for x in (old,new,study,policy,findings,fallback)):
        raise ValueError('Report inputs do not share the corrected label snapshot')
    output.mkdir(parents=True);(output/'figures').mkdir();(output/'audio').mkdir()
    shutil.copytree(SNAPSHOT,output/'reviewed_dataset')
    shutil.copytree(RESULTS,output/'results')
    archive=PROJECT/'model_artifacts/v2_csv10_research/WATai_NFE_Predictor_v2-csv10-research_Candidate.zip'
    shutil.copyfile(archive,output/archive.name)
    for name in ('README.md','CPU_SETUP.md','requirements-cpu.txt','requirements-inference.txt'):
        source=PROJECT/name
        if source.exists():shutil.copyfile(source,output/('repository_'+name))
    failures=[r for r in data if r['quality_pass'] is False]
    controls=[]
    for budget in (4,8,16,32):
        candidates=[r for r in data if r['nfe']==budget and r['quality_pass'] is True]
        controls.append(min(candidates,key=lambda r:(r['prompt_family_id']=='p001',r['patch_index'])))
    copied={}
    def audio_path(row,side):
        source=(audio_root/row[side+'_audio_path']).resolve()
        if not source.is_relative_to(audio_root):raise ValueError('Reviewed audio escapes original package')
        samples,rate=sf.read(source,dtype='float32')
        digest=hashlib.sha256(samples.tobytes()).hexdigest()
        if digest!=row[side+'_audio_sha256'] or rate!=row[side+'_sample_rate']:
            raise ValueError('Reviewed audio identity changed')
        relative='audio/'+digest+'.wav'
        if relative not in copied:
            shutil.copyfile(source,output/relative);copied[relative]=digest
        return relative
    cards=[]
    for r in failures+controls:
        cards.append({'row':r,'reference':audio_path(r,'reference'),'candidate':audio_path(r,'candidate')})

    fresh=[];discovery_summary=None
    if discovery is not None:
        discovery=Path(discovery).resolve()
        runtime=read(discovery/'rocm_runtime.json');equivalence=read(discovery/'equivalence.json')
        if runtime.get('status')!='collection_completed' or runtime.get('exit_code')!=0 or not equivalence.get('passed'):
            raise ValueError('Discovery collection did not pass native completion/equivalence checks')
        fresh=rows(discovery/'observations.scored.jsonl')
        if len(fresh)!=36 or any(r.get('quality_pass') is not None for r in fresh):
            raise ValueError('Expected 36 unreviewed discovery observations')
        if any(not r['matched_context'] or not r['audio_integrity_verified'] for r in fresh):
            raise ValueError('Discovery state/noise/audio checks did not all pass')
        root=output/'new_audio_review';root.mkdir()
        evidence=root/'collection';evidence.mkdir()
        mapping={};traces=set()
        for r in fresh:
            for side in ('reference','candidate'):
                source=Path(r[side+'_audio_path']).resolve()
                if not source.is_relative_to(discovery):raise ValueError('Discovery audio escapes its collection')
                samples,rate=sf.read(source,dtype='float32');digest=hashlib.sha256(samples.tobytes()).hexdigest()
                if digest!=r[side+'_audio_sha256'] or rate!=r[side+'_sample_rate']:raise ValueError('Discovery waveform mismatch')
                relative=source.relative_to(discovery)
                destination=evidence/relative;destination.parent.mkdir(parents=True,exist_ok=True)
                if source not in traces:
                    shutil.copyfile(source,destination)
                    shutil.copyfile(source.with_name('trace.json'),destination.with_name('trace.json'))
                    traces.add(source)
                mapping['audio/'+digest+'.wav']='collection/'+relative.as_posix()
        for name in ('experiment.json','equivalence.json','rocm_runtime.json','observations.unscored.jsonl','observations.scored.jsonl'):
            shutil.copyfile(discovery/name,evidence/name)
        for name in ('summary.json','findings.jsonl','listening_review_template.csv','START_HERE.html'):
            source=Path(discovery_review)/name
            value=source.read_text(encoding='utf-8')
            if name.endswith(('.html','.csv')):
                for a,b in mapping.items():value=value.replace(a,b)
            (root/name).write_text(value,encoding='utf-8')
        shutil.copyfile(Path(discovery_acoustics)/'diagnostics.jsonl',root/'automatic_acoustic_diagnostics.jsonl')
        shutil.copyfile(Path(discovery_acoustics)/'summary.json',root/'automatic_acoustic_provenance.json')
        discovery_summary={'observations':len(fresh),'original_wav_files':len(traces),'unique_waveform_hashes':len(mapping),
            'matched_contexts':sum(r['matched_context'] for r in fresh),'human_labels':0,
            'reference_equivalence':True,'native_exit_code':0,
            'signal_valid_candidates':sum((r.get('candidate_validation') or {}).get('ok') is True for r in fresh),
            'source_sha256':sha(discovery/'observations.scored.jsonl'),'runtime':runtime,
            'automatic_findings':read(Path(discovery_review)/'summary.json')}
        write(root/'discovery_verification.json',discovery_summary)

    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130})
    figures=[]
    with PdfPages(output/'NFE_RESEARCH_REPORT.pdf') as pdf:
        def page(fig,name):
            fig.tight_layout();fig.savefig(output/'figures'/f'{name}.png',bbox_inches='tight')
            pdf.savefig(fig,bbox_inches='tight');plt.close(fig);figures.append(name)
        fig=plt.figure(figsize=(11.7,8.3));fig.text(.06,.92,'WatAI patch-level predictor: CSV-10 research report',fontsize=19,weight='bold')
        paragraphs=[
          ('Reviewed source', '49 decisions: 37 Pass, 9 Fail, 3 Unknown. 46 known labels in 13 contexts / 3 families.\nAll 9 reviewed failures have WER zero. Five failures are at NFE 4.'),
          ('Target', 'Predict per-budget quality pass estimates before each patch. Six inputs: five prompt\ntext statistics + patch index. No hidden TTS states or target audio are model inputs.\nReview players play the whole clip; only one target patch was changed.'),
          ('Measured policy tradeoff', 'Old v1.1 on corrected labels: 0.709% isolated emitted NFE saved; 8 Pass / 4 Fail / 60 Unknown.\nUpdated candidate at preset .95: 0% saved; 12 Pass / 0 Fail / 60 Unknown.\nThis does not demonstrate quality-safe compute savings.'),
          ('Features and training', 'Six recipes / 72 fits; 108 feature/seed/scope/cutoff summaries. Canonical model: 20 epochs,\nseed 42, 6 → 64 → 32 → 9. PCA1 counts have the lowest development Brier, but miss failures.\nDevelopment folds were used for selection; they are not an untouched final test.'),
          ('New discovery audio', ('36 further matched, scored observations; native exit 0 and exact reference equivalence.\nAll new audio remains unreviewed. No old listening label is reused.' if fresh else 'Not included in this export. Existing reviewed evidence is separate from new collection.')),
          ('Scope and verification', 'User-authorized initial testing: rababb-human-listening-initial-test-v1. Final team approval absent.\n245 CPU tests passed / 5 optional skips. Updated weights match Tony adapter exactly in 72 cases.\nMac wheels reviewed; no Mac tests executed. See START_HERE.html for playable audio.')]
        for y,(heading,body) in zip([.83,.70,.57,.41,.25,.13],paragraphs):
            fig.text(.06,y,heading,fontsize=12,weight='bold',va='top');fig.text(.06,y-.035,body,fontsize=10.5,va='top',linespacing=1.5)
        pdf.savefig(fig);plt.close(fig)
        budgets=(4,8,16,32);fig,axes=plt.subplots(1,2,figsize=(11.7,6))
        bottom=np.zeros(4)
        for value,label,color in [(True,'Human Pass','#329d75'),(False,'Human Fail','#d55e50'),(None,'Unknown','#cbd3da')]:
            values=np.array([sum(r['nfe']==b and r['quality_pass'] is value for r in data) for b in budgets])
            axes[0].bar([str(b) for b in budgets],values,bottom=bottom,label=label,color=color);bottom+=values
        axes[0].set(xlabel='NFE',ylabel='Observations (72 per budget)',title='Actual human outcome coverage');axes[0].legend()
        names=['Old v1.1','Corrected candidate'];selected=[old['policies']['guarded_t0.95'],new['policies']['guarded_t0.95']]
        axes[1].bar(names,[100*r['isolated_intervention_nfe_saved_fraction'] for r in selected],color=['#d55e50','#2876a8'])
        axes[1].set(ylabel='Isolated emitted NFE saved (%)',title='Preset .95: old labels versus corrected training')
        for i,r in enumerate(selected):axes[1].text(i,.05,f"{r['known_pass']} Pass / {r['known_fail']} Fail\n{r['unknown']} Unknown",ha='center')
        fig.suptitle('Sparse reviewed evidence limits quality claims; counts are not wall-clock speedups')
        page(fig,'01_review_coverage_and_corrected_policy')
        recipes=study['feature_comparison'];fig,axes=plt.subplots(1,2,figsize=(11.7,6))
        axes[0].bar(range(len(recipes)),[r['mean_brier'] for r in recipes],yerr=[r['seed_std_brier'] for r in recipes],capsize=3,color='#2876a8')
        axes[0].axhline(study['constant_always_pass_brier_on_reviewed_labels'],color='#d55e50',ls='--',label='Always-Pass')
        axes[0].set_xticks(range(len(recipes)),[r['spec'] for r in recipes],rotation=30,ha='right');axes[0].set(ylabel='Brier (lower better)',title='Development mean; seed SD, not confidence intervals');axes[0].legend()
        overhead=study['overhead'];axes[1].bar(range(len(overhead)),[r['timings']['numpy_features_normalization_forward']['median_ms'] for r in overhead],color='#329d75')
        axes[1].set_xticks(range(len(overhead)),[r['spec'] for r in overhead],rotation=30,ha='right');axes[1].set(ylabel='Warm CPU overhead (ms)',title='Feature + normalization + forward; GPU discovery active')
        fig.suptitle('72 fitted models; a preliminary development ranking, not final configuration selection')
        page(fig,'02_feature_ablation_and_overhead')
        fig,ax=plt.subplots(figsize=(11.7,6));colors=plt.cm.tab10.colors
        for i,recipe in enumerate(recipes):
            group=[r for r in policy['summaries'] if r['feature']==recipe['spec'] and r['scope']=='development_family_holdout' and r['threshold']==.5]
            ax.scatter([100*r['isolated_intervention_nfe_saved_fraction'] for r in group],[r['known_fail'] for r in group],label=recipe['spec'],color=colors[i],s=65,alpha=.7)
        ax.scatter([0],[0],marker='X',s=120,color='black',label='All recipes at .95: reference fallback')
        ax.set(xlabel='Isolated emitted NFE saved (%)',ylabel='Selected reviewed failures (unknowns excluded)',title='Development cutoff sensitivity: .5 points; .95 reference control\n18 comparison contexts / seed; unknown selected outcomes remain unknown')
        ax.legend(fontsize=8);page(fig,'03_feature_policy_cost_failure_tradeoff')
        example=[r for r in fallback['reviewed_nfe4'] if r['prompt_id']=='p001' and r['seed']==42]
        fig,ax=plt.subplots(figsize=(11.7,6))
        x=[r['patch_index'] for r in example];y=[r['pass_probabilities']['4'] for r in example]
        ax.plot(x,y,'o-',color='#2876a8',label='Uncalibrated NFE-4 score')
        ax.axhline(.95,color='#d55e50',ls='--',label='Preset selector cutoff (.95)')
        for r in example:
            ax.annotate('Human Pass' if r['quality_pass'] else 'Human Fail',
                        (r['patch_index'],r['pass_probabilities']['4']),xytext=(0,12),textcoords='offset points',ha='center')
        ax.set(xlabel='Kettle prompt, seed 42: target patch index',ylabel='Model score (not calibrated probability)',
               ylim=(0,1.05),title='Actual patch labels differ; weak model scores all trigger reference fallback\nIn-sample diagnosis only; no threshold was selected from these points')
        ax.legend();page(fig,'04_why_the_selector_falls_back')
        for r in failures:
            key=(r['comparison_id'],r['nfe']);name=f"failure_{r['prompt_id']}_s{r['seed']}_p{r['patch_index']}_nfe{r['nfe']}"
            destination=output/'figures'/f'{name}.png'
            _failure_plot(diagnostic[key],r,audio_root,Path(waveforms),destination)
            image=plt.imread(destination);fig,ax=plt.subplots(figsize=(11.7,10));ax.imshow(image);ax.axis('off')
            pdf.savefig(fig,bbox_inches='tight');plt.close(fig);figures.append(name)

    policy_table=table(['Policy','Emitted NFE saved','Human Pass','Human Fail','Unknown'],[
        ['Old v1.1 / .95','0.709%',8,4,60],['Corrected candidate / .95','0%',12,0,60]])
    parts=['<h1>WatAI patch-level NFE predictor: final nightly CSV 10</h1>',
      '<p class="notice"><strong>Research candidate; final quality–compute validation is incomplete.</strong> The corrected data has 37 Pass, 9 Fail and 242 unknown outcomes. '
      'All nine human failures have zero WER. No agent listening verdict or final team approval was generated.</p>',
      f'<p><a href="NFE_RESEARCH_REPORT.pdf">Printable PDF</a> · <a href="{archive.name}">Updated model ZIP</a> · <a href="reviewed_dataset/README.md">Reviewed dataset</a> · <a href="results/feature_policy_summary.csv">Feature/policy CSV</a></p>',
      '<h2>Target and current outcome</h2><p>The six-input/nine-output MLP estimates quality pass probability before each patch from five prompt text statistics and patch index. '
      'It has no hidden TTS states or target audio inputs. Default recommendation is 32; untrained 6/10/12/20/24 heads remain null. '
      'The updated canonical candidate uses 20 epochs and fixed seed 42. It falls back to 32 everywhere at the preset .95 cutoff on this pilot.</p>',policy_table,
      '<p>Each listening player plays a complete utterance with many approximately 160-ms patches. Only the specified target patch uses the candidate budget; other patches use 32. '
      'The whole-clip review labels the effect of that one controlled intervention and is not copied to every patch. '
      'The adaptive benchmark called the model before every patch, but the shown examples had constant chosen budgets; useful within-phrase NFE switching has not been demonstrated.</p>',
      '<p>These are actual NFE counts from isolated single-target-patch interventions, not whole-policy timing savings. '
      'With 60 unknown outcomes, zero reviewed selected failures is not a quality guarantee. Old zero-failure reports describe superseded label snapshots. '
      'The older 70%/83% full-generation speedups used a different trajectory with unreviewed audio and do not establish quality preservation.</p>',
      '<h2>Listen to the actual reviewed failures and success controls</h2><p>Labels below are Rababb’s attested reviews. '
      'Natural intonation variation is acceptable; unnatural or meaning-changing intonation fails. Voice-preservation failures also appear. '
      'Listen to the whole utterance and the changed patch with context; WER alone misses these defects.</p>']
    parts.append('<h2>Why it currently returns 32</h2><p>The default API explicitly returns reference 32. '
      'With experimental selection enabled, 48 of 72 contexts exceed training feature ranges; 24 have no score reaching .95. '
      'This is a fallback rule, not a learned conclusion that 32 is optimal. At NFE 4, the kettle seed-42 patches 0 and 8 failed '
      'and patch 15 passed, with scores .5542, .5774 and .5974. All are below .95.</p>'
      '<p>The model also receives identical inputs for p004 patch 0 across seeds 42 and 43, although one passed and one failed. '
      'The next experiment needs richer pre-patch state features, broader reviewed data, separate calibration and held-out full-policy evaluation. '
      'Existing hidden-state hashes cannot reconstruct the hidden vectors. Lowering the cutoff alone does not establish quality-safe adaptation.</p>')
    for c in cards:
        r=c['row'];label='Human Fail' if r['quality_pass'] is False else 'Human Pass control'
        title=f"{label}: {r['prompt_id']}, seed {r['seed']}, patch {r['patch_index']}, NFE {r['nfe']}"
        note=(r.get('manual_review') or {}).get('notes','')
        parts.append('<section><h3>'+html.escape(title)+'</h3><p>'+html.escape(r['text'])+'</p><p>'+html.escape(note)+'</p>'
                     f'<p>Reference 32</p><audio controls preload="none" src="{c["reference"]}"></audio>'
                     f'<p>Candidate {r["nfe"]}</p><audio controls preload="none" src="{c["candidate"]}"></audio></section>')
    parts+=['<h2>Feature experiments and limitations</h2><p>Six recipes / 72 fits, three development families and seeds 42/43/44. '
      'PCA1 basic-plus-rich counts has the lowest observed mean Brier (0.176298), but misses 4/7/8 of nine failures across seeds at cutoff .5. '
      'The canonical baseline has mean Brier 0.185978 versus 0.195652 for always-Pass; seed-42 development predictions still miss all nine failures at .5. '
      'All recipes fall back to 32 at the .95 preset in development. No final best quality–speed model is established. '
      'The folds were used for selection, not untouched final testing. Microbenchmark timings were collected while GPU discovery was active.</p>',
      '<h2>Automatic analysis is separate from human labels</h2><p>Signal checks, ASR, paired NISQA and waveform/spectral/ending/voicing differences identify review candidates. '
      'Exploratory flags catch all five currently reviewed NFE-4 failures but miss other heard failures and flag human Pass samples. '
      'The reviewed subset is small and selected; these are descriptive counts, not validated detection rates. Estimated pitch is uncertain and spectral changes can reflect acceptable prosody. '
      'All such features are post-generation diagnostics, not inputs to this predictor.</p>']
    if discovery_summary:
        parts+=['<h2>New controlled discovery audio</h2><p>36 additional observations cover seed 44, three prompt families and three target positions at budgets 4/8/16/32. '
                'Native exit code is zero, reference equivalence is exact and every recorded state/noise/audio match passes. '
                '<strong>No new full listening labels exist.</strong> Candidate failures and low-risk examples from automatic checks remain suggestions.</p>'
                '<p><a href="new_audio_review/START_HERE.html">Open the new audio review page</a> · '
                '<a href="new_audio_review/discovery_verification.json">Collection verification</a></p>']
    parts+=['<h2>Figures</h2>']
    for name in figures:parts.append(f'<details><summary>{html.escape(name)}</summary><img src="figures/{name}.png" alt="{html.escape(name)}"></details>')
    parts+=['<h2>Reproducibility and remaining work</h2><p>Python 3.11 and pinned CPU requirements; training is independent of GPU TTS. '
      '245 CPU tests pass with five optional skips; the shared branch passes 194 with three skips. The updated weights exactly match Tony’s pinned NumPy adapter in 72 cases. '
      'Live serving integration and rollout validation remain separate. Mac wheels were reviewed; no Mac tests were executed. Cross-platform bits may differ.</p>'
      '<p>Broader independent reviewed families, actual final protocol approval, calibration and an untouched final evaluation remain necessary. '
      'The team’s archived 486 request-level clips provide useful prompts and diagnostic leads but were not copied into patch targets. '
      'NISQA weights are external, upstream noncommercial research assets and are not bundled with this model.</p>'
      '<p>Source and commands: <a href="https://github.com/Adaptive-Compute-For-TTS/main/blob/rababb/feature/nfe-predictor-training/nfe-predictor-training/docs/failure_search.md">research report on GitHub</a>. '
      'The original CSV-10 source, exact protocol scope, model reproduction command and all hashes are retained in this package.</p>']
    document='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>WatAI CSV-10 research report</title><style>body{font:16px/1.6 system-ui;max-width:1100px;margin:35px auto;padding:0 22px;color:#192d3c}h1,h2{line-height:1.25}h2{margin-top:35px}section{border:1px solid #d6e0e6;padding:18px;margin:16px 0}table{border-collapse:collapse;width:100%}td,th{border:1px solid #d6e0e6;padding:9px;text-align:left}th{background:#edf3f6}.notice{background:#fff1d7;padding:20px;border-left:5px solid #b87c19}audio{width:100%;max-width:650px}img{max-width:100%}details{margin:18px 0}a{color:#096b9e}</style><body>'+'\n'.join(parts)+'</body></html>'
    (output/'START_HERE.html').write_text(document,encoding='utf-8')
    verification={'reviewed_source_sha256':source_hash,'model_archive_sha256':sha(archive),
                  'human_failures':9,'all_human_failures_wer_zero':all(r['candidate_quality']['wer']==0 for r in failures),
                  'copied_reviewed_waveforms':len(copied),'new_discovery':discovery_summary,
                  'human_labels_created':0,'deployment_ready':False}
    write(output/'verification.json',verification)
    write(output/'SHA256.json',{p.relative_to(output).as_posix():sha(p) for p in sorted(output.rglob('*')) if p.is_file()})
    print(json.dumps({'output':str(output),'human_failure_plots':len(failures),'new_discovery_observations':len(fresh),'labels_created':0},indent=2))
    return verification


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('output','audio-root','waveforms'):parser.add_argument('--'+key,type=Path,required=True)
    for key in ('discovery','discovery-acoustics','discovery-review'):parser.add_argument('--'+key,type=Path)
    args=parser.parse_args(argv)
    if args.discovery and (args.discovery_acoustics is None or args.discovery_review is None):
        parser.error('Discovery requires completed acoustic and review outputs')
    build(args.output,args.audio_root,args.waveforms,discovery=args.discovery,
          discovery_acoustics=args.discovery_acoustics,discovery_review=args.discovery_review)


if __name__=='__main__':main()
