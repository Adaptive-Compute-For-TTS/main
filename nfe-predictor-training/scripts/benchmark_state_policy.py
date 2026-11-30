"""Actual state-aware patch rollouts; no old listening labels are reused."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path
import statistics
import subprocess
import time


def write(path,value):Path(path).write_bytes((json.dumps(value,indent=2,allow_nan=False)+'\n').encode())


def summarize_trials(trials,cases,repeats,*,quality_only=False):
    """Do not turn a single audio comparison into timing/repeatability evidence."""
    if (quality_only and repeats!=1) or (not quality_only and repeats<2):
        raise ValueError('Quality-only needs one pair; timing needs at least two repeats')
    summary=[]
    for pid,seed in cases:
        ref=[r for r in trials if (r['prompt_id'],r['seed'],r['mode'])==(pid,seed,'fixed_32')]
        if len(ref)!=repeats:raise ValueError('Incomplete reference trials')
        for mode in ('fixed_32','adaptive'):
            group=[r for r in trials if (r['prompt_id'],r['seed'],r['mode'])==(pid,seed,mode)]
            if len(group)!=repeats:raise ValueError('Incomplete policy trials')
            if len({r['audio_sha256'] for r in group})!=1 or any(r['nfe_per_patch']!=group[0]['nfe_per_patch'] for r in group):
                raise RuntimeError('Same-seed policy replay was not exact')
            if mode=='adaptive' and all(n==32 for n in group[0]['nfe_per_patch']) and group[0]['audio_sha256']!=ref[0]['audio_sha256']:
                raise RuntimeError('All-reference adaptive execution changed the canonical waveform')
            median=None if quality_only else statistics.median(r['wall_s'] for r in group)
            summary.append({**group[0],'wall_s_median':None if quality_only else median,
                'wall_s_min':None if quality_only else min(r['wall_s'] for r in group),
                'wall_s_max':None if quality_only else max(r['wall_s'] for r in group),
                'repeated_waveform_hash_exact':None if quality_only else True,'repeatability_checked':not quality_only,
                'time_saved_fraction':None if quality_only else 1-median/statistics.median(r['wall_s'] for r in ref),
                'emitted_nfe_saved_fraction':1-group[0]['emitted_nfe']/ref[0]['emitted_nfe']})
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('model','observations','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--threshold',type=float,required=True)
    p.add_argument('--predictor-kind',choices=('state','solver'),default='state')
    p.add_argument('--cases',default='p001:42,p037:44,p038:45')
    p.add_argument('--prompt-manifest',type=Path,help='Frozen new prompt/seed cases; must not overlap source prompt IDs or exact texts')
    p.add_argument('--repeats',type=int,default=2,help='Timed repeats; new-prompt audio comparisons use one pair unless --time-new-prompts')
    p.add_argument('--time-new-prompts',action='store_true',help='Also warm up and repeat each new-manifest case for timing; default is audio diagnostics only')
    a=p.parse_args()
    requested_repeats=a.repeats
    quality_only=bool(a.prompt_manifest and not a.time_new_prompts)
    if quality_only:a.repeats=1
    if a.output.exists() or (a.repeats<2 and not quality_only) or not 0<a.threshold<=1:p.error('Use a new output, >=2 timed repeats and valid explicit cutoff')
    import torch
    import soundfile as sf
    from dots_tts.runtime import DotsTtsRuntime
    from adaptive_nfe.executor import Executor
    from adaptive_nfe.fixed_nfe import generate_fixed_nfe
    from training.pilot_capture import seed_all
    from training.state_predictor import StatePredictor
    from training.state_policy_generation import generate_state_policy,generate_solver_policy
    from scripts.generate_patch_pilot import load_pinned_runtime
    if not torch.cuda.is_available():raise RuntimeError('Use the separate functioning GPU collection environment')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    model=StatePredictor(a.model)
    if (a.predictor_kind=='solver')!=bool(model.metadata.get('solver_probe_schema')):
        raise ValueError('Predictor kind must match whether the model uses initial-denoiser features')
    data=[json.loads(l) for l in a.observations.read_text(encoding='utf-8').splitlines() if l.strip()]
    texts={r['prompt_id']:r['text'] for r in data}
    cases=[(pid,int(seed)) for pid,seed in (x.split(':') for x in a.cases.split(','))]
    if a.prompt_manifest:
        supplied=json.loads(a.prompt_manifest.read_text(encoding='utf-8'))
        ids=[r['id'] for r in supplied];new_texts=[r['text'] for r in supplied]
        if (not supplied or len(ids)!=len(set(ids)) or set(ids)&set(texts)
                or set(new_texts)&set(texts.values()) or any(type(r['seed']) is not int for r in supplied)):
            raise ValueError('New held-out manifest is empty, duplicated or overlaps source prompts')
        texts.update({r['id']:r['text'] for r in supplied});cases=[(r['id'],r['seed']) for r in supplied]
    a.output.mkdir(parents=True)
    identity={'status':'loading_model','cases':[{'prompt_id':pid,'seed':seed,'text':texts[pid]} for pid,seed in cases],
              'max_patches':100,'repeats':a.repeats,'threshold':a.threshold,'threshold_calibrated':False,
              'model_metadata':model.metadata,'model_sha256':hashlib.sha256((a.model/'model.npz').read_bytes()).hexdigest(),
              'device':torch.cuda.get_device_name(0),'torch':str(torch.__version__),'hip':torch.version.hip,
              'timing_scope':'Synchronized generate wall time; one fixed32 warmup per case, alternating repeated order',
              'old_single_patch_labels_reused':False,'quality_pass':None}
    identity['predictor_kind']=a.predictor_kind
    identity.update(source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                    source_dirty=bool(subprocess.check_output(['git','status','--porcelain'],text=True).strip()),
                    execution_source_sha256={name:hashlib.sha256(Path(path).read_bytes()).hexdigest()
                        for name,path in [('benchmark',__file__),('predictor',inspect.getsourcefile(StatePredictor)),
                                          ('state_adapter',inspect.getsourcefile(generate_state_policy)),
                                          ('executor',inspect.getsourcefile(Executor))]})
    identity.update(quality_only=quality_only,requested_timing_repeats=requested_repeats)
    if quality_only:identity['timing_scope']='Audio diagnostics only: one fixed/adaptive pair per new prompt, no warmup, repetition or timing comparison'
    if a.prompt_manifest:
        identity.update(prompt_manifest_sha256=hashlib.sha256(a.prompt_manifest.read_bytes()).hexdigest(),
                        evaluation_scope='Frozen new prompts and seeds; human policy outcomes still unreviewed')
    write(a.output/'job.json',identity)
    runtime=load_pinned_runtime(DotsTtsRuntime,model='dots-studio/dots.tts-soar',
        checkpoint_id='dots-studio/dots.tts-soar@2f9b3e18d70d670d4c701da2dc55ded5755815ce',
        precision='float16',max_generate_length=100)
    executor=Executor(runtime.model)
    trials=[];warmups=[]
    def generate(pid,seed,mode,label):
        identity.update(status='generating',current_case=f'{pid}:{seed}',current_mode=mode,trial=label)
        write(a.output/'job.json',identity)
        seed_all(seed);torch.cuda.synchronize();started=time.perf_counter()
        kw=dict(text=texts[pid],prompt_audio_path=None,prompt_text=None,ode_method='euler',guidance_scale=1.2,speaker_scale=1.5)
        if mode=='fixed_32':
            fixed=generate_fixed_nfe(runtime,nfe=32,executor=executor,**kw)
            result={'output':fixed.output,'nfe_per_patch':fixed.nfe_per_patch,'decisions':[]}
        elif a.predictor_kind=='solver':result=generate_solver_policy(runtime,model,threshold=a.threshold,**kw)
        else:result=generate_state_policy(runtime,model,executor=executor,threshold=a.threshold,**kw)
        torch.cuda.synchronize();elapsed=time.perf_counter()-started
        audio=result['output']['audio'].detach().float().cpu().squeeze().numpy();rate=int(result['output']['sample_rate'])
        directory=a.output/f'{pid}-seed{seed}'/mode/label;directory.mkdir(parents=True)
        sf.write(directory/'audio.wav',audio,rate,subtype='FLOAT')
        schedule=result['nfe_per_patch']
        record={'prompt_id':pid,'seed':seed,'mode':mode,'trial':label,
                'audio_path':(directory/'audio.wav').relative_to(a.output).as_posix(),
                'audio_sha256':hashlib.sha256(audio.tobytes()).hexdigest(),'sample_rate':rate,'audio_s':len(audio)/rate,
                'wall_s':elapsed,'num_patches':len(schedule),'nfe_per_patch':schedule,'emitted_nfe':sum(schedule),
                'within_utterance_budget_switches':sum(x!=y for x,y in zip(schedule,schedule[1:])),
                'at_patch_cap':len(schedule)>=100,'decisions':result['decisions'],
                'quality_pass':None,'old_single_patch_labels_reused':False}
        write(directory/'trace.json',record)
        print(f'{pid} seed{seed} {mode} {label}: {elapsed:.2f}s, NFEs {schedule}',flush=True)
        return record
    try:
        for pid,seed in cases:
            if not quality_only:warmups.append(generate(pid,seed,'fixed_32','warmup'))
            for repeat in range(a.repeats):
                order=('fixed_32','adaptive') if repeat%2==0 else ('adaptive','fixed_32')
                for mode in order:
                    trials.append(generate(pid,seed,mode,f'repeat-{repeat+1}'))
                    write(a.output/'partial_trials.json',trials)
        summary=summarize_trials(trials,cases,a.repeats,quality_only=quality_only)
        identity['status']='complete';write(a.output/'job.json',identity)
        write(a.output/'report.json',{'identity':identity,'warmups':warmups,'trials':trials,'summary':summary,
            'limitations':['New full-policy trajectories are unreviewed; old patch labels do not certify quality.',
                           'Few case/seed pairs; measured switching and timing are not population quality validation.']})
    except BaseException as exc:
        identity.update(status='failed',error=repr(exc));write(a.output/'job.json',identity);raise


if __name__=='__main__':main()
