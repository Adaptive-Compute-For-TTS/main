"""Fair native dots.tts default10/fixed4 comparisons with recorded model cases.

The original upstream Euler solver generates the new baselines. A read-only
scheduler logs its unchanged budget; a velocity wrapper counts physical NFEs.
This is a one-run audio/compute comparison, not a timing or listening verdict.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import soundfile as sf


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def physical_counts(starts,total,budget):
    if not starts or starts[0]!=0:raise ValueError('Missing physical-call boundary')
    counts=np.diff([*starts,total]).tolist()
    if counts!=[budget]*len(starts):raise ValueError('Native physical NFEs differ from the resolved budget')
    return counts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--comparisons',nargs='+',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('Use a new comparison output')
    sources=[];cases=[];trials=[]
    for directory in a.comparisons:
        report=read(directory/'report.json')
        if report['identity']['status']!='complete':raise ValueError('Only completed cases may be reused')
        cases.extend(report['identity']['cases']);sources.append((directory,report))
    if len({(c['prompt_id'],c['seed']) for c in cases})!=len(cases):raise ValueError('Repeated matched case')
    a.output.mkdir(parents=True)
    for directory,report in sources:
        for row in report['summary']:
            source=(directory/row['audio_path']).resolve()
            if not source.is_relative_to(directory.resolve()):raise ValueError('Audio path escapes case')
            samples,rate=sf.read(source,dtype='float32')
            if hashlib.sha256(samples.tobytes()).hexdigest()!=row['audio_sha256']:raise ValueError('Reused audio changed')
            dest=a.output/f"{row['prompt_id']}-seed{row['seed']}"/row['mode']/'audio.wav';dest.parent.mkdir(parents=True)
            shutil.copyfile(source,dest)
            trials.append({**row,'audio_path':dest.relative_to(a.output).as_posix(),
                'source_report_sha256':sha(directory/'report.json'),'reused_completed_audio':True,
                'wall_s':None,'wall_s_median':None,'wall_s_min':None,'wall_s_max':None,
                'time_saved_fraction':None,'repeated_waveform_hash_exact':None,'repeatability_checked':False,
                'quality_pass':None,'old_single_patch_labels_reused':False})
    identity={'status':'loading_model','cases':cases,'max_patches':100,'quality_only':True,'repeats':1,
        'baseline_scope':'Same SOAR checkpoint; native default sampling (Euler10, guidance1.2, speaker1.5) and explicit fixed4',
        'timing_scope':'Audio and physical NFE comparison only; recorded adaptive/reference audio reused, no relative timing claim',
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'source_dirty':bool(subprocess.check_output(['git','status','--porcelain'],text=True).strip()),
        'source_script_sha256':sha(__file__),'new_quality_labels':0,'distilled_four_nfe_checkpoint_tested':False}
    write(a.output/'job.json',identity)
    import torch
    from dots_tts.runtime import DotsTtsRuntime
    from dots_tts.modules.backbone.dit_inference import EagerDiTRunner
    from adaptive_nfe.scheduler import Scheduler
    from training.pilot_capture import seed_all
    from scripts.generate_patch_pilot import load_pinned_runtime
    if not torch.cuda.is_available():raise RuntimeError('Use the separate GPU environment')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    checkpoint='dots-studio/dots.tts-soar@2f9b3e18d70d670d4c701da2dc55ded5755815ce'
    runtime=load_pinned_runtime(DotsTtsRuntime,model='dots-studio/dots.tts-soar',checkpoint_id=checkpoint,
                                precision='float16',max_generate_length=100)
    defaults=runtime.resolve_sampling_options(ode_method=None,num_steps=None,guidance_scale=None)
    if defaults!=('euler',10,1.2) or runtime.model.config.sampling is not None:raise ValueError('Upstream defaults changed')
    identity.update(native_defaults=list(defaults),checkpoint_id=checkpoint,precision='float16',
                    device=torch.cuda.get_device_name(0),torch=str(torch.__version__),hip=torch.version.hip)
    total=[0]
    original_velocity=EagerDiTRunner._flow_matching_velocity
    def counted(self,*args,**kwargs):
        total[0]+=1
        return original_velocity(self,*args,**kwargs)
    class RecordDefault(Scheduler):
        def __init__(self):super().__init__();self.starts=[]
        def choose_nfe(self,info):self.starts.append(total[0]);return info.default_nfe
    saved=(runtime.model.nfe_scheduler,runtime.model.dit_executor)
    EagerDiTRunner._flow_matching_velocity=counted
    try:
        for case in cases:
            for mode,budget in (('native_default_10',10),('fixed_4',4)):
                identity.update(status='generating',current_case=f"{case['prompt_id']}:{case['seed']}",current_mode=mode)
                write(a.output/'job.json',identity);recorder=RecordDefault();total[0]=0
                runtime.model.nfe_scheduler=recorder;runtime.model.dit_executor=None
                seed_all(case['seed']);torch.cuda.synchronize();started=time.perf_counter()
                # Default10 omits num_steps and all other sampling overrides.
                kwargs={} if mode=='native_default_10' else {'num_steps':4}
                result=runtime.generate(text=case['text'],**kwargs)
                torch.cuda.synchronize();elapsed=time.perf_counter()-started
                executed=physical_counts(recorder.starts,total[0],budget)
                if executed!=[r['nfe'] for r in recorder.history]:raise ValueError('Native scheduler/call counts disagree')
                samples=result['audio'].detach().float().cpu().squeeze().numpy();rate=int(result['sample_rate'])
                dest=a.output/f"{case['prompt_id']}-seed{case['seed']}"/mode/'audio.wav';dest.parent.mkdir(parents=True)
                sf.write(dest,samples,rate,subtype='FLOAT')
                trials.append({'prompt_id':case['prompt_id'],'seed':case['seed'],'mode':mode,'trial':'single-native-generation',
                    'audio_path':dest.relative_to(a.output).as_posix(),'audio_sha256':hashlib.sha256(samples.tobytes()).hexdigest(),
                    'sample_rate':rate,'audio_s':len(samples)/rate,'num_patches':len(executed),'nfe_per_patch':executed,
                    'emitted_nfe':sum(executed),'physical_velocity_evaluations':total[0],
                    'within_utterance_budget_switches':0,'decisions':[],'wall_s':elapsed,'wall_s_median':None,
                    'repeated_waveform_hash_exact':None,'repeatability_checked':False,'time_saved_fraction':None,
                    'at_patch_cap':len(executed)>=100,'quality_pass':None,'old_single_patch_labels_reused':False})
                write(a.output/'partial_trials.json',trials)
                print(f"{case['prompt_id']} {mode}: {len(executed)} patches, {sum(executed)} physical NFEs",flush=True)
        references={(r['prompt_id'],r['seed']):r for r in trials if r['mode']=='fixed_32'}
        summary=[{**r,'emitted_nfe_saved_fraction':1-r['emitted_nfe']/references[r['prompt_id'],r['seed']]['emitted_nfe']} for r in trials]
        identity['status']='complete';write(a.output/'job.json',identity)
        write(a.output/'report.json',{'identity':identity,'warmups':[],'trials':trials,'summary':summary,
            'limitations':[f'{len(cases)} selected matched cases, not population validation.','New default/fixed4 outcomes have no human listening labels.','No timing/repeatability claim.','Separate distilled four-NFE model is not tested.']})
    except BaseException as exc:
        identity.update(status='failed',error=repr(exc));write(a.output/'job.json',identity);raise
    finally:
        EagerDiTRunner._flow_matching_velocity=original_velocity
        runtime.model.nfe_scheduler,runtime.model.dit_executor=saved


if __name__=='__main__':main()
