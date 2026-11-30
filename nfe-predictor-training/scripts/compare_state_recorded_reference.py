"""Generate a live policy against an authenticated recorded fixed32 reference.

This saves repeating an expensive existing baseline. No timing comparison,
repeatability or listening-quality claim is made for this single audio pair.
"""
from __future__ import annotations
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import soundfile as sf

from training.state_predictor import StatePredictor
from training.state_dataset import bind_states
from scripts.benchmark_state_policy import summarize_trials,write


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def rows(p):return [json.loads(l) for l in Path(p).read_text(encoding='utf-8').splitlines() if l.strip()]


def prepare(model,observations,audio_root,prompt_id,seed):
    if sha(observations)!=model.metadata['source_sha256']:raise ValueError('Wrong source dataset')
    capture=model.directory/'data/capture/state_features.jsonl'
    if sha(capture)!=model.metadata['capture_sidecar_sha256']:raise ValueError('Wrong replay evidence')
    data=rows(observations);state=bind_states(data,rows(capture))
    selected=[r for r in data if (r['prompt_id'],r['seed'])==(prompt_id,seed)]
    if not selected:raise ValueError('Missing recorded case')
    original=selected[0]
    if len({r['reference_audio_sha256'] for r in selected})!=1:raise ValueError('Conflicting references')
    if not any(r['comparison_id'] in state and state[r['comparison_id']]['exact_reference_replay'] for r in selected):
        raise ValueError('Reference has no exact full replay evidence')
    cfg=original['generation_config']
    expected=dict(precision='float16',ode_method='euler',guidance_scale=1.2,speaker_scale=1.5,optimize=False,ref_audio_sha256=None)
    if any(cfg[k]!=v for k,v in expected.items()):raise ValueError('Recorded generation settings differ')
    root=Path(audio_root).resolve();path=(root/original['reference_audio_path']).resolve()
    if not path.is_relative_to(root):raise ValueError('Reference outside supplied audio root')
    audio,rate=sf.read(path,dtype='float32');trace=read(path.with_name('trace.json'))
    digest=hashlib.sha256(audio.tobytes()).hexdigest();schedule=trace['nfe_per_patch']
    if (digest!=original['reference_audio_sha256'] or digest!=trace['audio_sha256']
            or rate!=original['reference_sample_rate'] or schedule!=[32]*original['reference_num_patches']
            or len(schedule)>=100):raise ValueError('Recorded waveform/schedule mismatch or cap ambiguity')
    return original,path,audio,rate,trace


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('model','observations','audio-root','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--prompt-id',required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--threshold',type=float,default=.95);p.add_argument('--verify-only',action='store_true')
    a=p.parse_args();model=StatePredictor(a.model)
    original,path,audio,rate,trace=prepare(model,a.observations,a.audio_root,a.prompt_id,a.seed)
    if a.verify_only:
        print(json.dumps({'reference_verified':True,'audio_sha256':original['reference_audio_sha256'],
                          'reference_patches':len(trace['nfe_per_patch']),'source_labels_changed':0}));return
    if a.output.exists():p.error('Use a new output')
    import torch
    from dots_tts.runtime import DotsTtsRuntime
    from adaptive_nfe.executor import Executor
    from training.pilot_capture import seed_all
    from training.state_policy_generation import generate_state_policy
    from scripts.generate_patch_pilot import load_pinned_runtime
    if not torch.cuda.is_available():raise RuntimeError('Use the separate GPU environment')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    a.output.mkdir(parents=True)
    identity={'status':'loading_model','cases':[{'prompt_id':a.prompt_id,'seed':a.seed,'text':original['text']}],
        'max_patches':100,'repeats':1,'quality_only':True,'reused_verified_reference':True,'threshold':a.threshold,
        'timing_scope':'New adaptive audio against an exact replay-verified recorded reference; no timing comparison or repeatability claim',
        'model_metadata':model.metadata,'model_sha256':sha(a.model/'model.npz'),
        'source_sha256':sha(a.observations),'source_reference_trace_sha256':sha(path.with_name('trace.json')),
        'source_reference_audio_sha256':original['reference_audio_sha256'],
        'source_generation_config':original['generation_config'],
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'source_dirty':bool(subprocess.check_output(['git','status','--porcelain'],text=True).strip()),
        'execution_source_sha256':{'comparison':sha(__file__),'state_adapter':sha(inspect.getsourcefile(generate_state_policy)),
                                   'predictor':sha(inspect.getsourcefile(StatePredictor)),'executor':sha(inspect.getsourcefile(Executor))},
        'torch':str(torch.__version__),'hip':torch.version.hip,'device':torch.cuda.get_device_name(0),
        'old_single_patch_labels_reused':False,'quality_pass':None}
    write(a.output/'job.json',identity)
    fixed=a.output/'fixed_32';fixed.mkdir();shutil.copyfile(path,fixed/'audio.wav')
    shutil.copyfile(path.with_name('trace.json'),a.output/'source_reference_trace.json')
    reference={'prompt_id':a.prompt_id,'seed':a.seed,'mode':'fixed_32','trial':'verified-recorded-reference',
        'audio_path':'fixed_32/audio.wav','audio_sha256':original['reference_audio_sha256'],'sample_rate':rate,
        'audio_s':len(audio)/rate,'wall_s':None,'num_patches':len(trace['nfe_per_patch']),
        'nfe_per_patch':trace['nfe_per_patch'],'emitted_nfe':sum(trace['nfe_per_patch']),
        'within_utterance_budget_switches':0,'at_patch_cap':False,'decisions':[],
        'quality_pass':None,'old_single_patch_labels_reused':False,'reused_verified_reference':True}
    try:
        runtime=load_pinned_runtime(DotsTtsRuntime,model='dots-studio/dots.tts-soar',
            checkpoint_id=original['checkpoint_id'],precision='float16',max_generate_length=100)
        seed_all(a.seed);torch.cuda.synchronize();started=time.perf_counter()
        result=generate_state_policy(runtime,model,text=original['text'],threshold=a.threshold,
            executor=Executor(runtime.model),prompt_audio_path=None,prompt_text=None,
            ode_method='euler',guidance_scale=1.2,speaker_scale=1.5)
        torch.cuda.synchronize();elapsed=time.perf_counter()-started
        samples=result['output']['audio'].detach().float().cpu().squeeze().numpy()
        sr=int(result['output']['sample_rate']);schedule=result['nfe_per_patch']
        candidate_dir=a.output/'adaptive';candidate_dir.mkdir();sf.write(candidate_dir/'audio.wav',samples,sr,subtype='FLOAT')
        candidate={**reference,'mode':'adaptive','trial':'single-live-generation','audio_path':'adaptive/audio.wav',
            'audio_sha256':hashlib.sha256(samples.tobytes()).hexdigest(),'sample_rate':sr,'audio_s':len(samples)/sr,
            'wall_s':elapsed,'num_patches':len(schedule),'nfe_per_patch':schedule,'emitted_nfe':sum(schedule),
            'within_utterance_budget_switches':sum(x!=y for x,y in zip(schedule,schedule[1:])),
            'at_patch_cap':len(schedule)>=100,'decisions':result['decisions'],'reused_verified_reference':False}
        trials=[reference,candidate];summary=summarize_trials(trials,[(a.prompt_id,a.seed)],1,quality_only=True)
        identity['status']='complete';write(a.output/'job.json',identity)
        write(a.output/'report.json',{'identity':identity,'trials':trials,'warmups':[],'summary':summary,
            'limitations':['Reference is authenticated recorded pilot audio, not newly timed.','One adaptive run; no repeated waveform check or listening verdict.']})
        print(json.dumps({'nfe_per_patch':schedule,'emitted_nfe':sum(schedule),'quality_pass':None}),flush=True)
    except BaseException as exc:
        identity.update(status='failed',error=repr(exc));write(a.output/'job.json',identity);raise


if __name__=='__main__':main()
