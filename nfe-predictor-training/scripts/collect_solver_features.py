"""Capture common first-denoiser features on exactly verified original prefixes.

Uses the pinned model's latent generator; no vocoder/audio regeneration is
needed. Original reviewed audio remains unchanged and is hash-verified. Every
completed prefix output and target state/noise/hidden must match its full replay.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from features.solver_probe import PROBE_SCHEMA,summarize_probe
from features.patch_state import STATE_NAMES
from scripts.generate_patch_pilot import load_pinned_runtime
from training.pilot_capture import build_pilot_hooks,seed_all,tensor_sha256
from training.state_capture import StateObserver
from training.state_dataset import bind_states
from training.targets import read_observations


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_bytes((json.dumps(value,indent=2,allow_nan=False)+'\n').encode())


class PrefixCaptureComplete(Exception):pass


def collect(observations,capture,output,audio_roots):
    import torch
    import soundfile as sf
    from dots_tts.runtime import DotsTtsRuntime
    from adaptive_nfe.executor import Executor
    from adaptive_nfe.ode import euler_integrate
    observations,capture,output=map(lambda p:Path(p).resolve(),(observations,capture,output))
    roots=[Path(p).resolve() for p in audio_roots]
    if output.exists():raise ValueError('Use a new solver capture directory')
    manifest=read(capture/'SHA256.json')
    for relative,digest in manifest.items():
        path=(capture/relative).resolve()
        if not path.is_relative_to(capture) or sha(path)!=digest:raise ValueError('Reference replay integrity mismatch')
    source_progress=read(capture/'progress.json')
    if source_progress['status']!='complete' or source_progress['source_sha256']!=sha(observations):
        raise ValueError('Require completed full-reference replay of these labels')
    data=read_observations(observations);known=[r for r in data if r['quality_pass'] is not None]
    original=[json.loads(l) for l in (capture/'state_features.jsonl').read_text().splitlines()]
    states=bind_states(data,original)
    for row in known:
        for side in ('candidate','reference'):
            given=Path(row[side+'_audio_path'])
            candidates=[given.resolve()] if given.is_absolute() else [(root/given).resolve() for root in roots]
            path=next((p for p in candidates if p.is_file() and any(p.is_relative_to(root) for root in roots)),None)
            if path is None:raise ValueError('Original reviewed WAV not found in supplied roots')
            samples,sr=sf.read(path,dtype='float32')
            if sr!=row[side+'_sample_rate'] or hashlib.sha256(samples.tobytes()).hexdigest()!=row[side+'_audio_sha256']:
                raise ValueError('Original reviewed audio changed')
    if not torch.cuda.is_available():raise RuntimeError('Use the exact original GPU environment for replay')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    output.mkdir(parents=True)
    status={'status':'loading_model','source_sha256':sha(observations),'full_replay_manifest_sha256':sha(capture/'SHA256.json'),
            'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'probe_schema':PROBE_SCHEMA,'torch':str(torch.__version__),'hip':torch.version.hip,
            'device':torch.cuda.get_device_name(0),'human_labels_created':0,'runs':[]}
    write(output/'progress.json',status);started=time.perf_counter();records=[]
    try:
        settings=known[0]['generation_config']
        rt=load_pinned_runtime(DotsTtsRuntime,model=settings['model'],checkpoint_id=settings['checkpoint_id'],
                              precision=settings['precision'],max_generate_length=settings['max_generate_length'])
        for field,component in (('runtime_code_sha256',DotsTtsRuntime),('model_code_sha256',type(rt.model)),
                                ('executor_code_sha256',Executor),('ode_code_sha256',euler_integrate)):
            if sha(inspect.getfile(component))!=settings[field]:raise ValueError('Original generation code changed: '+field)
        groups={}
        for row in known:groups.setdefault((row['prompt_id'],row['seed']),[]).append(row)
        for (pid,seed),group in sorted(groups.items()):
            settings=group[0]['generation_config'];rt.max_generate_length=settings['max_generate_length']
            targets={r['patch_index']:r for r in group};last=max(targets)
            state_observer=StateObserver();by_patch={};raw={}
            ref_record=states[group[0]['comparison_id']]
            ref_trace=read((capture/ref_record['raw_hidden_file']).with_name('trace.json'))
            directory=output/f'{pid}-seed{seed}';directory.mkdir()
            scheduler=executor=None
            def observe(event):
                index=event.patch_index
                # Completed earlier outputs are identical to the original reference.
                if len(executor.patches)!=index:raise RuntimeError('Unexpected prefix record count')
                for j,patch in enumerate(executor.patches):
                    expected=ref_trace['patches'][j]
                    if any(patch[k]!=expected[k] for k in ('anchor_state_hash','noise_hash','patch_output_hash','llm_hidden_hash','nfe')):
                        raise RuntimeError('Probe reuse changed an original prefix output')
                    if patch['physical_function_evaluations']!=32:raise RuntimeError('Probe added denoiser evaluations')
                if index in targets:
                    row=targets[index];old=states[row['comparison_id']]
                    if event.anchor_state_hash!=row['anchor_state_hash'] or event.noise_hash!=row['noise_hash'] or event.llm_hidden_hash!=row['prepatch_llm_hidden_hash']:
                        raise RuntimeError('Probe target state/noise/hidden does not match reviewed context')
                    observed=state_observer.records[index]
                    np.testing.assert_allclose([observed['state_features'][k] for k in STATE_NAMES],
                                               [old['state_features'][k] for k in STATE_NAMES],atol=1e-12,rtol=1e-12)
                    noise=event.noise.detach().float().cpu().numpy()
                    velocity=event.initial_velocity.detach().float().cpu().numpy()
                    record=deepcopy(old)
                    record.update(solver_probe_schema=PROBE_SCHEMA,solver_probe_features=summarize_probe(noise,velocity),
                        initial_velocity_hash=tensor_sha256(event.initial_velocity),prefix_outputs_verified=index,
                        physical_evaluations_before_decision=1,integration_updates_before_decision=0,
                        first_evaluation_reused=True,target_state_noise_hidden_verified=True,
                        full_reference_replay_manifest_sha256=status['full_replay_manifest_sha256'],
                        raw_probe_file=f'{directory.name}/probe_tensors.npz',raw_noise_key=f'noise_{index}',raw_velocity_key=f'velocity_{index}')
                    by_patch[index]=record;raw[f'noise_{index}']=noise;raw[f'velocity_{index}']=velocity
                if index==last:raise PrefixCaptureComplete()
                return None
            scheduler,executor=build_pilot_hooks(rt.model,32,None,None,state_observer=state_observer,solver_observer=observe)
            saved=(rt.model.nfe_scheduler,rt.model.dit_executor)
            rt.model.nfe_scheduler,rt.model.dit_executor=scheduler,executor
            generator=None
            try:
                seed_all(seed)
                inputs=rt._prepare_inputs(text=group[0]['text'],prompt_audio_path=None,prompt_text=None,
                                           template_name=None,language=None,normalize_text=False)
                generator=rt.model._generate_latents_stream(inputs,precision=settings['precision'],ode_method='euler',
                    num_steps=32,guidance_scale=settings['guidance_scale'],speaker_scale=settings['speaker_scale'])
                for _ in generator:pass
                raise RuntimeError('Original generator ended before the requested target')
            except PrefixCaptureComplete:
                if set(by_patch)!=set(targets):raise RuntimeError('Some reviewed target probes were not captured')
            finally:
                if generator is not None:generator.close()
                rt.model.nfe_scheduler,rt.model.dit_executor=saved
            np.savez_compressed(directory/'probe_tensors.npz',**raw)
            write(directory/'verified_prefix_trace.json',{'completed_reference_patches':executor.patches,
                    'last_target_patch':last,'last_target_updates':0,'target_initial_evaluation_count':1})
            records.extend(by_patch.values())
            status['runs'].append({'prompt_id':pid,'seed':seed,'targets':sorted(targets),'completed_prefix_patches':last,
                                   'all_prefix_hashes_exact':True,'extra_probe_function_evaluations':0})
            status['status']='capturing';write(output/'progress.json',status)
            print(f'{pid} seed{seed}: {len(by_patch)} exact target probes; prefix outputs match; no extra NFE',flush=True)
        bind_states(data,records)
        (output/'solver_features.jsonl').write_bytes(''.join(json.dumps(r,allow_nan=False)+'\n' for r in records).encode())
        status.update(status='complete',contexts=len(records),known_labels=len(known),elapsed_seconds=time.perf_counter()-started)
        write(output/'progress.json',status)
        write(output/'SHA256.json',{p.relative_to(output).as_posix():sha(p) for p in sorted(output.rglob('*')) if p.is_file()})
        print(json.dumps(status,indent=2),flush=True)
    except BaseException as exc:
        status.update(status='failed',error=repr(exc));write(output/'progress.json',status);raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('observations','capture','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--audio-roots',type=Path,nargs='+',required=True);a=p.parse_args()
    collect(a.observations,a.capture,a.output,a.audio_roots)


if __name__=='__main__':main()
