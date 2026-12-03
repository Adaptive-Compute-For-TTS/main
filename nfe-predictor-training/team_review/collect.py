"""Resumable real-audio collection for frozen, nine-budget team campaigns."""
from __future__ import annotations
import argparse,hashlib,inspect,json,os,time,gc
from pathlib import Path
import numpy as np
import soundfile as sf

from team_review.plan import save_plan,freeze,write,sha,PROJECT
from training.pilot import build_observation,matching_prefix,dump_jsonl
from training.contracts import validate_observation,FEATURE_SCHEMA_VERSION
from features import extract_features


def file_sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


class CampaignLock:
    def __init__(self,path):self.path=Path(path)
    def __enter__(self):
        self.file=self.path.open('a+b');self.file.seek(0)
        if self.file.read(1)==b'':self.file.write(b'0');self.file.flush()
        self.file.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(self.file.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.file.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:self.file.close();raise RuntimeError('Another collector owns this campaign')
        return self
    def __exit__(self,*args):self.file.close()


def verify_run(directory,run_key):
    trace=directory/'trace.json'
    if not trace.exists():return None
    result=read(trace)
    if result['run_key']!=run_key:raise ValueError('Completed run has different settings')
    for name,digest in result['artifact_sha256'].items():
        path=(directory/name).resolve()
        if not path.is_relative_to(directory.resolve()) or file_sha(path)!=digest:
            raise ValueError('Completed artifact changed: '+str(path))
    samples,rate=sf.read(directory/'audio.wav',dtype='float32')
    if (samples.ndim!=1 or rate!=result['sample_rate'] or not np.isfinite(samples).all()
            or hashlib.sha256(samples.tobytes()).hexdigest()!=result['audio_sha256']):
        raise ValueError('Completed waveform differs')
    result['audio_path']=str((directory/'audio.wav').resolve())
    return result


def persist_run(directory,result,run_key,*,capture=None):
    directory.mkdir(parents=True,exist_ok=True)
    private=result.get('prefix_cache')
    samples=np.asarray(result['audio'],dtype='float32')
    if samples.ndim!=1 or not len(samples) or not np.isfinite(samples).all():raise ValueError('Invalid generated audio')
    temp=directory/'audio.pending.wav';sf.write(temp,samples,result['sample_rate'],subtype='FLOAT');temp.replace(directory/'audio.wav')
    artifacts={'audio.wav':file_sha(directory/'audio.wav')}
    if private is not None:
        with (directory/'prefix.pending.npz').open('wb') as stream:
            np.savez_compressed(stream,latents=np.stack([x.detach().cpu().numpy() for x in private['latents']]))
        (directory/'prefix.pending.npz').replace(directory/'prefix_latents.npz')
        artifacts['prefix_latents.npz']=file_sha(directory/'prefix_latents.npz')
    if capture is not None:
        with (directory/'hidden.pending.npz').open('wb') as stream:np.savez_compressed(stream,hidden=np.stack(capture.vectors))
        (directory/'hidden.pending.npz').replace(directory/'hidden_last.npz')
        write(directory/'captured_features.json',capture.records)
        artifacts.update({name:file_sha(directory/name) for name in ('hidden_last.npz','captured_features.json')})
    stored={k:v for k,v in result.items() if k not in ('audio','prefix_cache')}
    stored.update(run_key=run_key,audio_path=str((directory/'audio.wav').resolve()),artifact_sha256=artifacts,
                  num_patches=len(stored['patches']))
    write(directory/'trace.json',stored)
    return verify_run(directory,run_key)


def collect(root,stage=1,reuse_root=None,reuse_observations=None):
    import torch
    from dots_tts.runtime import DotsTtsRuntime
    from scripts.generate_patch_pilot import load_pinned_runtime,verify_reference_equivalence
    from training.pilot_capture import generate_with_hooks,tensor_sha256
    from training.state_capture import StateObserver
    from features.patch_state import STATE_SCHEMA
    root=Path(root).resolve();plan=save_plan(root,stage)
    with CampaignLock(root/'collector.lock'):
        if not torch.cuda.is_available():raise RuntimeError('Use the separate GPU environment')
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        identity={'plan_sha256':plan['plan_sha256'],'checkpoint_id':plan['checkpoint_id'],
            'precision':plan['precision'],'gpu':torch.cuda.get_device_name(0),'torch':str(torch.__version__),
            'hip':torch.version.hip,'cpu_threads':1,'collector_sha256':file_sha(__file__),
            'pilot_capture_sha256':file_sha(PROJECT/'training/pilot_capture.py')}
        freeze(root/'generation_identity.json',identity)
        progress={'status':'loading_model','pid':os.getpid(),'completed_observations':0,
                  'planned_observations':plan['primary_observations'],'human_labels_created':0}
        write(root/'progress.json',progress)
        runtime=load_pinned_runtime(DotsTtsRuntime,model=plan['checkpoint_id'].split('@')[0],
            checkpoint_id=plan['checkpoint_id'],precision=plan['precision'],max_generate_length=plan['max_generate_length'])
        identity.update(runtime_code_sha256=file_sha(inspect.getfile(DotsTtsRuntime)),
                        model_code_sha256=file_sha(inspect.getfile(type(runtime.model))))
        freeze(root/'loaded_runtime.json',identity)
        old={}
        if reuse_root and reuse_observations:
            for line in Path(reuse_observations).read_text(encoding='utf-8').splitlines():
                row=json.loads(line);old[(row['prompt_id'],row['seed'],row['patch_index'],row['nfe'])]=row
        existing={}
        for file in sorted((root/'records').glob('*.json')):
            row=read(file);validate_observation(row);existing[(row['comparison_id'],row['nfe'])]=row
        progress['completed_observations']=len(existing)
        sidecar={}
        capture_root=root/'capture';capture_root.mkdir(exist_ok=True)
        if (capture_root/'state_features.jsonl').exists():
            sidecar={r['comparison_id']:r for r in map(json.loads,(capture_root/'state_features.jsonl').read_text(encoding='utf-8').splitlines())}
        first=True;start=time.monotonic();reused_old=0;context_counter=0
        prompt_order=list(dict.fromkeys(c['id'] for c in plan['contexts']))
        try:
            for prompt_id in prompt_order:
                prompt=next(p for p in plan['prompts'] if p['id']==prompt_id)
                seed=prompt['seed'];directory=root/'generation'/f'{prompt_id}-seed{seed}'
                common=dict(text=prompt['text'],seed=seed,reference_nfe=32,prompt_audio_path=None,
                            speaker_scale=1.5,guidance_scale=1.2)
                ref_dir=directory/'reference';key=sha([plan['plan_sha256'],prompt_id,'reference'])
                progress.update(status='reference',prompt_id=prompt_id);write(root/'progress.json',progress)
                reference=verify_run(ref_dir,key)
                if reference is None:
                    capture=StateObserver()
                    result=generate_with_hooks(runtime,target_patch=None,target_nfe=None,
                                               state_observer=capture,capture_prefix_cache=True,**common)
                    reference=persist_run(ref_dir,result,key,capture=capture)
                features=read(ref_dir/'captured_features.json')
                with np.load(ref_dir/'prefix_latents.npz',allow_pickle=False) as a:
                    latents=[torch.from_numpy(x.copy()).to(runtime.device) for x in a['latents']]
                cache={'patches':reference['patches'],'latents':latents}
                if first:
                    canonical=verify_reference_equivalence(runtime,reference,seed=seed,text=prompt['text'],
                        reference_nfe=32,ref_audio=None,guidance_scale=1.2,speaker_scale=1.5)
                    write(root/'canonical_equivalence.json',canonical)
                    write(capture_root/'canonical_equivalence.json',canonical);first=False
                replay_file=ref_dir/'cached_all32_replay.json'
                if not replay_file.exists():
                    replay=generate_with_hooks(runtime,target_patch=len(reference['patches'])-1,target_nfe=32,prefix_cache=cache,**common)
                    if replay['audio_sha256']!=reference['audio_sha256']:raise ValueError('Full cached all32 replay differs')
                    write(replay_file,{'passed':True,'audio_sha256':replay['audio_sha256'],
                        'prefix_state_noise_checked':True,'source_trace_sha256':file_sha(ref_dir/'trace.json')})
                else:
                    replay=read(replay_file)
                    if not replay['passed'] or replay['audio_sha256']!=reference['audio_sha256']:raise ValueError('Invalid cached replay evidence')
                import shutil
                hidden_dir=capture_root/directory.name;hidden_dir.mkdir(exist_ok=True)
                shutil.copyfile(ref_dir/'hidden_last.npz',hidden_dir/'hidden_last.npz')
                contexts=[c for c in plan['contexts'] if c['id']==prompt_id]
                indices={'first':0,'middle':len(reference['patches'])//2,'last':len(reference['patches'])-1}
                if len({indices[c['role']] for c in contexts})!=2:raise ValueError('Reference lacks two distinct target positions')
                for context in contexts:
                    target=indices[context['role']]
                    for budget in [32,*[b for b in plan['budgets'] if b!=32]]:
                        progress.update(status='candidate',context_id=context['context_id'],nfe=budget,
                                        target_patch=target,completed_observations=len(existing))
                        write(root/'progress.json',progress)
                        cand_dir=directory/f'patch-{target}'/f'nfe-{budget}'
                        cand_key=sha([plan['plan_sha256'],context['context_id'],target,budget])
                        candidate=reference if budget==32 else verify_run(cand_dir,cand_key)
                        if candidate is None:
                            old_row=old.get((prompt_id,seed,target,budget))
                            if (old_row and old_row['reference_audio_sha256']==reference['audio_sha256']
                                    and old_row['checkpoint_id']==plan['checkpoint_id']
                                    and old_row['generation_config']['precision']==plan['precision']):
                                source=(Path(reuse_root)/old_row['candidate_audio_path']).resolve()
                                if source.is_relative_to(Path(reuse_root).resolve()) and source.is_file():
                                    trace=read(source.with_name('trace.json'));audio,rate=sf.read(source,dtype='float32')
                                    if (hashlib.sha256(audio.tobytes()).hexdigest()==old_row['candidate_audio_sha256']
                                            and not matching_prefix(reference,trace,target)):
                                        trace.update(audio=audio,sample_rate=rate,reused_source_audio=True,
                                                     reused_source_trace_sha256=file_sha(source.with_name('trace.json')))
                                        candidate=persist_run(cand_dir,trace,cand_key);reused_old+=1
                        if candidate is None:
                            result=generate_with_hooks(runtime,target_patch=target,target_nfe=budget,prefix_cache=cache,**common)
                            candidate=persist_run(cand_dir,result,cand_key)
                        row=build_observation(prompt=prompt,seed=seed,speaker_id='single_voice_pilot',patch_index=target,
                            budget=budget,candidate=candidate,reference=reference,checkpoint_id=plan['checkpoint_id'],
                            conditioning_id=sha({'ref_audio':None,'speaker_scale':1.5}),experiment=identity,recorder_equivalence=True)
                        if not row['matched_context']:raise ValueError(row['match_errors'])
                        row.update(schema_version='patch-nfe-v2',feature_schema_version=FEATURE_SCHEMA_VERSION,
                            patch_id=context['context_id'],context_id=context['context_id'],dataset_id=plan['dataset_id'],
                            split=context['split'],record_status='measured',audio_valid=True,
                            not_truncated=len(candidate['patches'])<plan['max_generate_length'],counterfactual_reviewed=None,
                            quality_measurements={},pre_generation_features={**extract_features(prompt['text']),'patch_index':target},
                            reference_replay_verified=True,primary_pack=context['primary_pack'],
                            candidate_file_sha256=file_sha(Path(candidate['audio_path'])),
                            reference_file_sha256=file_sha(Path(reference['audio_path'])))
                        validate_observation(row)
                        existing[(row['comparison_id'],budget)]=row
                        write(root/'records'/f"{row['comparison_id']}-nfe{budget}.json",row)
                        captured=features[target];patch=reference['patches'][target]
                        sidecar[row['comparison_id']]={k:row[k] for k in ('comparison_id','prompt_id','seed','patch_index',
                            'checkpoint_id','conditioning_id','anchor_state_hash','noise_hash','reference_audio_sha256')}
                        sidecar[row['comparison_id']].update(captured,exact_reference_replay=True,canonical_equivalence=True,
                            raw_hidden_file=f'{directory.name}/hidden_last.npz',raw_hidden_row=target,
                            canonical_evidence_file='canonical_equivalence.json',
                            original_reference_trace_sha256=file_sha(ref_dir/'trace.json'))
                        print(f"{context['context_id']} NFE{budget}: matched; {len(existing)}/{plan['primary_observations']}",flush=True)
                    context_counter+=1
                    dump_jsonl(root/'observations.unscored.jsonl',list(existing.values()))
                    dump_jsonl(capture_root/'state_features.jsonl',list(sidecar.values()))
                    write(capture_root/'SHA256.json',{p.relative_to(capture_root).as_posix():file_sha(p)
                        for p in sorted(capture_root.rglob('*')) if p.is_file() and p.name!='SHA256.json'})
                    progress.update(completed_observations=len(existing),contexts_this_process=context_counter,
                                    authenticated_old_audio_reused=reused_old,elapsed_seconds=time.monotonic()-start)
                    write(root/'progress.json',progress)
                del cache,latents;gc.collect();torch.cuda.empty_cache()
            if len(existing)!=plan['primary_observations']:raise ValueError('Campaign coverage is incomplete')
            progress.update(status='complete',completed_observations=len(existing),elapsed_seconds=time.monotonic()-start)
            write(root/'progress.json',progress)
        except BaseException as exc:
            progress.update(status='failed',error=repr(exc),completed_observations=len(existing),elapsed_seconds=time.monotonic()-start)
            write(root/'progress.json',progress);raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--stage',type=int,default=1);p.add_argument('--reuse-root',type=Path);p.add_argument('--reuse-observations',type=Path)
    a=p.parse_args();collect(a.campaign,a.stage,a.reuse_root,a.reuse_observations)
