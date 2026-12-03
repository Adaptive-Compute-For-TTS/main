"""Real GPU equivalence smoke test for all nine NFE values and exact prefix reuse."""
from pathlib import Path
import json,time
import numpy as np
import soundfile as sf

from scripts.generate_patch_pilot import load_pinned_runtime,verify_reference_equivalence
from training.pilot_capture import generate_with_hooks
from training.pilot import matching_prefix
from training.state_capture import StateObserver
from training.contracts import CANDIDATE_NFES


def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def main():
    import torch
    from dots_tts.runtime import DotsTtsRuntime
    root=Path('artifacts/nine-budget-prefix-smoke-v2');root.mkdir(parents=True,exist_ok=True)
    progress={'status':'loading_model','budgets':list(CANDIDATE_NFES),'human_labels_created':0}
    write(root/'progress.json',progress)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    checkpoint='dots-studio/dots.tts-soar@2f9b3e18d70d670d4c701da2dc55ded5755815ce'
    started=time.monotonic()
    try:
        runtime=load_pinned_runtime(DotsTtsRuntime,model='dots-studio/dots.tts-soar',
                    checkpoint_id=checkpoint,precision='float16',max_generate_length=500)
        capture=StateObserver();text='The kettle is already on the stove.'
        common=dict(text=text,seed=42,reference_nfe=32,prompt_audio_path=None,speaker_scale=1.5,guidance_scale=1.2)
        progress.update(status='reference',device=torch.cuda.get_device_name(0),torch=str(torch.__version__),hip=torch.version.hip)
        write(root/'progress.json',progress)
        reference=generate_with_hooks(runtime,target_patch=None,target_nfe=None,state_observer=capture,capture_prefix_cache=True,**common)
        cache=reference.pop('prefix_cache')
        directory=root/'reference';directory.mkdir(exist_ok=True)
        sf.write(directory/'audio.wav',reference['audio'],reference['sample_rate'],subtype='FLOAT')
        write(directory/'trace.json',{k:v for k,v in reference.items() if k!='audio'})
        np.savez_compressed(directory/'prefix_latents.npz',latents=np.stack([x.detach().cpu().numpy() for x in cache['latents']]))
        np.savez_compressed(directory/'hidden_last.npz',hidden=np.stack(capture.vectors))
        write(directory/'captured_features.json',capture.records)
        progress['status']='canonical_equivalence';write(root/'progress.json',progress)
        evidence=verify_reference_equivalence(runtime,reference,seed=42,text=text,reference_nfe=32,ref_audio=None,guidance_scale=1.2,speaker_scale=1.5)
        write(directory/'equivalence.json',evidence)
        target=len(reference['patches'])-1
        results=[]
        for budget in [32,4,6,8,10,12,16,20,24]:
            progress.update(status='candidate',nfe=budget,target_patch=target,completed=results)
            write(root/'progress.json',progress)
            result=generate_with_hooks(runtime,target_patch=target,target_nfe=budget,prefix_cache=cache,**common)
            errors=matching_prefix(reference,result,target)
            if errors:raise ValueError(errors)
            if budget==32 and result['audio_sha256']!=reference['audio_sha256']:
                raise ValueError('Cached all32 replay changed the canonical complete waveform')
            dest=root/f'nfe-{budget}';dest.mkdir(exist_ok=True)
            sf.write(dest/'audio.wav',result['audio'],result['sample_rate'],subtype='FLOAT')
            write(dest/'trace.json',{k:v for k,v in result.items() if k!='audio'})
            results.append(dict(nfe=budget,matched_context=True,audio_sha256=result['audio_sha256'],
                patches=len(result['patches']),prefix_reused=target,
                physical_evaluations=sum(p['physical_function_evaluations'] for p in result['patches']),
                configured_evaluations=sum(result['nfe_per_patch'])))
            print(f'PASS NFE{budget}: exact prefix/state/noise; {len(result["patches"])} patches',flush=True)
        progress.update(status='complete',completed=results,canonical_equivalence=True,
                        cached_all32_audio_exact=True,elapsed_seconds=time.monotonic()-started)
        write(root/'progress.json',progress)
    except BaseException as exc:
        progress.update(status='failed',error=repr(exc),elapsed_seconds=time.monotonic()-started)
        write(root/'progress.json',progress);raise


if __name__=='__main__':main()
