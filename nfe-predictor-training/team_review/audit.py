"""Independent artifact/grid audit; never assigns perceptual quality labels."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import soundfile as sf
from training.contracts import validate_observation,CANDIDATE_NFES
from training.pilot import matching_prefix
from team_review.plan import write,sha


def audit(campaign,full_audio=True,allow_incomplete=False):
    root=Path(campaign).resolve()
    plan=json.loads((root/'campaign_plan.json').read_text(encoding='utf-8'))
    unhashed={k:v for k,v in plan.items() if k!='plan_sha256'}
    if sha(unhashed)!=plan['plan_sha256']:raise ValueError('Frozen plan SHA differs')
    if tuple(plan['budgets'])!=tuple(CANDIDATE_NFES):raise ValueError('Nine-budget contract differs')
    contexts={c['context_id']:c for c in plan['contexts']}
    rows=[json.loads(line) for line in (root/'observations.unscored.jsonl').read_text(encoding='utf-8').splitlines() if line]
    grouped=defaultdict(list);audio={};traces={};replays={};budget_counts=Counter();cap_hits=[]
    for row in rows:
        validate_observation(row)
        context=contexts[row['context_id']]
        for key in ('prompt_family_id','split','seed','text'):
            if row[key]!=context[key]:raise ValueError('Row differs from frozen context: '+key)
        if row['quality_pass'] is not None:raise ValueError('Unscored collection contains a fabricated/preloaded label')
        if row['checkpoint_id']!=plan['checkpoint_id']:raise ValueError('Teacher checkpoint differs')
        grouped[row['context_id']].append(row['nfe']);budget_counts[row['nfe']]+=1
        sides={}
        for side in ('candidate','reference'):
            path=Path(row[side+'_audio_path']).resolve()
            if not path.is_relative_to(root):raise ValueError('Audio escapes campaign')
            trace_path=path.with_name('trace.json')
            if trace_path not in traces:traces[trace_path]=json.loads(trace_path.read_text(encoding='utf-8'))
            trace=traces[trace_path];sides[side]=trace
            if trace['audio_sha256']!=row[side+'_audio_sha256']:raise ValueError('Trace/row PCM differs')
            if full_audio and path not in audio:
                samples,rate=sf.read(path,dtype='float32')
                if (samples.ndim!=1 or not len(samples) or not np.isfinite(samples).all()
                        or rate!=row[side+'_sample_rate']
                        or hashlib.sha256(samples.tobytes()).hexdigest()!=row[side+'_audio_sha256']
                        or hashlib.sha256(path.read_bytes()).hexdigest()!=row[side+'_file_sha256']):
                    raise ValueError('Invalid or changed audio')
                audio[path]=len(samples)/rate
        reference=sides['reference'];candidate=sides['candidate'];target=row['patch_index']
        if matching_prefix(reference,candidate,target):raise ValueError('Candidate state/noise prefix differs')
        for key in ('anchor_state_hash','noise_hash'):
            if reference['patches'][target][key]!=row[key]:raise ValueError('Row target context hash differs')
        if candidate['nfe_per_patch'][target]!=row['nfe']:raise ValueError('Target budget differs')
        if any(n!=32 for i,n in enumerate(candidate['nfe_per_patch']) if i!=target):raise ValueError('More than target changed')
        if reference['patches'][target]['llm_hidden_hash']!=row['prepatch_llm_hidden_hash']:raise ValueError('Pre-patch hidden identity differs')
        ref_dir=Path(row['reference_audio_path']).parent
        if ref_dir not in replays:
            replay=json.loads((ref_dir/'cached_all32_replay.json').read_text(encoding='utf-8'))
            if (replay.get('passed') is not True or replay['audio_sha256']!=reference['audio_sha256']
                    or replay['source_trace_sha256']!=hashlib.sha256((ref_dir/'trace.json').read_bytes()).hexdigest()):
                raise ValueError('Exact reference replay evidence differs')
            replays[ref_dir]=True
        if not row['not_truncated']:cap_hits.append({'context_id':row['context_id'],'nfe':row['nfe']})
    full_contexts=[];partial_contexts=[]
    for context,budgets in grouped.items():
        if len(budgets)!=len(set(budgets)):
            raise ValueError('Duplicate budget in context: '+context)
        if sorted(budgets)!=list(CANDIDATE_NFES):
            if allow_incomplete:
                partial_contexts.append({'context_id':context,'available_budgets':sorted(budgets),
                    'missing_budgets':sorted(set(CANDIDATE_NFES)-set(budgets))})
                continue
            raise ValueError('Published context must contain exactly all nine budgets: '+context)
        full_contexts.append(context)
    canonical=json.loads((root/'canonical_equivalence.json').read_text(encoding='utf-8'))
    if canonical.get('passed') is not True:raise ValueError('Canonical equivalence not passed')
    complete=len(rows)==plan['primary_observations'] and len(full_contexts)==len(contexts)
    report={'schema':'watai-team-campaign-audit-v2','passed':True,'collection_complete':complete,
        'contexts_complete':len(full_contexts),'contexts_planned':len(contexts),'observations':len(rows),
        'pending_contexts':partial_contexts,
        'observations_planned':plan['primary_observations'],'counts_by_budget':dict(sorted(budget_counts.items())),
        'references_replayed_exactly':len(replays),'unique_waveforms_verified':len(audio),
        'audio_integrity_scanned':full_audio,'duration_seconds_min':min(audio.values()) if audio else None,
        'duration_seconds_max':max(audio.values()) if audio else None,'cap_hit_observations':cap_hits,
        'split_context_counts':dict(Counter(contexts[c]['split'] for c in full_contexts)),
        'new_human_labels':0,'perceptual_quality_established':False,'plan_sha256':plan['plan_sha256']}
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--allow-incomplete',action='store_true',help='Report valid pending contexts in an active/resumed collection journal')
    a=p.parse_args();result=audit(a.campaign,allow_incomplete=a.allow_incomplete);write(a.output,result);print(json.dumps(result,indent=2))
