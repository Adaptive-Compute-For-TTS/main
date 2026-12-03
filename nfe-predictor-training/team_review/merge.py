"""Validate returned reviews, retain disagreements and export masked patch targets."""
from __future__ import annotations
import argparse,csv,json,hashlib
from collections import defaultdict,Counter
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from team_review.plan import write,sha
from team_review.protocol import PROTOCOL_RECORD
from training.contracts import CANDIDATE_NFES,validate_observation
from training.pilot import dump_jsonl

IDENTITIES=('candidate_token','candidate_audio_sha256','reference_audio_sha256','anchor_state_hash','noise_hash')


def truth(value):
    if value is True or value=='true':return True
    if value is False or value=='false':return False
    raise ValueError('Expected an explicit boolean')


def read_reviews(path):
    path=Path(path)
    if path.suffix.lower()=='.json':
        value=json.loads(path.read_text(encoding='utf-8-sig'))
        return value['reviews']
    with path.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))


def validate_review(raw,index):
    row=deepcopy(raw);task=index['tasks'].get(row.get('task_id'))
    if task is None:raise ValueError('Unknown task ID')
    pack=next((p for p in index['ready_packs'] if p['pack_id']==row.get('pack_id')),None)
    if pack is None or row.get('pack_sha256')!=pack['pack_sha256'] or row.get('dataset_id')!=index['dataset_id']:
        raise ValueError('Wrong pack snapshot or dataset')
    if row.get('protocol_version')!=PROTOCOL_RECORD['version'] or row.get('protocol_sha256')!=PROTOCOL_RECORD['sha256']:
        raise ValueError('Different/unacknowledged protocol')
    expected=task['observation']
    for key in IDENTITIES:
        value=task['candidate_token'] if key=='candidate_token' else expected[key]
        if row.get(key)!=value:raise ValueError('Review audio/context identity changed: '+key)
    reviewer=row.get('reviewer_id','').strip()
    if len(reviewer)<2:raise ValueError('Missing real reviewer ID')
    row['reviewer_id']=reviewer
    for field in ('reviewed_at','reference_reviewed_at'):
        try:timestamp=datetime.fromisoformat(row[field].replace('Z','+00:00'))
        except (ValueError,KeyError):raise ValueError('Invalid review timestamp')
        if timestamp.tzinfo is None:raise ValueError('Review timestamps need an explicit timezone')
    for field in ('protocol_acknowledged','listening_attested'):
        if not truth(row.get(field)):raise ValueError('Missing actual listening/protocol attestation')
        row[field]=True
    for field in ('candidate_playback_observed','reference_playback_observed'):
        row[field]=truth(row.get(field))
    for field in ('candidate_verdict','reference_verdict'):
        if row.get(field) not in ('pass','fail','unknown'):raise ValueError('Invalid verdict')
    if row.get('listening_method') not in ('browser','external'):raise ValueError('Invalid listening method')
    if row['listening_method']=='browser' and not all(truth(row.get(k)) for k in ('candidate_playback_observed','reference_playback_observed')):
        raise ValueError('Browser review lacks recorded playback or reference-review evidence')
    defects=row.get('defects',[])
    if isinstance(defects,str):defects=json.loads(defects)
    if not isinstance(defects,list) or any(d not in PROTOCOL_RECORD['defects'] for d in defects):raise ValueError('Invalid defect categories')
    row['defects']=defects
    if row['candidate_verdict']=='fail' and not defects:raise ValueError('Fail needs an observed defect')
    if (row['candidate_verdict']!='pass' or row['listening_method']=='external') and len(row.get('notes','').strip())<3:
        raise ValueError('Review needs explanatory notes')
    row['revision']=int(row.get('revision',1))
    if row['revision']<1:raise ValueError('Invalid review revision')
    return row


def merge(campaign,packs,inputs,output,adjudications=None):
    campaign,packs,output=map(Path,(campaign,packs,output))
    if output.exists():raise ValueError('Use a new immutable merge destination')
    index=json.loads((packs/'admin/task_index.json').read_text(encoding='utf-8'))
    latest={};all_raw=[];sources=[]
    for path in map(Path,inputs):
        sources.append({'file':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        for raw in read_reviews(path):
            r=validate_review(raw,index);all_raw.append(r)
            key=r['task_id'],r['reviewer_id'];old=latest.get(key)
            if old and (r['revision'],r['reviewed_at'])==(old['revision'],old['reviewed_at']) and r!=old:
                raise ValueError('Conflicting copies of the same review revision')
            if old is None or (r['revision'],r['reviewed_at'])>(old['revision'],old['reviewed_at']):latest[key]=r
    votes=defaultdict(list);ref_votes=defaultdict(list)
    for r in latest.values():votes[r['candidate_token']].append(r);ref_votes[r['reference_audio_sha256']].append(r)
    decisions={}
    if adjudications:
        for line in Path(adjudications).read_text(encoding='utf-8').splitlines():
            d=json.loads(line)
            if d.get('protocol_version')!=PROTOCOL_RECORD['version'] or d.get('protocol_sha256')!=PROTOCOL_RECORD['sha256']:
                raise ValueError('Adjudication must identify the exact current protocol')
            if (d.get('kind') not in ('reference','candidate') or d.get('verdict') not in ('pass','fail','unknown')
                    or not truth(d.get('listening_attested')) or not d.get('reviewer_id') or not d.get('notes')):
                raise ValueError('Adjudication requires an actual listener, verdict and notes')
            stamp=datetime.fromisoformat(d['reviewed_at'].replace('Z','+00:00'))
            if stamp.tzinfo is None:raise ValueError('Adjudication timestamp needs timezone')
            key=d['kind'],d['key']
            if d['key'] not in (ref_votes if d['kind']=='reference' else votes):
                raise ValueError('Adjudication does not match a returned review')
            if key in decisions:raise ValueError('Duplicate adjudication')
            decisions[key]=d
    rows=[json.loads(line) for line in (campaign/'observations.unscored.jsonl').read_text(encoding='utf-8').splitlines() if line]
    queue=[];same_reviewer_audits=0;agreements=[]
    ref_ok={}
    for ref,opinions in ref_votes.items():
        adjudicated=decisions.get(('reference',ref))
        ref_ok[ref]=adjudicated['verdict']=='pass' if adjudicated else all(r['reference_verdict']=='pass' for r in opinions)
        if not ref_ok[ref]:queue.append({'kind':'reference','key':ref,'issue':'Reference unacceptable or uncertain','reviewers':sorted({r['reviewer_id'] for r in opinions})})
    merged=[];budget_counts={str(b):Counter() for b in CANDIDATE_NFES}
    for source in rows:
        row=deepcopy(source);token=sha([index['dataset_id'],row['comparison_id'],row['nfe']]);opinions=votes.get(token,[])
        distinct=defaultdict(list)
        for r in opinions:distinct[r['reviewer_id']].append(r)
        if any(len(group)>1 for group in distinct.values()):same_reviewer_audits+=1
        if len(distinct)>1:
            people=[group[-1] for group in distinct.values()]
            known=[r['candidate_verdict'] for r in people if r['candidate_verdict']!='unknown']
            if len(known)>=2:agreements.append(len(set(known))==1)
        verdicts={r['candidate_verdict'] for r in opinions}
        decision=decisions.get(('candidate',token))
        candidate=decision['verdict'] if decision else next(iter(verdicts)) if len(verdicts)==1 else 'unknown'
        if len(verdicts)>1 and not decision:queue.append({'kind':'candidate','key':token,'issue':'Disagreement; no automatic majority label','reviewers':sorted(distinct)})
        eligible=bool(opinions) and ref_ok.get(row['reference_audio_sha256'],False)
        quality=(candidate=='pass') if eligible and candidate in ('pass','fail') else None
        if quality is True and not(row['audio_valid'] and row['not_truncated']):
            quality=None;queue.append({'kind':'candidate','key':token,'issue':'Pass contradicts technical validity/cap evidence','reviewers':sorted(distinct)})
        row['quality_pass']=quality
        if opinions:
            evidence=decision or sorted(opinions,key=lambda r:r['reviewed_at'])[-1]
            row.update(counterfactual_reviewed=True,label_protocol=PROTOCOL_RECORD['version'],
                review_verified=True,audio_integrity_verified=True,quality_team_protocol_approved=False,
                team_review_evidence=opinions,team_review_adjudication=decision,
                manual_review={'listening_pass':quality,'recorded_verdict':candidate,
                    'listening_attested':True,'reviewer_id':evidence['reviewer_id'],'reviewed_at':evidence['reviewed_at'],
                    'notes':evidence.get('notes',''),**{k:row[k] for k in ('experiment_id','candidate_audio_sha256','reference_audio_sha256','anchor_state_hash','noise_hash')}})
        validate_observation(row);merged.append(row)
        budget_counts[str(row['nfe'])]['pass' if quality is True else 'fail' if quality is False else 'unknown']+=1
    output.mkdir(parents=True)
    dump_jsonl(output/'observations.training_v2.initial_research.jsonl',merged)
    # A separate training view masks test outcomes; opening test labels is an explicit evaluation step.
    training=deepcopy(merged)
    for row in training:
        if row['split']=='test':
            row['quality_pass']=None
            for key in ('manual_review','team_review_evidence','team_review_adjudication'):row.pop(key,None)
    dump_jsonl(output/'observations.train_val_only.jsonl',training)
    dump_jsonl(output/'review_audit.jsonl',all_raw)
    dump_jsonl(output/'adjudication_queue.jsonl',queue)
    report={'dataset_id':index['dataset_id'],'returned_review_records':len(all_raw),'latest_task_reviewer_records':len(latest),
        'canonical_observations':len(rows),'known_labels':sum(r['quality_pass'] is not None for r in merged),
        'unknown_labels':sum(r['quality_pass'] is None for r in merged),'by_budget':{k:dict(v) for k,v in budget_counts.items()},
        'adjudication_items':len(queue),'same_reviewer_audit_candidates':same_reviewer_audits,
        'independent_known_pairs':len(agreements),'independent_known_agreement':sum(agreements)/len(agreements) if agreements else None,
        'source_review_sha256':sources,'protocol':PROTOCOL_RECORD,'approval_fabricated':False,
        'scope':'Actual self-identified listening reviews; masked unknowns and unresolved references; repeated votes are not extra training examples.'}
    write(output/'merge_report.json',report);return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True);p.add_argument('--packs',type=Path,required=True)
    p.add_argument('--reviews',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--adjudications',type=Path)
    a=p.parse_args();r=merge(a.campaign,a.packs,a.reviews,a.output,a.adjudications);print(json.dumps({k:v for k,v in r.items() if k not in ('protocol','source_review_sha256')},indent=2))
