"""Freeze attested focused listening reviews without inventing protocol approval.

Human quality verdicts are retained verbatim. Conflicting ASR/signal screens are
recorded separately; the protocol remains initial testing, not a quality gate.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil

from training.contracts import validate_observation, EXPERIMENT_SCHEMA_VERSION, FEATURE_SCHEMA_VERSION
from training.pilot import stable_hash
from training.pilot_labels import QualityPolicy, provisional_label

PROTOCOL = 'rababb-human-listening-focused-initial-v1'
IDENTITY = ('experiment_id', 'candidate_audio_sha256', 'reference_audio_sha256', 'anchor_state_hash', 'noise_hash')


def attach(row, review):
    result = deepcopy(row)
    if review is None or not review.get('listening_pass', '').strip():
        verdict = None
        status = 'unreviewed'
        evidence = None
    else:
        status = review['listening_pass'].strip().lower()
        if status not in ('pass', 'fail', 'unknown'):
            raise ValueError('Invalid human verdict')
        if (review.get('listening_attested', '').lower() != 'true' or not review.get('reviewer_id', '').strip()
                or not review.get('reviewed_at') or any(review.get(k) != row.get(k) for k in IDENTITY)):
            raise ValueError('Listening review lacks attestation or matching identity')
        datetime.fromisoformat(review['reviewed_at'].replace('Z', '+00:00'))
        if status != 'pass' and not review.get('notes', '').strip():
            raise ValueError('Fail/Unknown requires the reviewer explanation')
        verdict = None if status == 'unknown' else status == 'pass'
        evidence = {k: review[k] for k in (*IDENTITY, 'notes', 'reviewer_id', 'reviewed_at')}
        evidence.update(listening_pass=verdict, listening_attested=True, recorded_verdict=status)
    if not row.get('matched_context') or not row.get('audio_integrity_verified') or row.get('recorder_equivalence') is not True:
        raise ValueError('Require matched measured observations with verified audio')
    val = row.get('candidate_validation') or {}
    if verdict is True and (val.get('ok') is not True or val.get('checks', {}).get('at_cap')):
        raise ValueError('Passing audio is invalid or truncated; resolve before import')
    auto, reason = provisional_label(row, row.get('candidate_validation'), row.get('reference_validation'),
                                    row.get('candidate_quality'), row.get('reference_quality'),
                                    QualityPolicy(**row['label_policy']), verdict)
    result.update(schema_version=EXPERIMENT_SCHEMA_VERSION, feature_schema_version=FEATURE_SCHEMA_VERSION,
                  record_status='measured', patch_id=f"{row['prompt_id']}:patch-{row['patch_index']}", solver='euler',
                  label_protocol=PROTOCOL if evidence else None, source_label_protocol=row.get('label_protocol'),
                  quality_pass=verdict, manual_review=evidence, review_verified=evidence is not None,
                  review_status=status, counterfactual_reviewed=evidence is not None,
                  audio_valid=bool(val.get('ok')), not_truncated=not bool(val.get('checks', {}).get('at_cap')),
                  quality_team_protocol_approved=False, approval_scope='User-authorized initial testing only',
                  label_reason='human_attested_'+status, automatic_policy_outcome=auto,
                  automatic_policy_reason=reason, automatic_human_disagreement=evidence is not None and auto != verdict,
                  label_semantics='Paired human quality verdict; automatic screens retained separately, not substituted for human labels',
                  quality_measurements={f'{side}_{k}': (row.get(side+'_quality') or {}).get(k)
                                        for side in ('candidate','reference') for k in ('wer','cer','sim_ref')})
    validate_observation(result)
    return result


def main():
    import soundfile as sf
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('observations','reviews','audio-root','output'):parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args()
    if a.output.exists():parser.error('Use a new snapshot directory')
    rows=[json.loads(l) for l in a.observations.read_text(encoding='utf-8').splitlines() if l.strip()]
    with a.reviews.open(encoding='utf-8-sig',newline='') as fp:reviews=list(csv.DictReader(fp))
    lookup={}
    for review in reviews:
        key=(review['comparison_id'],int(review['nfe']))
        if key in lookup:raise ValueError('Duplicate human review')
        lookup[key]=review
    if set(lookup)-{(r['comparison_id'],r['nfe']) for r in rows}:raise ValueError('Review not found in collection')
    root=a.audio_root.resolve();output=[]
    for row in rows:
        for side in ('candidate','reference'):
            path=(root/row[side+'_audio_path']).resolve()
            if not path.is_relative_to(root):raise ValueError('Audio escapes supplied collection')
            data,sr=sf.read(path,dtype='float32')
            if hashlib.sha256(data.tobytes()).hexdigest()!=row[side+'_audio_sha256'] or sr!=row[side+'_sample_rate']:
                raise ValueError('Reviewed audio identity mismatch')
        output.append(attach(row,lookup.get((row['comparison_id'],row['nfe']))))
    a.output.mkdir(parents=True)
    shutil.copyfile(a.reviews,a.output/'human_review_evidence.csv')
    (a.output/'observations.training_v2.jsonl').write_bytes(''.join(json.dumps(r,allow_nan=False)+'\n' for r in output).encode())
    report={'protocol':PROTOCOL,'scope':'Initial human-listening testing only; no final quality-team approval',
            'source_sha256':hashlib.sha256(a.observations.read_bytes()).hexdigest(),
            'review_sha256':hashlib.sha256(a.reviews.read_bytes()).hexdigest(),
            'pass':sum(r['quality_pass'] is True for r in output),'fail':sum(r['quality_pass'] is False for r in output),
            'unknown':sum(r['quality_pass'] is None for r in output),
            'automatic_human_disagreements':[{'comparison_id':r['comparison_id'],'nfe':r['nfe'],'human_quality_pass':r['quality_pass'],
                'automatic_policy_outcome':r['automatic_policy_outcome'],'reason':r['automatic_policy_reason']}
                for r in output if r['automatic_human_disagreement']],
            'quality_team_protocol_approved':False,'human_labels_invented':0,
            'intonation_criterion':'Unnatural or meaning-changing intonation fails; natural variation is acceptable'}
    (a.output/'snapshot_report.json').write_bytes((json.dumps(report,indent=2)+'\n').encode())
    (a.output/'manifest.json').write_bytes((json.dumps({'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in a.output.iterdir() if p.is_file()}},indent=2)+'\n').encode())
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
