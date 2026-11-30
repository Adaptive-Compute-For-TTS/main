"""Held-family error analysis for the frozen three-seed research candidate."""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def rows(p):return [json.loads(l) for l in Path(p).read_text(encoding='utf-8').splitlines() if l.strip()]


def metrics(group):
    if not group or any(type(r['quality_pass']) is not bool for r in group):
        raise ValueError('Metrics require nonempty, actually known Boolean labels')
    p=np.array([r['pass_probability'] for r in group]);y=np.array([r['quality_pass'] for r in group])
    failed=~y;predicted_fail=p<.5
    pairs=[float(a<b)+.5*float(a==b) for a in p[failed] for b in p[y]]
    return {'observations':len(group),'pass':int(y.sum()),'fail':int(failed.sum()),
            'brier':float(np.mean((p-y)**2)),'failure_auroc':float(np.mean(pairs)) if pairs else None,
            'failures_detected_at_0_5':int((failed&predicted_fail).sum()),
            'failures_missed_at_0_5':int((failed&~predicted_fail).sum()),
            'passes_rejected_at_0_5':int((y&predicted_fail).sum())}


def analyze(study,observations,output):
    study=Path(study);output=Path(output)
    if output.exists():raise ValueError('Use a new diagnostics path')
    report=read(study/'report.json');models={r['directory']:r for r in report['models']}
    indexed={(r['comparison_id'],r['nfe']):r for r in rows(observations)}
    details=[];seen=set()
    for r in rows(study/'predictions.jsonl'):
        model=models[r['model']]
        if not model['heldout_families']:continue
        for n,p,mask in zip((4,6,8,10,12,16,20,24,32),r['probabilities'],r['mask']):
            if not mask:continue
            original=indexed[r['comparison_id'],n]
            key=r['comparison_id'],n
            if key in seen:raise ValueError('Repeated held-out label')
            seen.add(key)
            if original['prompt_family_id'] not in model['heldout_families']:raise ValueError('Training-family leakage')
            details.append({'comparison_id':key[0],'nfe':n,'prompt_family_id':original['prompt_family_id'],
                'prompt_id':original['prompt_id'],'patch_index':original['patch_index'],'seed':original['seed'],
                'protocol':original['label_protocol'],'quality_pass':original['quality_pass'],
                'pass_probability':p,'notes':(original.get('manual_review') or {}).get('notes','')})
    summary={'all_known':metrics(details),'non_reference_only':metrics([r for r in details if r['nfe']!=32])}
    for field in ('prompt_family_id','protocol','nfe'):
        groups=defaultdict(list)
        for r in details:groups[str(r[field])].append(r)
        summary['by_'+field]={key:metrics(group) for key,group in groups.items()}
    result={'source_sha256':report['source_sha256'],'scope':'Previously inspected family holdouts; descriptive, not final validation',
        'threshold_calibrated':False,'human_labels_created':0,'summary':summary,
        'missed_failures':[r for r in details if r['quality_pass'] is False and r['pass_probability']>=.5],
        'all_heldout_predictions':details}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('study','observations','output'):p.add_argument('--'+arg,required=True,type=Path)
    a=p.parse_args();print(json.dumps(analyze(a.study,a.observations,a.output)['summary'],indent=2))
