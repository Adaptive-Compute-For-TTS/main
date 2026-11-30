"""Coverage-aware NFE/quality accounting for frozen state-feature experiments.

Uses measured single-patch intervention costs. Does not calibrate a policy or
claim that the measured costs/labels apply to new full adaptive rollouts.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from training.predictor_bundle import choose_nfe
from training.state_predictor import StatePredictor
from training.state_dataset import bind_states,bind_solver_states
from training.targets import read_observations, build_targets


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def rows(path):return [json.loads(l) for l in Path(path).read_text(encoding='utf-8').splitlines() if l.strip()]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_bytes((json.dumps(value,indent=2,allow_nan=False)+'\n').encode())


def summarize(decisions):
    reference=sum(r['reference_emitted_nfe'] for r in decisions)
    selected=sum(r['selected_emitted_nfe'] for r in decisions)
    known=[r for r in decisions if r['quality_pass'] is not None]
    failed=sum(r['quality_pass'] is False for r in known)
    return {'contexts':len(decisions),'known_pass':len(known)-failed,'known_fail':failed,
            'unknown':len(decisions)-len(known),'nfe_counts':dict(Counter(str(r['nfe']) for r in decisions)),
            'mean_target_nfe':float(np.mean([r['nfe'] for r in decisions])),
            'reference_emitted_nfe':reference,'selected_emitted_nfe':selected,
            'isolated_intervention_nfe_saved_fraction':1-selected/reference,
            'failure_rate_among_reviewed':failed/len(known) if known else None,
            'fallback_reason_counts':dict(Counter(r['reason'] for r in decisions if r['selection_mode']=='reference_fallback'))}


def audit(study,observations,capture,output):
    study,observations,capture,output=map(Path,(study,observations,capture,output))
    if output.exists():raise ValueError('Use a new audit directory')
    source=read(study/'report.json')
    if source['source_sha256']!=sha(observations) or source['capture_sidecar_sha256']!=sha(capture/'state_features.jsonl'):
        raise ValueError('Study, labels and capture do not match')
    data=read_observations(observations)
    indexed=bind_states(data,rows(capture/'state_features.jsonl'))
    if any(r['recipe'].endswith('+probe') for r in source['models']):
        indexed=bind_solver_states(data,rows(capture/'state_features.jsonl'))
    examples=[e for e in build_targets(data) if any(e.mask)]
    by_key={(r['comparison_id'],r['nfe']):r for r in data}
    raw_cache={}
    def hidden(e):
        record=indexed[e.comparison_id];p=(capture/record['raw_hidden_file']).resolve()
        if not p.is_relative_to(capture.resolve()):raise ValueError('Hidden path escapes capture')
        if p not in raw_cache:
            with np.load(p,allow_pickle=False) as arrays:raw_cache[p]=arrays['hidden'].copy()
        return raw_cache[p][record['raw_hidden_row']]
    aggregated=defaultdict(list)
    for record in source['models']:
        directory=study/record['directory'];model=StatePredictor(directory)
        heldout=set(record['heldout_families'])
        evaluated=[e for e in examples if e.prompt_family_id in heldout] if heldout else examples
        scope='development_family_holdout' if heldout else 'training_overlap'
        for e in evaluated:
            score=model.score(e.text,e.patch_index,indexed[e.comparison_id]['state_features'],
                              hidden=hidden(e) if model.recipe.startswith('text+hidden-pca4') else None,
                              probe_features=indexed[e.comparison_id].get('solver_probe_features'))
            for threshold in (.5,.75,.95):
                for guarded in (True,False):
                    choice=choose_nfe(score['pass_probabilities'],model.supported,experimental=True,threshold=threshold,
                                      outside_training_feature_range=score['outside_training_feature_range'] if guarded else False)
                    candidate=by_key[(e.comparison_id,choice['nfe'])]
                    key=(record['recipe'],record['method'],record['epochs'],record['seed'],scope,threshold,guarded)
                    aggregated[key].append({**choice,'comparison_id':e.comparison_id,'prompt_id':e.prompt_id,
                        'patch_index':e.patch_index,'quality_pass':candidate['quality_pass'],
                        'reference_emitted_nfe':candidate['reference_num_patches']*32,
                        'selected_emitted_nfe':(candidate['candidate_num_patches']-1)*32+choice['nfe']})
    summaries=[];details=[]
    for key,decisions in sorted(aggregated.items()):
        if len({r['comparison_id'] for r in decisions})!=len(decisions):raise ValueError('Duplicate held-out context')
        identity=dict(zip(('recipe','method','epochs','seed','scope','threshold','range_guard'),key))
        summaries.append({**identity,**summarize(decisions)})
        details.extend({**identity,**r} for r in decisions)
    result={'source_sha256':sha(observations),'capture_sidecar_sha256':sha(capture/'state_features.jsonl'),
            'evaluated_known_contexts':len(examples),'summaries':summaries,
            'threshold_calibrated':False,'deployment_ready':False,'human_labels_created':0,
            'scope':'Known-context development; presets and unguarded diagnostics are not approved serving policies',
            'cost_scope':'Actual emitted NFE for isolated target-patch interventions, not new policy trajectories or timing',
            'independent_final_test':False}
    output.mkdir(parents=True);write(output/'report.json',result)
    (output/'decisions.jsonl').write_bytes(''.join(json.dumps(r,allow_nan=False)+'\n' for r in details).encode())
    flat=[{k:v for k,v in r.items() if not isinstance(v,(list,dict))} for r in summaries]
    with (output/'summary.csv').open('w',encoding='utf-8',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('study','observations','capture','output'):parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args();report=audit(a.study,a.observations,a.capture,a.output)
    print(json.dumps({'contexts':report['evaluated_known_contexts'],'summaries':len(report['summaries'])}))


if __name__=='__main__':main()
