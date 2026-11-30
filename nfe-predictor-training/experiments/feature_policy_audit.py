"""Compare frozen feature-ablation policies with train-only range guards.

This is exploratory policy sensitivity on the existing pilot, not calibration
or an independent final test. Human unknowns remain unknown.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.feature_bundle import load_features
from experiments.selector_deliverables import _decision, read_index, summarize_decisions
from experiments.train_predictor import _numpy_probabilities
from training.predictor_bundle import choose_nfe
from training.targets import build_targets, read_observations


def audit(study, observations, costs, acoustic, output):
    study,observations,output=Path(study),Path(observations),Path(output)
    if output.exists():raise ValueError('Use a new output directory')
    source_hash=hashlib.sha256(observations.read_bytes()).hexdigest()
    study_report=json.loads((study/'report.json').read_text(encoding='utf-8'))
    if study_report['source_sha256']!=source_hash:
        raise ValueError('Feature study uses a different label snapshot')
    rows=read_observations(observations);examples=build_targets(rows)
    by_id={e.comparison_id:e for e in examples}
    outcomes={(r['comparison_id'],r['nfe']):r['quality_pass'] for r in rows}
    costs,acoustic=read_index(costs),read_index(acoustic)
    if set(costs)!=set(outcomes) or set(acoustic)!=set(outcomes):
        raise ValueError('Quality/cost records do not match observation identities')
    for r in rows:
        acoustic[(r['comparison_id'],r['nfe'])]['wer_delta']=r['candidate_quality']['wer']-r['reference_quality']['wer']
    loaded_features={};aggregated=defaultdict(list);models=0
    for directory in sorted((study/'models').glob('*/spec-*-seed-*')):
        meta=json.loads((directory/'metadata.json').read_text(encoding='utf-8'))
        prep=json.loads((directory/'preprocessing.json').read_text(encoding='utf-8'))
        if meta['source_sha256']!=source_hash:
            raise ValueError('Saved model label snapshot differs from study')
        feature_path=(study/prep['feature_directory']).resolve()
        if not feature_path.is_relative_to(study.resolve()):
            raise ValueError('Feature path escapes study')
        if feature_path not in loaded_features:loaded_features[feature_path]=load_features(feature_path)
        fitted=loaded_features[feature_path]
        train_ids=set(prep['fit_comparison_ids']);families=set(meta['train_families'])
        train=[by_id[cid] for cid in train_ids]
        if any(e.prompt_family_id not in families for e in train):
            raise ValueError('Training normalizer IDs include a nontraining family')
        heldout=set(meta['heldout_families'])
        if families & heldout:raise ValueError('Family split overlap')
        evaluated=[e for e in examples if e.prompt_family_id in heldout] if heldout else examples
        raw=lambda e:np.append(fitted(e.text),float(e.patch_index))
        fit_raw=np.asarray([raw(e) for e in train])
        low,high=fit_raw.min(axis=0),fit_raw.max(axis=0)
        mean,std=np.asarray(prep['mean']),np.asarray(prep['std'])
        if np.any(std<=0) or not np.isfinite(std).all():raise ValueError('Invalid fitted scales')
        with np.load(directory/'model.npz',allow_pickle=False) as saved:
            weights=[(saved[f'W{i}'].astype(np.float64),saved[f'b{i}'].astype(np.float64)) for i in range(3)]
        vectors=np.asarray([raw(e) for e in evaluated])
        probabilities=_numpy_probabilities(weights,(vectors-mean)/std)
        if probabilities.shape!=(len(evaluated),9) or not np.isfinite(probabilities).all():
            raise ValueError('Invalid probability matrix')
        scope='development_family_holdout' if heldout else 'full_pilot_with_training_overlap'
        for threshold in (.5,.75,.95):
            key=(meta['feature_spec'],meta['training_config']['seed'],scope,threshold)
            for e,vector,p in zip(evaluated,vectors,probabilities):
                scores={str(b):float(value) for b,value in zip(meta['budgets'],p)}
                outside=bool(np.any(vector<low)|np.any(vector>high))
                selected=choose_nfe(scores,meta['training_supported_budgets'],threshold=threshold,
                                    experimental=True,outside_training_feature_range=outside)
                aggregated[key].append(_decision(e,selected,outcomes,costs,acoustic,train_ids,families))
        models+=1
    summaries=[];details=[]
    for (feature,seed,scope,threshold),decisions in sorted(aggregated.items()):
        if len({r['comparison_id'] for r in decisions})!=len(decisions):
            raise ValueError('A family was evaluated in more than one fold')
        identity={'feature':feature,'seed':seed,'scope':scope,'threshold':threshold}
        summaries.append({**identity,**summarize_decisions(decisions)})
        details.extend({**identity,**r} for r in decisions)
    result={'source_sha256':source_hash,'models_evaluated':models,'summaries':summaries,
            'thresholds':[.5,.75,.95],'range_guard_fit':'Only each model preprocessing fit_comparison_ids',
            'threshold_calibrated':False,'final_model_selected':False,'deployment_ready':False,
            'human_labels_created':0,'final_test_evaluated':False,
            'limitations':['Development family folds already used in feature comparisons; not untouched final tests.',
                           'The full-pilot audit includes training comparisons.',
                           'Unreviewed selected outcomes remain unknown; zero known failures is not quality preservation.',
                           'Cost is actual emitted NFE in isolated target-patch interventions, not full-policy wall time.']}
    output.mkdir(parents=True)
    (output/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (output/'decisions.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in details),encoding='utf-8')
    flat=[{k:v for k,v in r.items() if not isinstance(v,(list,dict))} for r in summaries]
    with (output/'summary.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('study','observations','costs','acoustic','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    a=parser.parse_args(argv)
    result=audit(a.study,a.observations,a.costs,a.acoustic,a.output)
    print(json.dumps({'models':result['models_evaluated'],'policy_summaries':len(result['summaries']),
                      'human_labels_created':0},indent=2))


if __name__=='__main__':main()
