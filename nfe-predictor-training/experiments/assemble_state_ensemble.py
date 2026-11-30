"""Average fixed seeds 42/43/44 with identical train-only preprocessing.

This is an experimental diagnostic-range policy: range violations are exposed
but do not veto choices. It is not a calibrated or quality-approved policy.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import torch

from models.ensemble import SeedEnsemble
from training.state_checkpoint import load_state_checkpoint
from training.state_predictor import StatePredictor


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def assemble(study, output):
    study,output=map(Path,(study,output))
    if output.exists():raise ValueError('Use a new ensemble study output')
    source=read(study/'report.json')
    groups=defaultdict(list)
    for m in source['models']:
        if m['recipe']=='text+hidden-pca4' and m['method']=='mlp' and m['epochs']==100:
            groups[m['fold']].append(m)
    if not groups:raise ValueError('Missing selected recipe')
    output.mkdir(parents=True)
    models=[];mapping={}
    for fold,records in groups.items():
        records=sorted(records,key=lambda r:r['seed'])
        if [r['seed'] for r in records]!=[42,43,44]:raise ValueError('Expected exactly the predeclared seeds')
        directories=[study/r['directory'] for r in records]
        # Each member validates its own complete file inventory before loading.
        members=[StatePredictor(d) for d in directories]
        prep=read(directories[0]/'preprocessing.json')
        if any(read(d/'preprocessing.json')!=prep for d in directories):raise ValueError('Member preprocessing differs')
        meta=read(directories[0]/'metadata.json')
        for member in members[1:]:
            for key in ('source_sha256','capture_sidecar_sha256','heldout_families','train_families','recipe'):
                if member.metadata[key]!=meta[key]:raise ValueError('Ensemble source/fold mismatch')
        meta.update(method='mlp_ensemble',ensemble_seeds=[42,43,44],range_policy='diagnostic_only',
                    aggregation='arithmetic_mean_of_pass_probabilities',
                    policy_note='Preset .95 cutoff; coordinate min/max is diagnostic only. No quality guarantee or final test.')
        directory=output/'models'/fold/'text+hidden-pca4-mlp-ensemble-epochs100';directory.mkdir(parents=True)
        arrays={}
        for i in range(len(members[0].weights)):
            arrays[f'W{i}']=np.stack([m.weights[i][0] for m in members])
            arrays[f'b{i}']=np.stack([m.weights[i][1] for m in members])
        np.savez(directory/'model.npz',**arrays)
        ensemble=SeedEnsemble(meta['input_dim'],hidden_dims=tuple(meta['hidden_dims']))
        for target,d in zip(ensemble.members,directories):target.load_state_dict(load_state_checkpoint(d/'checkpoint.pt')[0].state_dict())
        ensemble.eval()
        torch.save({'model_state_dict':ensemble.state_dict(),'metadata':meta,'preprocessing':prep},directory/'checkpoint.pt')
        write(directory/'metadata.json',meta);write(directory/'preprocessing.json',prep)
        write(directory/'history.json',{'member_histories':[read(d/'history.json') for d in directories]})
        write(directory/'SHA256.json',{p.name:sha(p) for p in directory.iterdir() if p.is_file()})
        restored=StatePredictor(directory)
        rng=np.random.default_rng(11);x=rng.normal(size=(20,meta['input_dim']))
        def forward(model):
            v=x.copy()
            for i,(w,b) in enumerate(model.weights):
                v=v@w+b
                if i<len(model.weights)-1:v=np.maximum(v,0)
            return 1/(1+np.exp(-np.clip(v,-700,700)))
        expected=np.mean([forward(m) for m in members],axis=0)
        loaded,_,_=load_state_checkpoint(directory/'checkpoint.pt')
        with torch.no_grad():actual=loaded(torch.tensor(x,dtype=torch.float32)).sigmoid().numpy()
        np.testing.assert_allclose(actual,expected,atol=1e-6,rtol=1e-5)
        record={**records[0],'directory':directory.relative_to(output).as_posix(),'method':'mlp_ensemble',
                'seed':'ensemble42-43-44','ensemble_seeds':[42,43,44],'range_guard':False,
                'max_numpy_torch_probability_difference':float(np.max(abs(actual-expected)))}
        models.append(record)
        for r in records:mapping[r['directory']]=record['directory']
    predictions=defaultdict(list)
    for line in (study/'predictions.jsonl').read_text().splitlines():
        r=json.loads(line)
        if r['model'] in mapping:predictions[(mapping[r['model']],r['comparison_id'])].append(r)
    exported=[]
    for (model,cid),rs in predictions.items():
        if len(rs)!=3:raise ValueError('Incomplete ensemble predictions')
        exported.append({**rs[0],'model':model,'probabilities':np.mean([r['probabilities'] for r in rs],axis=0).tolist()})
    # Replace member metrics with the actual averaged probabilities.
    for m in models:
        rs=[r for r in exported if r['model']==m['directory']]
        p=np.array([r['probabilities'] for r in rs]);y=np.array([r['targets'] for r in rs]);mask=np.array([r['mask'] for r in rs],dtype=bool)
        metrics={'observed':int(mask.sum()),'brier':float(((p-y)**2)[mask].mean()),
                 'failures_predicted_pass_at_0_5':int(((y==0)&(p>=.5)&mask).sum()),
                 'passes_predicted_fail_at_0_5':int(((y==1)&(p<.5)&mask).sum())}
        m['evaluation_metrics']=metrics
        # Member training and threshold metrics are not ensemble metrics.
        for key in ('train_metrics','preset_selection_diagnostics','same_machine_repeat_bitwise_equal'):
            m.pop(key,None)
    (output/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in exported),encoding='utf-8')
    report={**source,'models':models,'saved_models':len(models),'comparison':[], 'overhead':[],
            'ensemble_parent_study':str(study),'ensemble_parent_source_commit':source['source_commit'],
            'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'source_dirty':bool(subprocess.check_output(['git','status','--porcelain'],text=True).strip()),
            'range_policy':'diagnostic_only','scope':'Previously inspected development families; research only'}
    write(output/'report.json',report)
    shutil.copyfile(study/'state_features.jsonl',output/'state_features.jsonl')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps({'models':assemble(a.study,a.output)['saved_models']}))
