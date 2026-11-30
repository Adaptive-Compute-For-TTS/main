"""Optional shallow-tree/forest development comparisons on the same state data.

Run in the separate quality/research environment with scikit-learn installed.
The CPU training requirements and canonical MLP implementation are unchanged.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess

import numpy as np

from experiments.patch_state import sha, write, read_rows
from experiments.partial_review import metrics, selection_diagnostic, _audit_known_reviews
from experiments.ablation_train import SplitArrays, fit_standardizer
from features.patch_state import STATE_SCHEMA
from training.state_dataset import bind_states,bind_solver_states, fit_hidden_pca, state_vector
from training.targets import read_observations, build_targets
from training.contracts import CANDIDATE_NFES
from training.tree_inference import predict_tree


def run(observations,capture,output,*,recipes=('text5','text+state','text+hidden-pca4')):
    import sklearn
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    observations,capture,output=map(Path,(observations,capture,output))
    if output.exists():raise ValueError('Use a new tree study directory')
    manifest=json.loads((capture/'SHA256.json').read_text())
    for relative,digest in manifest.items():
        path=(capture/relative).resolve()
        if not path.is_relative_to(capture.resolve()) or sha(path)!=digest:raise ValueError('Capture integrity mismatch')
    progress=json.loads((capture/'progress.json').read_text())
    if progress['status']!='complete' or progress['source_sha256']!=sha(observations):raise ValueError('Capture source differs')
    data=read_observations(observations)
    for protocol in {r['label_protocol'] for r in data if r['quality_pass'] is not None}:
        _audit_known_reviews([r for r in data if r['quality_pass'] is not None and r['label_protocol']==protocol])
    state=bind_states(data,read_rows(capture/'state_features.jsonl'))
    if any(recipe.endswith('+probe') for recipe in recipes):state=bind_solver_states(data,read_rows(capture/'state_features.jsonl'))
    examples=[e for e in build_targets(data) if any(e.mask)]
    families=sorted({e.prompt_family_id for e in examples})
    cache={}
    def hidden(e):
        record=state[e.comparison_id];path=capture/record['raw_hidden_file']
        if path not in cache:
            with np.load(path,allow_pickle=False) as saved:cache[path]=saved['hidden'].copy()
        return cache[path][record['raw_hidden_row']]
    output.mkdir(parents=True)
    models=[];predictions=[];skipped=[]
    folds=[('all-reviewed-train-only',examples,examples)]+[(f'heldout-{f}',[e for e in examples if e.prompt_family_id!=f],[e for e in examples if e.prompt_family_id==f]) for f in families]
    for fold,train,evaluated in folds:
        for recipe in recipes:
            projection=None
            if recipe.startswith('text+hidden-pca4'):
                try:projection=fit_hidden_pca(np.stack([hidden(e) for e in train]))
                except ValueError as exc:
                    skipped.append({'fold':fold,'recipe':recipe,'reason':str(exc)});continue
            def raw(group):return np.stack([state_vector(e.text,e.patch_index,state[e.comparison_id]['state_features'],recipe=recipe,
                hidden=hidden(e) if projection is not None else None,projection=projection,
                probe_features=state[e.comparison_id].get('solver_probe_features')) for e in group])
            x=raw(train);mean,std=fit_standardizer(x);x=(x-mean)/std
            xt=(raw(evaluated)-mean)/std
            a=SplitArrays(x,np.asarray([e.targets for e in train]),np.asarray([e.mask for e in train]))
            b=SplitArrays(xt,np.asarray([e.targets for e in evaluated]),np.asarray([e.mask for e in evaluated]))
            support=[n for i,n in enumerate(CANDIDATE_NFES) if a.m[:,i].sum()]
            for method in ('tree_depth2','forest_depth3'):
                for seed in (42,43,44):
                    fitted=[];prob=np.full(b.y.shape,.5)
                    for j,budget in enumerate(CANDIDATE_NFES):
                        mask=a.m[:,j].astype(bool);y=a.y[mask,j]
                        if not len(y):fitted.append(None);continue
                        if len(np.unique(y))==1:
                            value=float((y.sum()+1)/(len(y)+2));prob[:,j]=value
                            fitted.append({'constant':value,'known_training_labels':len(y)});continue
                        estimator=(DecisionTreeClassifier(max_depth=2,min_samples_leaf=2,random_state=seed) if method=='tree_depth2'
                            else RandomForestClassifier(n_estimators=100,max_depth=3,min_samples_leaf=2,random_state=seed,n_jobs=1))
                        estimator.fit(x[mask],y)
                        column=int(np.where(estimator.classes_==1)[0][0]);prob[:,j]=estimator.predict_proba(xt)[:,column]
                        trees=[estimator] if method=='tree_depth2' else estimator.estimators_
                        exported=[]
                        for t in trees:
                            tree=t.tree_;leaf_p=(tree.value[:,0,1]/tree.value[:,0,:].sum(axis=1)).tolist()
                            exported.append({'left':tree.children_left.tolist(),'right':tree.children_right.tolist(),
                                'feature':tree.feature.tolist(),'threshold':tree.threshold.tolist(),'pass_probability':leaf_p})
                        fitted.append({'trees':exported})
                        # Check the portable tree representation against sklearn.
                        direct=[]
                        for vector in xt.astype(np.float32):
                            values=[]
                            for t in exported:
                                values.append(predict_tree(t,vector))
                            direct.append(np.mean(values))
                        np.testing.assert_allclose(direct,prob[:,j],atol=1e-12,rtol=1e-12)
                    directory=output/'models'/fold/f'{recipe}-{method}-seed{seed}';directory.mkdir(parents=True)
                    write(directory/'model_tree.json',{'budgets':list(CANDIDATE_NFES),'heads':fitted})
                    write(directory/'preprocessing.json',{'recipe':recipe,'mean':mean.tolist(),'std':std.tolist(),
                        'min':raw(train).min(axis=0).tolist(),'max':raw(train).max(axis=0).tolist(),
                        'hidden_projection':projection,'fit_comparison_ids':[e.comparison_id for e in train]})
                    record={'directory':directory.relative_to(output).as_posix(),'fold':fold,'recipe':recipe,'method':method,'seed':seed,
                        'train_families':sorted({e.prompt_family_id for e in train}),
                        'heldout_families':sorted({e.prompt_family_id for e in evaluated}-{e.prompt_family_id for e in train}),
                        'evaluation_metrics':metrics(prob,b),
                        'preset_selection_diagnostics':[selection_diagnostic(prob,evaluated,support,t) for t in (.5,.75,.95)]}
                    models.append(record)
                    for e,p in zip(evaluated,prob):predictions.append({'model':record['directory'],'comparison_id':e.comparison_id,
                        'targets':list(e.targets),'mask':list(e.mask),'probabilities':p.tolist()})
    groups=defaultdict(list)
    for r in models:
        if r['heldout_families']:groups[(r['recipe'],r['method'],r['seed'])].append(r)
    summaries=[]
    for (recipe,method,seed),group in sorted(groups.items()):
        n=sum(r['evaluation_metrics']['observed'] for r in group)
        summaries.append({'recipe':recipe,'method':method,'seed':seed,'labels':n,
            'brier':sum(r['evaluation_metrics']['brier']*r['evaluation_metrics']['observed'] for r in group)/n,
            'failures_predicted_pass_at_0_5':sum(r['evaluation_metrics']['failures_predicted_pass_at_0_5'] for r in group),
            'passes_predicted_fail_at_0_5':sum(r['evaluation_metrics']['passes_predicted_fail_at_0_5'] for r in group)})
    report={'source_sha256':sha(observations),'capture_sidecar_sha256':sha(capture/'state_features.jsonl'),
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'source_dirty':bool(subprocess.check_output(['git','status','--porcelain'],text=True).strip()),
        'state_feature_schema':STATE_SCHEMA,'sklearn':sklearn.__version__,'saved_models':len(models),
        'comparison':summaries,'models':models,'skipped':skipped,'known_labels':sum(sum(e.mask) for e in examples),
        'scope':'Exploratory previously inspected family holdouts; unguarded preset diagnostics are not approved policies',
        'threshold_calibrated':False,'deployment_ready':False,'quality_team_protocol_approved':False,
        'human_labels_created':0,'portable_tree_parity_verified':True}
    write(output/'report.json',report)
    (output/'predictions.jsonl').write_bytes(''.join(json.dumps(r,allow_nan=False)+'\n' for r in predictions).encode())
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('observations','capture','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--recipes',default='text5,text+state,text+hidden-pca4')
    a=p.parse_args();r=run(a.observations,a.capture,a.output,recipes=tuple(a.recipes.split(',')))
    print(json.dumps({'saved_models':r['saved_models'],'comparison':r['comparison']},indent=2))


if __name__=='__main__':main()
