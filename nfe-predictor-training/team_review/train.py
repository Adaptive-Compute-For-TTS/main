"""Train/export the existing three-MLP predictor with nine actually reviewed heads.

Unreviewed budgets are never activated by changing the serving metadata.
The untouched test split is not evaluated by this command.
"""
from pathlib import Path
from functools import partial
from collections import Counter
import argparse,hashlib,json,shutil,zipfile,sys
import numpy as np
import torch
from team_review.plan import write,PROJECT
from training.contracts import CANDIDATE_NFES
from training.targets import read_observations,build_targets
from training.state_dataset import bind_states,state_vector,fit_hidden_pca,feature_names
from training.state_predictor import StatePredictor
from training.state_checkpoint import load_state_checkpoint
from training.train import TrainingConfig
from features.patch_state import STATE_SCHEMA
from models.mlp import PatchNFEPredictor
from models.ensemble import SeedEnsemble
from experiments.ablation_train import SplitArrays,fit_standardizer,train_mlp
from experiments.partial_review import _audit_known_reviews
from team_review.evaluate import evaluate


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def train(campaign,observations,output,epochs=100,hidden_dims=(8,4),minimum=25):
    campaign,observations,output=map(Path,(campaign,observations,output))
    if output.exists():raise ValueError('Use a new model output')
    plan=json.loads((campaign/'campaign_plan.json').read_text(encoding='utf-8'))
    if json.loads((campaign/'progress.json').read_text())['status']!='complete':raise ValueError('Freeze completed collection before training')
    rows=read_observations(observations)
    known=[r for r in rows if r['quality_pass'] is not None and r['split'] in ('train','val')]
    protocol=_audit_known_reviews(known)
    families={p['prompt_family_id']:p['split'] for p in plan['prompts']}
    for r in rows:
        if r['split']!=families.get(r['prompt_family_id']):raise ValueError('Split differs from frozen family plan')
    train_counts=Counter(r['nfe'] for r in known if r['split']=='train')
    class_counts={str(b):{'pass':sum(r['nfe']==b and r['quality_pass'] is True and r['split']=='train' for r in known),
        'fail':sum(r['nfe']==b and r['quality_pass'] is False and r['split']=='train' for r in known)} for b in CANDIDATE_NFES}
    if any(train_counts[b]<minimum for b in CANDIDATE_NFES):
        raise ValueError(f'Nine-head export requires at least{minimum} actual known training labels per budget; got {dict(train_counts)}. This minimum is an execution guard, not a strength guarantee.')
    capture=campaign/'capture';inventory=json.loads((capture/'SHA256.json').read_text(encoding='utf-8'))
    for name,digest in inventory.items():
        p=(capture/name).resolve()
        if not p.is_relative_to(capture.resolve()) or sha(p)!=digest:raise ValueError('Captured state inventory changed')
    states=[json.loads(line) for line in (capture/'state_features.jsonl').read_text(encoding='utf-8').splitlines() if line]
    indexed=bind_states(known,states)
    examples=build_targets([r for r in rows if r['split']!='test'])
    train_examples=[e for e in examples if families[e.prompt_family_id]=='train' and any(e.mask)]
    val_examples=[e for e in examples if families[e.prompt_family_id]=='val']
    hidden_cache={}
    def hidden(e):
        r=indexed[e.comparison_id];name=r['raw_hidden_file'];path=(capture/name).resolve()
        if not path.is_relative_to(capture.resolve()) or name not in inventory:raise ValueError('Unverified raw hidden')
        if name not in hidden_cache:
            with np.load(path,allow_pickle=False) as data:hidden_cache[name]=data['hidden'].copy()
        return hidden_cache[name][r['raw_hidden_row']]
    projection=fit_hidden_pca(np.stack([hidden(e) for e in train_examples]));recipe='text+hidden-pca4'
    def raw(es):return np.stack([state_vector(e.text,e.patch_index,indexed[e.comparison_id]['state_features'],recipe=recipe,hidden=hidden(e),projection=projection) for e in es])
    raw_train=raw(train_examples);mean,std=fit_standardizer(raw_train)
    def arrays(es):return SplitArrays((raw(es)-mean)/std,np.array([e.targets for e in es]),np.array([e.mask for e in es]))
    a=arrays(train_examples);output.mkdir(parents=True);members=[];histories=[]
    torch.set_num_threads(1)
    for seed in (42,43,44):
        history=[];config=TrainingConfig(seed=seed,epochs=epochs,weight_decay=0.)
        model=train_mlp(a,a,config,history=history,model_factory=partial(PatchNFEPredictor,hidden_dims=hidden_dims))
        members.append(model);histories.append(history)
    ensemble=SeedEnsemble(10,hidden_dims=hidden_dims)
    for dest,model in zip(ensemble.members,members):dest.load_state_dict(model.state_dict())
    ensemble.eval();weights={}
    for i,layer_index in enumerate((0,3,5)):
        weights[f'W{i}']=np.stack([m.network[layer_index].weight.detach().numpy().T for m in members])
        weights[f'b{i}']=np.stack([m.network[layer_index].bias.detach().numpy() for m in members])
    np.savez(output/'model.npz',**weights)
    prep={'feature_names':feature_names(recipe),'hidden_projection':projection,'mean':mean.tolist(),'std':std.tolist(),
          'min':raw_train.min(axis=0).tolist(),'max':raw_train.max(axis=0).tolist(),'fit_split':'train'}
    synthetic=any(r['generation_config'].get('test_fixture') for r in known)
    metadata={'state_feature_schema':STATE_SCHEMA,'recipe':recipe,'method':'mlp_ensemble','input_dim':10,
        'hidden_dims':list(hidden_dims),'budgets':list(CANDIDATE_NFES),'training_supported_budgets':list(CANDIDATE_NFES),
        'ensemble_seeds':[42,43,44],'range_policy':'diagnostic_only','epochs':epochs,'epoch_selection':'lowest_training_loss',
        'parameter_count':sum(p.numel() for p in ensemble.parameters()),
        'source_sha256':sha(observations),'capture_sidecar_sha256':sha(capture/'state_features.jsonl'),
        'campaign_plan_sha256':plan['plan_sha256'],
        'training_runtime':{'python':sys.version,'torch':str(torch.__version__),'numpy':np.__version__},
        'training_source_sha256':{name:sha(PROJECT/name) for name in ('team_review/train.py','team_review/evaluate.py',
            'experiments/ablation_train.py','models/mlp.py','models/ensemble.py','training/state_dataset.py')},
        'training_checkpoint_ids':sorted({r['checkpoint_id'] for r in known}),
        'training_precisions':sorted({r['generation_config']['precision'] for r in known}),
        'train_families':sorted({e.prompt_family_id for e in train_examples}),
        'heldout_families':sorted(f for f,s in families.items() if s!='train'),
        'training_known_counts_by_budget':dict(train_counts),'label_protocol':protocol,
        'training_classes_by_budget':class_counts,
        'deployment_ready':False,'threshold_calibrated':False,'quality_team_protocol_approved':False,
        'synthetic_fixture':synthetic,'test_labels_used':False,
        'policy_note':'Synthetic contract fixture; no quality evidence.' if synthetic else 'Research only. All nine heads have reviewed training data; default serving still requires explicit experimental selection.'}
    write(output/'preprocessing.json',prep);write(output/'metadata.json',metadata);write(output/'history.json',histories)
    torch.save({'model_state_dict':ensemble.state_dict(),'preprocessing':prep,'metadata':metadata},output/'checkpoint.pt')
    example=train_examples[0];example_input={'text':example.text,'patch_index':example.patch_index,
        'state_features':indexed[example.comparison_id]['state_features'],'hidden':hidden(example).tolist()}
    write(output/'example_input.json',example_input)
    for name in ['training/__init__.py','training/state_predictor.py','training/state_dataset.py','training/predictor_bundle.py',
                 'features/__init__.py','features/basic.py','features/extractor.py','features/patch_state.py','features/solver_probe.py',
                 'models/__init__.py','models/mlp.py','models/linear.py','models/ensemble.py','training/state_checkpoint.py']:
        dest=output/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(PROJECT/name,dest)
    (output/'predict.py').write_text('import argparse,json\nfrom pathlib import Path\nfrom training.state_predictor import StatePredictor\np=argparse.ArgumentParser();p.add_argument("--input",required=True);p.add_argument("--experimental",action="store_true");a=p.parse_args();x=json.loads(Path(a.input).read_text());m=StatePredictor(Path(__file__).parent);print(json.dumps(m.recommend(x["text"],x["patch_index"],x["state_features"],hidden=x["hidden"],experimental=a.experimental),indent=2))\n',encoding='utf-8')
    (output/'README.txt').write_text(
        'Nine-budget patch-state predictor: research export\n'
        'Synthetic contract fixture; NOT A TRAINED QUALITY MODEL.\n' if synthetic else
        'Nine-budget patch-state predictor: research export\nActual reviewed training labels; quality-team approval and calibration are not recorded.\n',encoding='utf-8')
    with (output/'README.txt').open('a',encoding='utf-8') as stream:
        stream.write('Budgets: 4,6,8,10,12,16,20,24,32.\n'
            'NumPy-only example: python predict.py --input example_input.json\n'
            'Experimental adaptive choice: add --experimental. Scores are uncalibrated.\n'
            'Inputs are text, zero-based patch index, the versioned causal state features, and the pre-patch LLM hidden vector. No target audio is an input.\n'
            'model.npz plus preprocessing.json is the numerical inference bundle. checkpoint.pt and the included model modules support Torch reload.\n'
            'Use Python 3.11 and the research repository pinned CPU requirements for reproducible training/reload. NumPy inference itself does not import Torch or TTS.\n'
            'Train-only PCA/normalization and three-seed weights are saved. Inspect metadata.json and training_report.json. Test labels were not used.\n'
            'This export is not a quality-certified executor policy. An inference adapter must supply causal state before each generated audio patch; mixed-policy audio needs separate listening evaluation.\n')
    write(output/'SHA256.json',{p.relative_to(output).as_posix():sha(p) for p in output.rglob('*') if p.is_file()})
    restored=StatePredictor(output)
    scores=restored.score(example.text,example.patch_index,example_input['state_features'],hidden=example_input['hidden'])
    with torch.no_grad():expected=ensemble(torch.tensor(a.x[:1],dtype=torch.float32)).sigmoid().numpy()[0]
    np.testing.assert_allclose([scores['pass_probabilities'][str(b)] for b in CANDIDATE_NFES],expected,atol=1e-6,rtol=1e-5)
    reloaded,_,_=load_state_checkpoint(output/'checkpoint.pt')
    with torch.no_grad():np.testing.assert_allclose(reloaded(torch.tensor(a.x[:1],dtype=torch.float32)).sigmoid().numpy()[0],expected,atol=1e-7)
    validation=None
    if val_examples:
        v=arrays(val_examples)
        with torch.no_grad():probability=ensemble(torch.tensor(v.x,dtype=torch.float32)).sigmoid().numpy()
        mask=v.m.astype(bool);validation={'contexts':len(val_examples),'observed':int(mask.sum()),
            'brier':float(((probability-v.y)**2)[mask].mean()) if mask.any() else None}
        write(output/'validation_budget_report.json',evaluate(probability,v.y,v.m,
            families=[e.prompt_family_id for e in val_examples],comparison_ids=[e.comparison_id for e in val_examples]))
    report={'all_nine_heads_trained':True,'train_contexts':len(train_examples),'validation':validation,
            'training_classes_by_budget':class_counts,
            'single_class_training_budgets':[b for b,c in class_counts.items() if not c['pass'] or not c['fail']],
            'test_labels_used':False,'calibrated':False,'deployment_ready':False,'probability_parity_checked':True}
    write(output/'training_report.json',report)
    write(output/'SHA256.json',{p.relative_to(output).as_posix():sha(p) for p in output.rglob('*') if p.is_file() and p.name!='SHA256.json'})
    archive=output.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for file in output.rglob('*'):
            if file.is_file():z.write(file,output.name+'/'+file.relative_to(output).as_posix())
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True);p.add_argument('--observations',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--hidden-dims',default='8,4');p.add_argument('--minimum-per-budget',type=int,default=25)
    a=p.parse_args();print(json.dumps(train(a.campaign,a.observations,a.output,a.epochs,tuple(map(int,a.hidden_dims.split(','))),a.minimum_per_budget),indent=2))
