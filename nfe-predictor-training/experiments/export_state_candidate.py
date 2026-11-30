"""Freeze an explicitly selected development candidate; no quality approval."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

import numpy as np

from training.state_predictor import StatePredictor

PROJECT=Path(__file__).resolve().parents[1]


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_bytes((json.dumps(value,indent=2,allow_nan=False)+'\n').encode())


def export(study,model_directory,observations,capture,output,selection_note):
    study,observations,capture,output=map(Path,(study,observations,capture,output))
    if output.exists():raise ValueError('Use a new release directory')
    source=(study/model_directory).resolve()
    if not source.is_relative_to(study.resolve()):raise ValueError('Model path escapes study')
    meta=read(source/'metadata.json');study_report=read(study/'report.json')
    if meta['heldout_families'] or meta['source_sha256']!=sha(observations):raise ValueError('Export an all-reviewed research fit from the matching labels')
    if meta['capture_sidecar_sha256']!=sha(capture/'state_features.jsonl'):raise ValueError('Capture source mismatch')
    if study_report['source_dirty']:raise ValueError('Build research fits from committed source before publication')
    current=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    if current!=study_report['source_commit'] or subprocess.check_output(['git','status','--porcelain'],text=True).strip():
        raise ValueError('Export from the same clean source commit as the fitted study')
    original=StatePredictor(source)
    directory=output/'WATai_Patch_State_v1_Research_Candidate';directory.mkdir(parents=True)
    for name in ('model.npz','metadata.json','preprocessing.json','history.json','checkpoint.pt'):
        shutil.copyfile(source/name,directory/name)
    modules=('training/__init__.py','training/state_predictor.py','training/state_dataset.py',
             'training/predictor_bundle.py','features/__init__.py','features/basic.py',
             'features/extractor.py','features/patch_state.py','features/solver_probe.py')
    for name in modules:
        dest=directory/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(PROJECT/name,dest)
    (directory/'data').mkdir();shutil.copyfile(observations,directory/'data/observations.training_v2.jsonl')
    shutil.copytree(capture,directory/'data/capture')
    shutil.copyfile(PROJECT/'requirements-cpu.txt',directory/'requirements-cpu.txt')
    (directory/'requirements-inference.txt').write_bytes(b'numpy==2.2.6\n')
    records=[json.loads(l) for l in (capture/'state_features.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    record=records[0]
    rows=[json.loads(l) for l in observations.read_text(encoding='utf-8').splitlines() if l.strip()]
    row=next(r for r in rows if r['comparison_id']==record['comparison_id'])
    example={'prompt':row['text'],'patch_index':row['patch_index'],'state_features':record['state_features']}
    if meta['recipe'].endswith('+probe'):example['probe_features']=record['solver_probe_features']
    if meta['recipe'].startswith('text+hidden-pca4'):
        with np.load(capture/record['raw_hidden_file'],allow_pickle=False) as arrays:
            example['hidden']=arrays['hidden'][record['raw_hidden_row']].astype(float).tolist()
    write(directory/'example_input.json',example)
    cli='''"""Research-only state-aware inference; NumPy only."""
import argparse,json
from pathlib import Path
from training.state_predictor import StatePredictor
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--input',type=Path,required=True)
p.add_argument('--experimental',action='store_true')
p.add_argument('--threshold',type=float,default=.95)
a=p.parse_args();data=json.loads(a.input.read_text(encoding='utf-8'))
result=StatePredictor(Path(__file__).resolve().parent).recommend(data['prompt'],data['patch_index'],
    data['state_features'],hidden=data.get('hidden'),probe_features=data.get('probe_features'),experimental=a.experimental,threshold=a.threshold)
print(json.dumps(result,indent=2,allow_nan=False))
'''
    (directory/'predict.py').write_bytes(cli.encode())
    write(directory/'development_report.json',study_report)
    note={'selected_model':model_directory,'selection_note':selection_note,'source_commit':study_report['source_commit'],
          'source_sha256':sha(observations),'capture_sidecar_sha256':sha(capture/'state_features.jsonl'),
          'scope':'Research candidate selected using previously inspected development folds; not an untouched final test',
          'threshold_calibrated':False,'deployment_ready':False,'quality_team_protocol_approved':False}
    write(directory/'selection.json',note)
    (directory/'README.md').write_bytes(('''# WatAI patch-state research candidate

This model uses causal state available before the target patch. Its exact
recipe, model method and feature order are in metadata/preprocessing JSON.
Default inference returns reference NFE 32. Experimental selection is
uncalibrated and requires separate quality evaluation.

Python 3.11 and pinned requirements-inference.txt (NumPy only):

    python predict.py --input example_input.json
    python predict.py --input example_input.json --experimental --threshold .75

The example is a recorded pre-patch input. It is not a quality test on new
audio. Live integration must obtain each patch's actual causal hidden through
the scheduler, run the shared feature extractor and reset previous-state
history per utterance. See training/state_policy_generation.py in the repo.
The six-input adapter must not silently load this different feature schema.

data/capture contains compact replay-verified states; raw audio stays separate.
Clone the recorded source commit and use Python 3.11 / requirements-cpu.txt:

    python -m experiments.patch_state --observations <bundle>/data/observations.training_v2.jsonl --capture <bundle>/data/capture --output artifacts/new-state-study

The existing MLP, masked BCE, Adam and normalization code are reused. A
regularized logistic baseline uses the same trainer. Unknown labels stay
masked. Protocols are user-authorized initial tests; final team approval,
separate calibration and independent final policy evaluation remain absent.
Cross-platform bits can differ; Mac execution is not claimed.
''').encode())
    write(directory/'SHA256.json',{p.relative_to(directory).as_posix():sha(p) for p in sorted(directory.rglob('*')) if p.is_file()})
    restored=StatePredictor(directory)
    expected=original.score(example['prompt'],example['patch_index'],example['state_features'],hidden=example.get('hidden'),probe_features=example.get('probe_features'))
    assert restored.score(example['prompt'],example['patch_index'],example['state_features'],hidden=example.get('hidden'),probe_features=example.get('probe_features'))==expected
    with tempfile.TemporaryDirectory() as cwd:
        code='import sys;sys.path.insert(0,sys.argv[1]);from training.state_predictor import StatePredictor;StatePredictor(sys.argv[1]);assert "torch" not in sys.modules'
        done=subprocess.run([sys.executable,'-c',code,str(directory.resolve())],cwd=cwd,capture_output=True,text=True,timeout=30)
        if done.returncode:raise RuntimeError(done.stderr)
    archive=output/(directory.name+'.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(directory.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:z.write(p,directory.name+'/'+p.relative_to(directory).as_posix())
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    report={**note,'archive_sha256':sha(archive),'model_sha256':sha(directory/'model.npz'),
            'numpy_reload_exact':True,'standalone_no_torch_import':True,'archive':str(archive)}
    write(output/'release_report.json',report);return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('study','observations','capture','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--model-directory',required=True);p.add_argument('--selection-note',required=True)
    a=p.parse_args();print(json.dumps(export(a.study,a.model_directory,a.observations,a.capture,a.output,a.selection_note),indent=2))


if __name__=='__main__':main()
