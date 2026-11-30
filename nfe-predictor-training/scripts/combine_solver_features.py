"""Attach exact solver-probe sidecars to the previously verified state capture."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

from training.state_dataset import bind_solver_states
from training.targets import read_observations


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,value):Path(path).write_bytes((json.dumps(value,indent=2,allow_nan=False)+'\n').encode())


def combine(observations,capture,solver,output):
    observations,capture,solver,output=map(lambda p:Path(p).resolve(),(observations,capture,solver,output))
    if output.exists():raise ValueError('Use a new combined solver capture')
    for directory in (capture,solver):
        for relative,digest in read(directory/'SHA256.json').items():
            path=(directory/relative).resolve()
            if not path.is_relative_to(directory) or sha(path)!=digest:raise ValueError('Capture integrity mismatch')
        progress=read(directory/'progress.json')
        if progress['status']!='complete' or progress['source_sha256']!=sha(observations):raise ValueError('Capture is incomplete or from other labels')
    solver_progress=read(solver/'progress.json')
    if solver_progress['full_replay_manifest_sha256']!=sha(capture/'SHA256.json'):raise ValueError('Solver replay references different full-audio evidence')
    records=[json.loads(l) for l in (solver/'solver_features.jsonl').read_text().splitlines()]
    bind_solver_states(read_observations(observations),records)
    shutil.copytree(capture,output);shutil.copytree(solver,output/'solver')
    for record in records:record['raw_probe_file']='solver/'+record['raw_probe_file']
    (output/'state_features.jsonl').write_bytes(''.join(json.dumps(r,allow_nan=False)+'\n' for r in records).encode())
    progress=read(capture/'progress.json')
    progress.update(solver_features_complete=True,solver_probe_schema=solver_progress['probe_schema'],
                    solver_capture_manifest_sha256=sha(solver/'SHA256.json'),
                    solver_timing='One common t=0 evaluation, before integration updates; reused as first NFE')
    write(output/'progress.json',progress)
    write(output/'SHA256.json',{p.relative_to(output).as_posix():sha(p) for p in sorted(output.rglob('*')) if p.is_file() and p!=output/'SHA256.json'})
    return len(records)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('observations','capture','solver','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();print(json.dumps({'contexts':combine(a.observations,a.capture,a.solver,a.output)}))


if __name__=='__main__':main()
