"""Combine verified state sidecars for immutable listening snapshots."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

from training.state_dataset import bind_states
from training.targets import read_observations


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,value):Path(path).write_bytes((json.dumps(value,indent=2,allow_nan=False)+'\n').encode())


def combine(observations,captures,output):
    observations,output=Path(observations),Path(output)
    if output.exists():raise ValueError('Use a new combined capture directory')
    source_snapshot=read(observations.with_name('snapshot_report.json'))
    allowed=set(source_snapshot['sources'].values())
    captured=set();records=[];sources=[]
    output.mkdir(parents=True)
    for i,source in enumerate(map(Path,captures)):
        manifest=read(source/'SHA256.json')
        for name,digest in manifest.items():
            path=(source/name).resolve()
            if not path.is_relative_to(source.resolve()) or sha(path)!=digest:raise ValueError('Capture integrity mismatch')
        progress=read(source/'progress.json')
        if progress['status']!='complete' or progress['source_sha256'] not in allowed:
            raise ValueError('Incomplete capture or unknown source labels')
        if progress['source_sha256'] in captured:raise ValueError('Duplicate source capture')
        captured.add(progress['source_sha256'])
        folder=output/f'source-{i}';folder.mkdir()
        for name in ('SHA256.json','progress.json','state_features.jsonl'):
            shutil.copyfile(source/name,folder/name)
        copied=set()
        for line in (source/'state_features.jsonl').read_text(encoding='utf-8').splitlines():
            record=json.loads(line);relative=record['raw_hidden_file']
            if relative not in manifest:raise ValueError('Hidden data missing from original manifest')
            path=(source/relative).resolve()
            if not path.is_relative_to(source.resolve()):raise ValueError('Hidden path escapes capture')
            destination=folder/relative;destination.parent.mkdir(parents=True,exist_ok=True)
            if relative not in copied:
                shutil.copyfile(path,destination);copied.add(relative)
                for name in ('trace.json','equivalence.json','captured_features.json'):
                    evidence=path.with_name(name)
                    if evidence.is_file():
                        member=evidence.relative_to(source.resolve()).as_posix()
                        if member not in manifest:raise ValueError('Replay proof missing from source manifest')
                        shutil.copyfile(evidence,destination.with_name(name))
            record['raw_hidden_file']=destination.relative_to(output).as_posix()
            record['source_capture_manifest_sha256']=sha(source/'SHA256.json')
            records.append(record)
        sources.append({'capture':str(source),'source_sha256':progress['source_sha256'],
                        'capture_manifest_sha256':sha(source/'SHA256.json'),'runs':progress['runs']})
    if captured!=allowed:raise ValueError('Some source datasets lack state capture')
    rows=read_observations(observations);bind_states(rows,records)
    (output/'state_features.jsonl').write_bytes(''.join(json.dumps(r,allow_nan=False)+'\n' for r in records).encode())
    write(output/'progress.json',{'status':'complete','source_sha256':sha(observations),
        'captured_reviewed_contexts':len(records),'known_labels_reusable':sum(r['quality_pass'] is not None for r in rows),
        'sources':sources,'human_labels_created':0,'scope':'Exact matched state features joined to original human labels'})
    write(output/'SHA256.json',{p.relative_to(output).as_posix():sha(p) for p in sorted(output.rglob('*')) if p.is_file()})
    return len(records)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--observations',type=Path,required=True);p.add_argument('--captures',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    print(json.dumps({'combined_contexts':combine(a.observations,a.captures,a.output)}))


if __name__=='__main__':main()
