"""Post-generation acoustic evidence for an unapproved patch-nfe-v1 search run.

This accepts collection records without promoting them to training schema or
creating quality labels. Input waveforms are checked against capture hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import soundfile as sf

from training.pilot import load_jsonl, validate_observations
from quality_audit.nisqa import score_files
from quality_audit.waveform import compare_contours, contour_features


def run(observations, audio_root, output, nisqa_source):
    observations=Path(observations)
    audio_root,output=Path(audio_root).resolve(),Path(output).resolve()
    if output.exists():
        raise ValueError('Use a new acoustic output directory')
    digest=hashlib.sha256(observations.read_bytes()).hexdigest()
    rows=load_jsonl(observations)
    validate_observations(rows,tuple(sorted({r['nfe'] for r in rows})))
    if any(r.get('quality_pass') is not None for r in rows):
        raise ValueError('This path is for unreviewed discovery only')
    unique={}
    for row in rows:
        for side in ('reference','candidate'):
            path=(audio_root/row[side+'_audio_path']).resolve()
            if not path.is_relative_to(audio_root):
                raise ValueError('Audio path escapes discovery root')
            samples,rate=sf.read(path,dtype='float32')
            if rate!=row[side+'_sample_rate'] or hashlib.sha256(samples.tobytes()).hexdigest()!=row[side+'_audio_sha256']:
                raise ValueError('Recorded waveform identity mismatch')
            unique[path]=(samples,rate)
    output.mkdir(parents=True)
    nisqa=score_files(unique,nisqa_source,output/'nisqa')
    contours={path:contour_features(samples,rate) for path,(samples,rate) in unique.items()}
    results=[]
    for row in rows:
        reference=(audio_root/row['reference_audio_path']).resolve()
        candidate=(audio_root/row['candidate_audio_path']).resolve()
        metrics=compare_contours(contours[reference],contours[candidate],patch_index=row['patch_index'])
        r_scores,c_scores=nisqa['scores'][str(reference)],nisqa['scores'][str(candidate)]
        metrics.update({'reference_minus_candidate:'+k:r_scores[k]-c_scores[k] for k in r_scores})
        results.append({**{k:row[k] for k in ('comparison_id','prompt_id','seed','patch_index','nfe')},
                        'quality_pass':None,'review_status':'unreviewed','human_notes':None,
                        'reference_scores':r_scores,'candidate_scores':c_scores,'diagnostics':metrics,
                        'new_listening_label_created':False})
    (output/'diagnostics.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in results),encoding='utf-8')
    identity={'source_sha256':digest,'observations':len(rows),'unique_waveforms':len(unique),
              'human_labels_created':0,'schema':'nfe-failure-discovery-acoustics-v1',
              'nisqa_provenance':{k:v for k,v in nisqa.items() if k not in ('scores','input_wav_file_sha256')}}
    (output/'summary.json').write_text(json.dumps(identity,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    assert hashlib.sha256(observations.read_bytes()).hexdigest()==digest
    return identity


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observations',type=Path,required=True)
    parser.add_argument('--audio-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--nisqa-source',type=Path,required=True)
    args=parser.parse_args(argv)
    print(json.dumps(run(args.observations,args.audio_root,args.output,args.nisqa_source),indent=2))


if __name__=='__main__':
    main()
