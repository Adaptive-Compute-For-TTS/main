"""CPU-only model/extractor profiling; this never measures generation quality."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np

from features.patch_state import summarize_hidden
from training.state_predictor import StatePredictor


def run(model_directory, output):
    directory=Path(model_directory).resolve();output=Path(output)
    if output.exists():raise ValueError('Use a new profiling output')
    started=time.perf_counter_ns();model=StatePredictor(directory)
    load_ms=(time.perf_counter_ns()-started)/1e6
    example=json.loads((directory/'example_input.json').read_text())
    hidden=np.asarray(example['hidden']);features=example['state_features']
    batches=[]
    for batch in range(3):
        times=[];summaries=[]
        for i in range(1050):
            start=time.perf_counter_ns();summarize_hidden(hidden)
            summary_ms=(time.perf_counter_ns()-start)/1e6
            start=time.perf_counter_ns()
            model.recommend(example['prompt'],example['patch_index'],features,hidden=hidden,experimental=True)
            elapsed=(time.perf_counter_ns()-start)/1e6
            if i>=50:times.append(elapsed);summaries.append(summary_ms)
        batches.append({'batch':batch+1,'calls':len(times),
            'predict_median_ms':float(np.median(times)),'predict_p95_ms':float(np.quantile(times,.95)),
            'predict_p99_ms':float(np.quantile(times,.99)),
            'cpu_hidden_summary_median_ms':float(np.median(summaries))})
    # A recorded input, not new audio, establishes deterministic standalone math.
    a=model.recommend(example['prompt'],example['patch_index'],features,hidden=hidden,experimental=True)
    b=model.recommend(example['prompt'],example['patch_index'],features,hidden=hidden,experimental=True)
    assert a==b
    report={'schema':'patch-state-cpu-profile-v1','python':platform.python_version(),'numpy':np.__version__,
        'platform':platform.platform(),'processor':platform.processor(),'load_ms_including_integrity_checks':load_ms,
        'model_sha256':hashlib.sha256((directory/'model.npz').read_bytes()).hexdigest(),
        'parameter_count':sum(w.size+b.size for w,b in model.weights),
        'batches':batches,'repeat_prediction_exact':True,
        'scope':'Warm single-input text extraction + frozen PCA + normalization + three MLP forwards + budget choice. CPU hidden summary reported separately. Excludes GPU transfer and TTS.',
        'quality_validation':False,'cross_machine_latency_guarantee':False}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();print(json.dumps(run(a.model,a.output),indent=2))
