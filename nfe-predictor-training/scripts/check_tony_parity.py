"""Check frozen weights against Tony's pinned NumPy adapter, without serving.

Reads the immutable adapter source from local Git; never changes its branch.
The report distinguishes numerical parity from calibrated policy integration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import types

import numpy as np

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from training.predictor_bundle import PredictorBundle
from training.targets import build_targets,read_observations

REVISION='876d3d66eb47570f996d36d54e7d121973d39dc6'
HASHES={'features.py':'fe39bc13ece12625760c109a42bcbb96c8a7b6d37bf62bbe7cb2ea65a764af26',
        'models.py':'4d3abfd700ef4e6cee9d2899ae28101980f7201772972f89382888d873bfd076'}


def check(bundle,observations,output,repeats=1000):
    bundle,observations,output=Path(bundle),Path(observations),Path(output)
    if output.exists() or repeats<1:raise ValueError('New output and positive repetitions required')
    modules={}
    for filename,digest in HASHES.items():
        source=subprocess.check_output(['git','show',REVISION+':nfe-adapter/predictor/src/nfe_predictor/'+filename],cwd=PROJECT.parent)
        if hashlib.sha256(source).hexdigest()!=digest:raise ValueError('Pinned inference source changed')
        name='checked_tony_'+filename.removesuffix('.py')
        module=types.ModuleType(name);sys.modules[name]=module
        exec(compile(source,filename,'exec'),module.__dict__)
        modules[filename]=module
    runtime=PredictorBundle(bundle)
    adapter=modules['models.py'].MlpNpz.load(bundle/'model.npz')
    extractor=modules['features.py'].EXTRACTORS['text5-plus-patch-index-v1']
    examples=build_targets(read_observations(observations));maximum=0.
    for e in examples:
        raw=extractor(e.text,{'patch_index':e.patch_index})
        np.testing.assert_array_equal(raw,runtime._raw(e.text,e.patch_index))
        actual=adapter.predict_proba((raw-runtime.mean)/runtime.std)
        expected=runtime.predict_proba(e.text,e.patch_index)
        np.testing.assert_array_equal(actual,expected)
        maximum=max(maximum,float(np.max(np.abs(actual-expected))))
    e=examples[0]
    def timed(fn):
        for _ in range(50):fn()
        values=[]
        for _ in range(repeats):
            start=time.perf_counter_ns();fn();values.append((time.perf_counter_ns()-start)/1e6)
        return {'repeats':repeats,'median_ms':float(np.median(values)),'p95_ms':float(np.quantile(values,.95))}
    score=[timed(lambda:runtime.score(e.text,e.patch_index)) for _ in range(3)]
    recommend=[timed(lambda:runtime.recommend(e.text,e.patch_index,experimental=True)) for _ in range(3)]
    cached=[timed(lambda:adapter.predict_proba((extractor(e.text,{'patch_index':e.patch_index})-runtime.mean)/runtime.std)) for _ in range(3)]
    report={'model_version':runtime.metadata['model_version'],'source_sha256':hashlib.sha256(observations.read_bytes()).hexdigest(),
            'model_sha256':hashlib.sha256((bundle/'model.npz').read_bytes()).hexdigest(),
            'cases':len(examples),'max_probability_difference':maximum,'inference_revision':REVISION,
            'inference_source_sha256':HASHES,'score_batches':score,'experimental_recommend_batches':recommend,
            'cached_text_normalization_tony_forward_batches':cached,
            'timing_scope':'Warm CPU microbenchmarks; concurrent GPU discovery was active, not an isolated final latency benchmark.',
            'live_worker_integrated':False,'policy_calibration_verified':False,'deployment_ready':False}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--observations',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    r=check(args.bundle,args.observations,args.output)
    print(json.dumps({'cases':r['cases'],'max_probability_difference':r['max_probability_difference']},indent=2))


if __name__=='__main__':main()
