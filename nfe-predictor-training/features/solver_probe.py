"""Features from initial noise and the common t=0 denoiser evaluation.

The first evaluation is reused by Euler at every supported budget. Features
are available before any integration update; no target audio is inspected.
"""
from __future__ import annotations

import numpy as np

PROBE_SCHEMA='preintegration-initial-velocity-v1'
PROBE_NAMES=tuple(f'{prefix}_{stat}' for prefix in ('noise','velocity') for stat in ('mean','std','rms','max_abs'))+(
    'noise_velocity_cosine','velocity_to_noise_rms','noise_velocity_dot_mean','velocity_excess_kurtosis',
)+tuple(f'velocity_chunk_rms_{i}' for i in range(4))+tuple(f'noise_chunk_rms_{i}' for i in range(2))+tuple(
    f'initial_euler_endpoint_{stat}' for stat in ('mean','std','rms','max_abs'))


def summarize_probe(noise,velocity):
    a,b=np.asarray(noise,dtype=np.float64),np.asarray(velocity,dtype=np.float64)
    if a.shape!=b.shape or a.size<4 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Expected matching finite noise and initial-velocity tensors')
    a,b=a.ravel(),b.ravel()
    def stats(x):return [float(x.mean()),float(x.std()),float(np.sqrt(np.mean(x*x))),float(np.max(np.abs(x)))]
    av,bv=stats(a),stats(b)
    denominator=float(np.linalg.norm(a)*np.linalg.norm(b))
    cosine=float(np.dot(a,b)/denominator) if denominator else 0.
    kurtosis=float(np.mean((b-b.mean())**4)/(bv[1]**4+1e-12)-3.)
    values=av+bv+[float(np.clip(cosine,-1,1)),bv[2]/max(av[2],1e-12),float(np.mean(a*b)),kurtosis]
    values += [float(np.sqrt(np.mean(x*x))) for x in np.array_split(b,4)]
    values += [float(np.sqrt(np.mean(x*x))) for x in np.array_split(a,2)]
    values += stats(a+b)
    if not np.isfinite(values).all():raise ValueError('Nonfinite probe summary')
    return dict(zip(PROBE_NAMES,values))
