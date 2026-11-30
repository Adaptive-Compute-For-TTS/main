"""First-denoiser features must preserve Euler outputs and the real NFE count."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from features.solver_probe import PROBE_NAMES,summarize_probe
from training.solver_probe import probe_and_integrate
from training.state_dataset import state_vector,feature_names
from features.patch_state import summarize_hidden

spec=importlib.util.spec_from_file_location('probe_canonical_euler',Path(__file__).resolve().parents[2]/'gpu-executor/src/adaptive_nfe/ode.py')
ode=importlib.util.module_from_spec(spec);spec.loader.exec_module(ode)


@pytest.mark.parametrize('budget',[4,8,16,32])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float16])
def test_common_first_evaluation_is_reused_exactly(budget,dtype):
    noise=torch.arange(32,dtype=dtype).reshape(1,4,8)/32
    def velocity(t,z):return .125*z+(t+.25)*torch.ones_like(z)
    expected=ode.euler_integrate(velocity,noise,budget)
    count=0
    def counted(t,z):
        nonlocal count
        count+=1
        return velocity(t,z)
    captured=[];rng=torch.get_rng_state().clone()
    def observe(a,v):captured.append(summarize_probe(a.numpy(),v.numpy()))
    actual,chosen,physical=probe_and_integrate(counted,noise,budget,ode.euler_integrate,observe)
    assert torch.equal(expected,actual)
    assert chosen==physical==count==budget
    assert torch.equal(torch.get_rng_state(),rng)
    assert tuple(captured[0])==PROBE_NAMES and len(PROBE_NAMES)==22


def test_selector_can_choose_after_first_evaluation_without_extra_calls():
    calls=[]
    def velocity(t,z):calls.append(float(t));return torch.ones_like(z)
    actual,nfe,physical=probe_and_integrate(velocity,torch.zeros(8),32,ode.euler_integrate,lambda z,v:4)
    assert calls==[0.,.25,.5,.75] and nfe==physical==4
    assert torch.equal(actual,torch.ones(8))


def test_invalid_probe_values_are_rejected():
    with pytest.raises(ValueError):summarize_probe(np.zeros(8),np.full(8,np.nan))
    with pytest.raises(ValueError):summarize_probe(np.zeros(8),np.zeros(9))


def test_physical_probe_recipe_is_versioned_and_has_no_audio_input():
    probe=summarize_probe(np.arange(32),np.ones(32))
    values=state_vector('Hello',0,summarize_hidden(np.ones(32)),recipe='text+probe',probe_features=probe)
    assert values.shape==(28,) and len(feature_names('text+probe'))==28
    with pytest.raises(ValueError):state_vector('Hello',0,{},recipe='text+probe')
