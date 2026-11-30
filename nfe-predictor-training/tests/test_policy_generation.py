"""The offline benchmark must apply budgets through the existing executor hook."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from training.policy_generation import generate_policy


class FakeRuntime:
    def __init__(self, *, fail=False, skip_last=False):
        self.old_scheduler, self.old_executor = object(), object()
        self.model = SimpleNamespace(nfe_scheduler=self.old_scheduler, dit_executor=self.old_executor,
                                     _optimize_enabled=False)
        self.fail, self.skip_last = fail, skip_last

    def generate(self, **kwargs):
        if self.fail:
            raise RuntimeError('Deliberate synthetic runtime failure')
        for i in range(3):
            budget = self.model.nfe_scheduler.next_nfe(patch_index=i, default_nfe=kwargs['num_steps'], llm_hidden=None)
            if not (self.skip_last and i == 2):
                self.model.dit_executor.decode_patch(nfe=budget)
        return {'synthetic_fixture': True}


class FakeExecutor:
    def __init__(self):
        self.calls = []

    def decode_patch(self, **kwargs):
        self.calls.append(kwargs['nfe'])


class FakePredictor:
    def recommend(self, text, patch_index, **kwargs):
        assert kwargs['experimental'] is True
        return {'nfe': (4, 8, 32)[patch_index]}


@pytest.mark.parametrize('mode,expected', [('fixed_32', [32] * 3), ('fixed_4', [4] * 3), ('adaptive', [4, 8, 32])])
def test_real_hook_applies_schedule_and_restores_runtime(monkeypatch, mode, expected):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'gpu-executor/src'))
    runtime, executor = FakeRuntime(), FakeExecutor()
    result = generate_policy(runtime, FakePredictor(), mode=mode, text='Synthetic fixture', executor=executor)
    assert result['nfe_per_patch'] == executor.calls == expected
    assert runtime.model.nfe_scheduler is runtime.old_scheduler
    assert runtime.model.dit_executor is runtime.old_executor


@pytest.mark.parametrize('failure', ['runtime', 'missing_executor_call'])
def test_hook_failures_never_leave_live_state_installed(monkeypatch, failure):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'gpu-executor/src'))
    runtime = FakeRuntime(fail=failure == 'runtime', skip_last=failure == 'missing_executor_call')
    with pytest.raises(RuntimeError):
        generate_policy(runtime, FakePredictor(), mode='adaptive', text='Synthetic fixture', executor=FakeExecutor())
    assert runtime.model.nfe_scheduler is runtime.old_scheduler
    assert runtime.model.dit_executor is runtime.old_executor
