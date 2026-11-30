"""CPU collection configuration and no-CUDA metadata regressions; no model weights."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


def collector():
    path = Path(__file__).resolve().parents[1] / 'scripts/generate_patch_pilot.py'
    spec = importlib.util.spec_from_file_location('cpu_collection_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_explicit_cpu_mode_uses_float32_and_preserves_cuda_default(tmp_path, capsys):
    module = collector()
    assert module.execution_settings('cuda', None, 1) == 'bfloat16'
    assert module.execution_settings('cpu', None, 6) == 'float32'
    assert module.main(['--device', 'cpu', '--cpu-threads', '6', '--dry-run',
                        '--out-dir', str(tmp_path / 'not-created')]) == 0
    assert 'device=cpu, precision=float32, cpu_threads=6' in capsys.readouterr().out
    assert not (tmp_path / 'not-created').exists()


@pytest.mark.parametrize('precision', ['float16', 'bfloat16'])
def test_cpu_collection_refuses_half_precision(precision):
    with pytest.raises(ValueError, match='float32'):
        collector().execution_settings('cpu', precision, 1)


def test_cpu_metadata_never_queries_a_cuda_device():
    def forbidden(*args):
        raise AssertionError('CPU metadata accessed a CUDA device')
    torch = SimpleNamespace(__version__='2.8.0+cpu', version=SimpleNamespace(cuda=None),
                            cuda=SimpleNamespace(get_device_name=forbidden))
    identity = collector().hardware_identity(torch, 'cpu')
    assert identity['gpu'] is None and identity['device'] == 'cpu'
    assert identity['cuda_version'] is None


def test_invalid_cpu_thread_count_is_rejected():
    with pytest.raises(ValueError, match='cpu-threads'):
        collector().execution_settings('cpu', None, 0)


@pytest.mark.parametrize('runtime_device', ['cpu', 'cuda'])
def test_cold_loader_replays_cached_reference_without_rng_initialization_drift(monkeypatch, runtime_device):
    import hashlib
    import sys
    import types
    import torch

    module = collector()
    revision = 'a' * 40
    events = []

    class Model:
        encoder_ready = False
        dit_ready = False

        def _get_patch_encoder_inference(self):
            if not self.encoder_ready:
                torch.nn.Linear(4, 4)
                self.encoder_ready = True
                events.append('encoder')

    class Executor:
        def __init__(self, model):
            if not model.dit_ready:
                torch.nn.Linear(4, 4)
                model.dit_ready = True
                events.append('dit')

    class Runtime:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return SimpleNamespace(pretrained_path=Path('/snapshots') / revision,
                                   device=runtime_device, model=Model())

    def canonical(runtime, **kwargs):
        Executor(runtime.model)
        runtime.model._get_patch_encoder_inference()
        return SimpleNamespace(output={'audio': torch.randn(16), 'sample_rate': 16}, nfe_per_patch=[32])

    package = types.ModuleType('adaptive_nfe')
    package.__path__ = []
    package.generate_fixed_nfe = canonical
    executor = types.ModuleType('adaptive_nfe.executor')
    executor.Executor = Executor
    monkeypatch.setitem(sys.modules, 'adaptive_nfe', package)
    monkeypatch.setitem(sys.modules, 'adaptive_nfe.executor', executor)
    torch.manual_seed(42)
    audio = torch.randn(16).numpy()
    reference = {'audio_sha256': hashlib.sha256(audio.tobytes()).hexdigest(),
                 'sample_rate': 16, 'nfe_per_patch': [32]}
    runtime = module.load_pinned_runtime(Runtime, model='unit/test', checkpoint_id='unit/test@' + revision,
                                          precision='float32', max_generate_length=100)
    assert events == ['encoder', 'dit']
    result = module.verify_reference_equivalence(runtime, reference, seed=42, text='Test',
                                                reference_nfe=32, ref_audio=None,
                                                guidance_scale=1.2, speaker_scale=1.5)
    assert result['passed'] and events == ['encoder', 'dit']
