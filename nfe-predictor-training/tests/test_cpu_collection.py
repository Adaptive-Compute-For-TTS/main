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
