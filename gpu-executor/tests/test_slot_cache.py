"""32-slot KV cache (slot_cache.py) against stock dots.tts optimize=True, on CPU with a tiny random DiT.

- constant NFE: bit-identical to stock DiTSolver.decode_next, patch by patch
- mixed NFE: matches stock's rebuild-on-switch path up to float rounding, with no rebuild
The full-model check is `python scripts/slot_cache_check.py`.
"""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("dots_tts")

from dots_tts.modules.backbone.dit_inference import DiTSolver, DiTSolverState  # noqa: E402
from test_executor import LATENT_PATCH, make_inputs, tiny_model  # noqa: E402

from adaptive_nfe.executor import Executor  # noqa: E402
from adaptive_nfe.slot_cache import SLOTS, _STATE_ATTR, decode_patch_slots, slot_indices  # noqa: E402

UNIT = 1 + LATENT_PATCH  # hidden_patch_size + latent_patch_size
N_PATCHES = 12  # fm_seq_len = 1 + 11 * 5 = 56 <= CAPACITY (64)
# Outputs are O(10) with this random DiT; fp32 rounding differences in filled K/V show up as ~1e-4.
MIXED_TOL = dict(atol=1e-3, rtol=1e-3)
BUCKETS = {"exact": lambda n: n, "fixed16": lambda n: 16}  # "exact" grows the cache every patch


def run(decode, schedule, *, dtype, bucket, with_speaker=True, first_patch=0):
    """Decode patches first_patch..N_PATCHES-1 through `decode`, as one request (one state), with schedule[k]
    for the k-th decoded patch. first_patch > 0 stands in for a voice prompt: history already in the sequence
    before the first decode, so the cache starts with a prefill."""
    model = tiny_model(dtype)
    executor = Executor(model, slot_cache=True)
    solver = DiTSolver(executor.runner.context, optimize=True, bucket_resolver=BUCKETS[bucket])
    seq, cfg, null_g, g = make_inputs(dtype, 56, with_speaker)
    g_resolved = null_g if g is None else g.to(dtype=seq.dtype)
    state = DiTSolverState()
    amp = torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16)
    torch.manual_seed(42)
    outs = []
    with amp, torch.no_grad():
        for k, j in enumerate(range(first_patch, N_PATCHES)):
            nfe = schedule[min(k, len(schedule) - 1)]
            fm = 1 + j * UNIT
            if decode == "stock":
                out = solver.decode_next(state, sequence=seq, cfg_sequence=cfg, fm_seq_len=fm, null_g_cond=null_g,
                                         g_cond=g, nfe=nfe, ode_method="euler", guidance_scale=1.2)
            elif decode == "slots":
                out = executor.decode_patch_optimized(solver=solver, state=state, sequence=seq, cfg_sequence=cfg,
                                                      fm_seq_len=fm, g_cond=g_resolved, nfe=nfe, guidance_scale=1.2)
            outs.append(out)
    return torch.stack(outs), state


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bucket", list(BUCKETS))
@pytest.mark.parametrize("nfe", [1, 4, 8, 16, 32])
def test_constant_nfe_is_bit_identical_to_stock(dtype, bucket, nfe):
    expected, _ = run("stock", [nfe], dtype=dtype, bucket=bucket)
    actual, state = run("slots", [nfe], dtype=dtype, bucket=bucket)
    assert torch.equal(actual, expected)
    assert not torch.equal(actual, torch.zeros_like(actual))
    # Lazy fill: a constant NFE never catches up anything.
    assert getattr(state, _STATE_ATTR).catchups == 0


@pytest.mark.parametrize("nfe", [4, 8, 32])
def test_constant_nfe_with_prompt_prefix_is_bit_identical(nfe):
    expected, _ = run("stock", [nfe], dtype=torch.bfloat16, bucket="fixed16", first_patch=3)
    actual, _ = run("slots", [nfe], dtype=torch.bfloat16, bucket="fixed16", first_patch=3)
    assert torch.equal(actual, expected)


def test_going_down_never_catches_up():
    _, state = run("slots", [32] * 4 + [16] * 3 + [8] * 3 + [4], dtype=torch.float32, bucket="fixed16")
    assert getattr(state, _STATE_ATTR).catchups == 0


def test_going_up_catches_up_only_what_was_skipped():
    # 6 patches at NFE 4 (patches 1-5 cached), then 32: one catch-up of the 28 non-4 slots over 5 patches.
    _, state = run("slots", SCHEDULES["low_then_high"], dtype=torch.float32, bucket="fixed16")
    st = getattr(state, _STATE_ATTR)
    assert st.catchups == 1
    assert st.caught_up_tokens == 28 * 5 * UNIT


SCHEDULES = {
    "up_and_down": [32, 8, 8, 32, 4, 16, 16, 32, 8, 4, 32, 32],
    "alternate": [8, 32] * 6,
    "low_then_high": [4] * 6 + [32] * 6,
}


@pytest.mark.parametrize("bucket", list(BUCKETS))
@pytest.mark.parametrize("name", list(SCHEDULES))
def test_mixed_nfe_matches_stock_rebuild(bucket, name):
    # Stock rebuilds the cache on every NFE change; the slot cache never does. Same result up to rounding
    # (filled K/V is computed in a differently batched pass).
    expected, _ = run("stock", SCHEDULES[name], dtype=torch.float32, bucket=bucket)
    actual, _ = run("slots", SCHEDULES[name], dtype=torch.float32, bucket=bucket)
    torch.testing.assert_close(actual, expected, **MIXED_TOL)


def test_mixed_nfe_without_speaker():
    sched = SCHEDULES["up_and_down"]
    expected, _ = run("stock", sched, dtype=torch.float32, bucket="fixed16", with_speaker=False)
    actual, _ = run("slots", sched, dtype=torch.float32, bucket="fixed16", with_speaker=False)
    torch.testing.assert_close(actual, expected, **MIXED_TOL)


def test_mixed_nfe_with_prompt_prefix():
    sched = SCHEDULES["up_and_down"]
    expected, _ = run("stock", sched, dtype=torch.float32, bucket="fixed16", first_patch=3)
    actual, _ = run("slots", sched, dtype=torch.float32, bucket="fixed16", first_patch=3)
    torch.testing.assert_close(actual, expected, **MIXED_TOL)


def test_skipping_the_catch_up_is_caught(monkeypatch):
    # The mixed tests are sensitive: without the catch-up, a patch going up in NFE reads empty slots.
    import adaptive_nfe.slot_cache as sc
    monkeypatch.setattr(sc, "catch_up", lambda *a, **k: None)
    expected, _ = run("stock", SCHEDULES["low_then_high"], dtype=torch.float32, bucket="fixed16")
    actual, _ = run("slots", SCHEDULES["low_then_high"], dtype=torch.float32, bucket="fixed16")
    assert (actual - expected).abs().max() > 0.1


def test_mixed_nfe_bf16_stays_close():
    sched = SCHEDULES["up_and_down"]
    expected, _ = run("stock", sched, dtype=torch.bfloat16, bucket="fixed16")
    actual, _ = run("slots", sched, dtype=torch.bfloat16, bucket="fixed16")
    torch.testing.assert_close(actual.float(), expected.float(), atol=0.1, rtol=0.05)


def test_slot_indices():
    assert slot_indices(32) == list(range(32))
    assert slot_indices(8) == [0, 4, 8, 12, 16, 20, 24, 28]
    assert slot_indices(4) == [0, 8, 16, 24]
    for bad in (0, -4, 6, 10, 12, 20, 24, 64):
        with pytest.raises(ValueError, match="divides 32"):
            slot_indices(bad)


def test_nested_times_are_exactly_equal():
    # The design rests on i/n == (i*32/n)/32 exactly, in the dtypes the solver uses.
    for dtype in (torch.float32, torch.bfloat16):
        t32 = torch.arange(32, dtype=dtype) / 32
        for n in (1, 2, 4, 8, 16):
            assert torch.equal(torch.arange(n, dtype=dtype) / n, t32[slot_indices(n)])


def test_nfe_not_dividing_32_is_refused():
    model = tiny_model(torch.float32)
    executor = Executor(model, slot_cache=True)
    solver = DiTSolver(executor.runner.context, optimize=True, bucket_resolver=lambda n: n)
    seq, cfg, null_g, _ = make_inputs(torch.float32, 6, False)
    with pytest.raises(ValueError, match="divides 32"):
        decode_patch_slots(solver=solver, state=DiTSolverState(), sequence=seq, cfg_sequence=cfg, fm_seq_len=6,
                           g_cond=null_g, nfe=6, guidance_scale=1.2)


def test_executor_default_is_stock_rebuild_path():
    assert Executor(tiny_model(torch.float32)).slot_cache is False
